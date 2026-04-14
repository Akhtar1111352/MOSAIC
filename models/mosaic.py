"""
mosaic.py
---------
Full MOSAIC model: Multi-geometry Oriented Self-Attention for
Inter-stream Combination for multilingual speech deepfake detection.

End-to-end pipeline (Algorithm 1 of paper)
------------------------------------------
  Step 1 : Extract SSL features  S1 = E1(x), S2 = E2(x)
  Step 2 : Tokenize              X1 = g1(S1), X2 = g2(S2)
  Step 3 : Construct H/S/E views (Eq. 3)
  Step 4 : Gated fusion per geometry (Möbius / SLERP / linear, Eqs. 4-7)
  Step 5 : Unify → shared Euclidean, concat + project (Eqs. 8-9)
  Step 6 : Self-attention refinement (Eq. 10)
  Step 7 : Mean pooling → utterance repr r
  Step 8 : 2-layer FCN → ŷ (Eq. 11)
  Step 9 : BCE loss (Eq. 12)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import get_encoder
from .tokenizers import CNNTokenizer
from .geometry import HyperbolicView, SphericalView, EuclideanView
from .fusion import MultiGeometryFusion
from .attention import SelfAttentionBlock


class MOSAIC(nn.Module):
    """
    MOSAIC: geometry-aware fusion framework for multilingual SDD.

    Args:
        encoder1        : Name of first encoder   (e.g. "mms").
        encoder2        : Name of second encoder  (e.g. "passt").
        token_dim       : Shared dimension D (default 256).
        num_tokens      : Number of tokens per stream N (default 16).
        curvature       : Hyperbolic curvature c (default 1.0).
        attn_heads      : Self-attention heads (default 4).
        attn_dropout    : Attention dropout (default 0.1).
        fcn_hidden1     : FCN first hidden size (default 90, as in paper).
        fcn_hidden2     : FCN second hidden size (default 45, as in paper).
        dropout         : Classifier dropout (default 0.3).
    """

    def __init__(
        self,
        encoder1: str = "mms",
        encoder2: str = "passt",
        token_dim: int = 256,
        num_tokens: int = 16,
        curvature: float = 1.0,
        attn_heads: int = 4,
        attn_dropout: float = 0.1,
        fcn_hidden1: int = 90,
        fcn_hidden2: int = 45,
        dropout: float = 0.3,
    ):
        super().__init__()

        # ---- Frozen encoders ----
        self.enc1 = get_encoder(encoder1)
        self.enc2 = get_encoder(encoder2)

        # ---- CNN tokenizers (Eq. 2) ----
        self.tok1 = CNNTokenizer(self.enc1.output_dim, token_dim, num_tokens)
        self.tok2 = CNNTokenizer(self.enc2.output_dim, token_dim, num_tokens)

        # ---- Geometry projections per stream (Eq. 3) ----
        # Stream 1
        self.hyp1 = HyperbolicView(token_dim, curvature=curvature)
        self.sph1 = SphericalView(token_dim)
        self.euc1 = EuclideanView(token_dim)
        # Stream 2
        self.hyp2 = HyperbolicView(token_dim, curvature=curvature)
        self.sph2 = SphericalView(token_dim)
        self.euc2 = EuclideanView(token_dim)

        # ---- Multi-geometry gated fusion (Eqs. 4-9) ----
        self.fusion = MultiGeometryFusion(token_dim, curvature=curvature)

        # ---- Self-attention refinement (Eq. 10) ----
        self.attention = SelfAttentionBlock(
            dim=token_dim,
            num_heads=attn_heads,
            dropout=attn_dropout,
        )

        # ---- 2-layer FCN classifier (Eq. 11) ----
        # Architecture: D → 90 → 45 → 1  (as specified in paper Sec. III-C)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(token_dim, fcn_hidden1),
            nn.ReLU(),
            nn.Linear(fcn_hidden1, fcn_hidden2),
            nn.ReLU(),
            nn.Linear(fcn_hidden2, 1),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _encode_and_tokenize(self, waveform: torch.Tensor):
        """Extract and tokenize features from both frozen encoders."""
        with torch.no_grad():
            s1 = self.enc1(waveform)   # (B, T1, d1)
            s2 = self.enc2(waveform)   # (B, T2, d2)
        x1 = self.tok1(s1)             # (B, N, D)
        x2 = self.tok2(s2)             # (B, N, D)
        return x1, x2

    def _geometry_views(self, x1, x2):
        """Construct three geometry-specific views per stream (Eq. 3)."""
        z1h = self.hyp1(x1);  z2h = self.hyp2(x2)   # Hyperbolic
        z1s = self.sph1(x1);  z2s = self.sph2(x2)   # Spherical
        z1e = self.euc1(x1);  z2e = self.euc2(x2)   # Euclidean
        return z1h, z2h, z1s, z2s, z1e, z2e

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform : (B, T_samples)  16 kHz mono audio

        Returns:
            logits   : (B,)  raw log-odds for fake class
        """
        # Steps 1–2: Extract + tokenize
        x1, x2 = self._encode_and_tokenize(waveform)

        # Step 3: Geometry views
        z1h, z2h, z1s, z2s, z1e, z2e = self._geometry_views(x1, x2)

        # Steps 4–5: Multi-geometry gated fusion → unified Y
        Y = self.fusion(x1, x2, z1h, z2h, z1s, z2s, z1e, z2e)   # (B, N, D)

        # Step 6: Self-attention refinement
        H = self.attention(Y)   # (B, N, D)

        # Step 7: Mean pooling → utterance repr
        r = H.mean(dim=1)       # (B, D)

        # Step 8: Classify
        logits = self.classifier(r).squeeze(-1)   # (B,)
        return logits

    def predict(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Inference: returns fake probability in [0, 1].

        Args:
            waveform : (B, T_samples)
        Returns:
            probs    : (B,)
        """
        self.eval()
        with torch.no_grad():
            return torch.sigmoid(self.forward(waveform))

    def compute_loss(self, waveform: torch.Tensor, labels: torch.Tensor):
        """
        BCE loss (Eq. 12).

        Args:
            waveform : (B, T_samples)
            labels   : (B,)  {0: real, 1: fake}
        Returns:
            loss : scalar
        """
        logits = self.forward(waveform)
        return F.binary_cross_entropy_with_logits(logits, labels.float())


# ---------------------------------------------------------------------------
# Baseline models (Section III-C of paper)
# ---------------------------------------------------------------------------

class BaselineFCN(nn.Module):
    """
    Standalone FCN baseline.
    Architecture: mean-pooled encoder features → 90 → 45 → 1.
    ~0.6–0.8M trainable parameters (as stated in paper).
    """

    def __init__(self, encoder_name: str, fcn_h1: int = 90,
                 fcn_h2: int = 45, dropout: float = 0.3):
        super().__init__()
        self.encoder = get_encoder(encoder_name)
        d = self.encoder.output_dim
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d, fcn_h1),
            nn.ReLU(),
            nn.Linear(fcn_h1, fcn_h2),
            nn.ReLU(),
            nn.Linear(fcn_h2, 1),
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feats = self.encoder(waveform)   # (B, T, d)
        r = feats.mean(dim=1)                # (B, d)
        return self.net(r).squeeze(-1)       # (B,)


class BaselineCNN(nn.Module):
    """
    1D-CNN baseline.
    Two conv blocks (128 → 64 filters, k=3) + maxpool, then FCN (90→45→1).
    ~0.8–1.2M trainable parameters (as stated in paper).
    """

    def __init__(self, encoder_name: str, fcn_h1: int = 90,
                 fcn_h2: int = 45, dropout: float = 0.3):
        super().__init__()
        self.encoder = get_encoder(encoder_name)
        d = self.encoder.output_dim

        self.conv = nn.Sequential(
            nn.Conv1d(d, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        self.fcn = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(64, fcn_h1),
            nn.ReLU(),
            nn.Linear(fcn_h1, fcn_h2),
            nn.ReLU(),
            nn.Linear(fcn_h2, 1),
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feats = self.encoder(waveform)       # (B, T, d)
        x = feats.transpose(1, 2)               # (B, d, T)
        x = self.conv(x)                         # (B, 64, T')
        x = x.mean(dim=-1)                      # (B, 64)
        return self.fcn(x).squeeze(-1)          # (B,)
