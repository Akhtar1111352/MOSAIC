"""
fusion.py
---------
Geometry-native gated token fusion for MOSAIC.

For each token index i, a geometry-specific gate is predicted from the
paired Euclidean tokenizer outputs [X1,i ; X2,i], and used to fuse the
corresponding geometry-specific representations (Eqs. 4–7 of paper).

Three fusion modes
------------------
  Hyperbolic : Möbius addition on the Poincaré ball  (Eq. 5)
    F^H_i = (α^H_i ⊗_c Z^H_1,i) ⊕_c ((1-α^H_i) ⊗_c Z^H_2,i)

  Spherical  : Geodesic interpolation (SLERP)         (Eq. 6)
    F^S_i = SLERP(Z^S_1,i, Z^S_2,i; α^S_i)

  Euclidean  : Standard convex interpolation          (Eq. 7)
    F^E_i = α^E_i Z^E_1,i + (1-α^E_i) Z^E_2,i

After fusion, all three views are unified into shared Euclidean space,
concatenated, and projected back to D dimensions (Eqs. 8–9):
    Y = [F̃^H ‖ F̃^S ‖ F̃^E] W_P    ∈ ℝ^{N×D}
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import geoopt
    from geoopt.manifolds import PoincareBall
    _GEOOPT = True
except ImportError:
    _GEOOPT = False


# ---------------------------------------------------------------------------
# Möbius scalar multiplication (⊗_c) and addition (⊕_c)
# ---------------------------------------------------------------------------

def mobius_scalar_mul(r: torch.Tensor, x: torch.Tensor,
                      c: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
    """Möbius scalar multiplication on Poincaré ball of curvature c."""
    if _GEOOPT:
        ball = PoincareBall(c=c)
        return ball.mobius_scalar_mul(r, x)
    x_norm = x.norm(dim=-1, keepdim=True).clamp(min=eps)
    sqrt_c = c ** 0.5
    scale  = torch.tanh(r * torch.atanh((sqrt_c * x_norm).clamp(max=1 - eps)))
    return scale / (sqrt_c * x_norm) * x


def mobius_add(x: torch.Tensor, y: torch.Tensor,
               c: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
    """Möbius addition on Poincaré ball of curvature c."""
    if _GEOOPT:
        ball = PoincareBall(c=c)
        return ball.mobius_add(x, y)
    x2 = (x * x).sum(dim=-1, keepdim=True)
    y2 = (y * y).sum(dim=-1, keepdim=True)
    xy = (x * y).sum(dim=-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    den = (1 + 2 * c * xy + c ** 2 * x2 * y2).clamp(min=eps)
    return num / den


# ---------------------------------------------------------------------------
# SLERP (Spherical Linear Interpolation)
# ---------------------------------------------------------------------------

def slerp(v0: torch.Tensor, v1: torch.Tensor,
          t: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """
    Spherical linear interpolation between unit vectors v0 and v1.

    Args:
        v0, v1 : (B, N, D)  unit vectors on S^{D-1}
        t      : (B, N, D)  interpolation weight in [0, 1]

    Returns:
        interpolated : (B, N, D)  point on the geodesic at fraction t
    """
    # Re-normalise for safety
    v0 = F.normalize(v0, p=2, dim=-1)
    v1 = F.normalize(v1, p=2, dim=-1)

    # Cosine of angle between vectors
    dot = (v0 * v1).sum(dim=-1, keepdim=True).clamp(-1 + eps, 1 - eps)
    theta = torch.acos(dot)   # (B, N, 1)

    sin_theta = torch.sin(theta).clamp(min=eps)
    coeff0 = torch.sin((1.0 - t) * theta) / sin_theta   # (B, N, D) via broadcast
    coeff1 = torch.sin(t * theta) / sin_theta
    return coeff0 * v0 + coeff1 * v1


# ---------------------------------------------------------------------------
# Gate predictor
# ---------------------------------------------------------------------------

class GeometryGate(nn.Module):
    """
    Token-wise gate predicted from paired Euclidean tokenizer outputs.
    α^(·)_i = σ(w^(·)^T [X1,i ; X2,i] + b^(·))   (Eq. 4)

    Args:
        token_dim : D (dimension of each token)
        out_dim   : Output gate dimension (default D for element-wise gating)
    """

    def __init__(self, token_dim: int, out_dim: int = None):
        super().__init__()
        out_dim = out_dim or token_dim
        self.gate = nn.Linear(2 * token_dim, out_dim, bias=True)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x1, x2 : (B, N, D)  paired tokenizer tokens
        Returns:
            alpha   : (B, N, D)  gate values in (0, 1)
        """
        return torch.sigmoid(self.gate(torch.cat([x1, x2], dim=-1)))


# ---------------------------------------------------------------------------
# MOSAIC geometry-specific fusion block
# ---------------------------------------------------------------------------

class MultiGeometryFusion(nn.Module):
    """
    Performs gated fusion in three geometry spaces (Eqs. 4–9) and
    unifies into a shared Euclidean token sequence.

    Args:
        token_dim   : Shared token dimension D.
        curvature   : Hyperbolic curvature c.
        eps         : Numerical stability.
    """

    def __init__(self, token_dim: int, curvature: float = 1.0, eps: float = 1e-5):
        super().__init__()
        self.c   = curvature
        self.eps = eps

        # Three geometry-specific gates (Eq. 4)
        self.gate_H = GeometryGate(token_dim)
        self.gate_S = GeometryGate(token_dim)
        self.gate_E = GeometryGate(token_dim)

        # Projection W_{S→E}: spherical fused tokens → Euclidean (Eq. 8)
        self.sph_to_euc = nn.Linear(token_dim, token_dim, bias=False)

        # Projection W_P: [F̃^H ‖ F̃^S ‖ F̃^E] → D  (Eq. 9)
        self.concat_proj = nn.Linear(3 * token_dim, token_dim, bias=False)

        # Hyperbolic log-map (fallback if no geoopt)
        if _GEOOPT:
            self.ball = PoincareBall(c=curvature)

    def _hyp_logmap(self, y: torch.Tensor) -> torch.Tensor:
        if _GEOOPT:
            return self.ball.logmap0(y)
        y_norm = y.norm(dim=-1, keepdim=True).clamp(min=self.eps)
        r = torch.atanh((y_norm * (self.c ** 0.5)).clamp(max=1 - self.eps))
        r = r / (self.c ** 0.5)
        return r * y / y_norm

    def forward(
        self,
        x1: torch.Tensor, x2: torch.Tensor,   # (B, N, D) tokenizer outputs
        z1h: torch.Tensor, z2h: torch.Tensor,  # (B, N, D) hyperbolic views
        z1s: torch.Tensor, z2s: torch.Tensor,  # (B, N, D) spherical views
        z1e: torch.Tensor, z2e: torch.Tensor,  # (B, N, D) Euclidean views
    ) -> torch.Tensor:
        """
        Returns:
            Y : (B, N, D)  unified multi-geometry fused tokens  (Eq. 9 output)
        """
        # ---- Gates (Eq. 4) ----
        alpha_H = self.gate_H(x1, x2)   # (B, N, D)
        alpha_S = self.gate_S(x1, x2)
        alpha_E = self.gate_E(x1, x2)

        # ---- Hyperbolic fusion: Möbius ops (Eq. 5) ----
        fH = mobius_add(
            mobius_scalar_mul(alpha_H,         z1h, c=self.c),
            mobius_scalar_mul(1.0 - alpha_H,   z2h, c=self.c),
            c=self.c,
        )

        # ---- Spherical fusion: SLERP (Eq. 6) ----
        fS = slerp(z1s, z2s, alpha_S, eps=self.eps)

        # ---- Euclidean fusion: convex interpolation (Eq. 7) ----
        fE = alpha_E * z1e + (1.0 - alpha_E) * z2e

        # ---- Unify to shared Euclidean space (Eq. 8) ----
        fH_euc = self._hyp_logmap(fH)       # log-map H → tangent
        fS_euc = self.sph_to_euc(fS)        # learnable projection S → E
        fE_euc = fE                           # already Euclidean

        # ---- Concatenate + project (Eq. 9) ----
        Y = self.concat_proj(
            torch.cat([fH_euc, fS_euc, fE_euc], dim=-1)
        )   # (B, N, D)

        return Y
