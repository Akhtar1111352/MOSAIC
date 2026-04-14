"""
tokenizers.py
-------------
CNN tokenizer branches g1(·) and g2(·) that convert frame-level SSL
feature sequences S ∈ ℝ^{T×d} into compact token sets X ∈ ℝ^{N×D}.

Architecture (Section III-C of paper)
--------------------------------------
  1D-CNN(d → 128, k=3) → MaxPool → 1D-CNN(128 → 64, k=3) → MaxPool
  → Flatten → FC(· → D) → GELU → tokens (B, N, D)

This mirrors the CNN classifier head described in the paper:
"two 1D convolutional blocks with 128 and 64 filters (kernel size 3),
each followed by a max-pooling operation."

The final AdaptiveAvgPool1d produces exactly N tokens regardless of
input sequence length.
"""

import torch
import torch.nn as nn


class CNNTokenizer(nn.Module):
    """
    Converts variable-length frame-level features to N fixed tokens of dim D.

    Args:
        input_dim  : Upstream encoder feature dimension d.
        token_dim  : Output token dimension D (shared across both streams).
        num_tokens : Number of output tokens N.
        filters_1  : Filters in first conv layer (paper default: 128).
        filters_2  : Filters in second conv layer (paper default: 64).
        kernel_size: Convolution kernel size (default 3).
    """

    def __init__(
        self,
        input_dim: int,
        token_dim: int = 256,
        num_tokens: int = 16,
        filters_1: int = 128,
        filters_2: int = 64,
        kernel_size: int = 3,
    ):
        super().__init__()
        self.num_tokens = num_tokens

        self.conv = nn.Sequential(
            # Block 1
            nn.Conv1d(input_dim, filters_1, kernel_size=kernel_size, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            # Block 2
            nn.Conv1d(filters_1, filters_2, kernel_size=kernel_size, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        # Project to shared token_dim D
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool1d(num_tokens),   # → (B, filters_2, N)
        )
        self.fc = nn.Sequential(
            nn.Linear(filters_2, token_dim),
            nn.GELU(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features : (B, T, input_dim)
        Returns:
            tokens   : (B, N, token_dim)
        """
        x = features.transpose(1, 2)    # (B, d, T)
        x = self.conv(x)                 # (B, 64, T')
        x = self.proj(x)                 # (B, 64, N)
        x = x.transpose(1, 2)           # (B, N, 64)
        tokens = self.fc(x)              # (B, N, D)
        return tokens
