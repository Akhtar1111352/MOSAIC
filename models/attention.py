"""
attention.py
------------
Lightweight self-attention block for cross-token dependency modelling
after multi-geometry fusion in MOSAIC (Section III-C, Eq. 10).

The refined token sequence H is subsequently mean-pooled to produce
an utterance-level representation r ∈ ℝ^D.
"""

import torch
import torch.nn as nn


class SelfAttentionBlock(nn.Module):
    """
    Transformer-style multi-head self-attention block.

    Args:
        dim         : Token/model dimension D.
        num_heads   : Number of attention heads (default 4).
        dropout     : Attention dropout probability (default 0.1).
        dim_feedforward : Hidden dim in the FFN sublayer (default 4*dim).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        dim_feedforward: int = None,
    ):
        super().__init__()
        dim_feedforward = dim_feedforward or 4 * dim

        # Self-attention sublayer
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,   # (B, N, D) convention
        )
        self.norm1 = nn.LayerNorm(dim)

        # Position-wise FFN sublayer
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, N, D)  token sequence
        Returns:
            H : (B, N, D)  refined token sequence
        """
        # Self-attention with pre-norm residual
        residual = x
        x = self.norm1(x)
        attn_out, _ = self.attn(x, x, x)
        x = residual + self.dropout(attn_out)

        # FFN with pre-norm residual
        residual = x
        x = self.norm2(x)
        x = residual + self.dropout(self.ffn(x))

        return x   # (B, N, D)
