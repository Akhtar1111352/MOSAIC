"""
geometry.py
-----------
Geometry-specific projection layers for MOSAIC.

Three complementary views are constructed per token stream (Eq. 3):

  Hyperbolic view  : Z^H = ExpH_0(X W_H)
    → Poincaré ball via exponential map at origin
    → captures hierarchical / tree-like structure in spoofing artifacts

  Spherical view   : Z^S = Norm(X W_S)
    → unit hypersphere via L2 normalisation
    → captures angular / directional relationships

  Euclidean view   : Z^E = X W_E
    → standard linear projection
    → captures linear, additive structure

After geometry-specific gated fusion (see fusion.py), all three fused
views are mapped back to shared Euclidean tangent space for concatenation:

  F̃^H = LogH_0(F^H)        — hyperbolic log-map at origin
  F̃^S = F^S W_{S→E}         — learnable linear projection
  F̃^E = F^E                 — identity (already Euclidean)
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


class HyperbolicView(nn.Module):
    """
    Projects tokens into the Poincaré ball of curvature c via ExpMap_0,
    and provides a log-map for returning to Euclidean tangent space.

    Args:
        dim       : Token dimension D.
        curvature : Curvature c of the Poincaré ball (default 1.0).
        eps       : Numerical stability for manifold boundary.
    """

    def __init__(self, dim: int, curvature: float = 1.0, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        if _GEOOPT:
            self.ball = PoincareBall(c=curvature)
        else:
            self.c = curvature
        self.W = nn.Linear(dim, dim, bias=False)

    def expmap(self, v: torch.Tensor) -> torch.Tensor:
        """Map Euclidean vectors to Poincaré ball."""
        if _GEOOPT:
            return self.ball.expmap0(v)
        # Fallback (no geoopt)
        v_norm = v.norm(dim=-1, keepdim=True).clamp(min=self.eps)
        r = torch.tanh(v_norm * (self.c ** 0.5)) / (self.c ** 0.5)
        return r * (v / v_norm)

    def logmap(self, y: torch.Tensor) -> torch.Tensor:
        """Map Poincaré ball points back to Euclidean tangent space."""
        if _GEOOPT:
            return self.ball.logmap0(y)
        y_norm = y.norm(dim=-1, keepdim=True).clamp(min=self.eps)
        r = torch.atanh((y_norm * (self.c ** 0.5)).clamp(max=1 - self.eps))
        r = r / (self.c ** 0.5)
        return r * (y / y_norm)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, N, D)  →  Z^H: (B, N, D) on Poincaré ball"""
        return self.expmap(self.W(tokens))


class SphericalView(nn.Module):
    """
    Projects tokens onto the unit hypersphere via L2 normalisation.

    Args:
        dim          : Token dimension D.
        out_dim      : Output dimension for the S→E projection (default D).
        eps          : Numerical stability.
    """

    def __init__(self, dim: int, out_dim: int = None, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        out_dim = out_dim or dim
        self.W     = nn.Linear(dim, dim, bias=False)     # project before norm
        self.W_out = nn.Linear(dim, out_dim, bias=False) # S → E mapping

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, N, D)  →  Z^S: (B, N, D) on S^{D-1}"""
        return F.normalize(self.W(tokens), p=2, dim=-1)

    def to_euclidean(self, z_s: torch.Tensor) -> torch.Tensor:
        """Learnable linear projection F^S → shared Euclidean space (Eq. 8)."""
        return self.W_out(z_s)


class EuclideanView(nn.Module):
    """
    Standard linear projection (Euclidean view).

    Args:
        dim : Token dimension D.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.W = nn.Linear(dim, dim, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, N, D)  →  Z^E: (B, N, D)"""
        return self.W(tokens)
