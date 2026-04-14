"""
utils/losses.py
---------------
Loss function for MOSAIC training.

Training objective (Eq. 12 of paper):
  L_cls = -[y log ŷ + (1-y) log(1-ŷ)]

Binary cross-entropy with logits (numerically stable).
"""

import torch
import torch.nn.functional as F


def mosaic_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    Binary cross-entropy loss for speech deepfake detection.

    Args:
        logits : (B,)  raw model outputs (pre-sigmoid)
        labels : (B,)  binary labels {0: real, 1: fake}

    Returns:
        loss : scalar
    """
    return F.binary_cross_entropy_with_logits(logits, labels.float())
