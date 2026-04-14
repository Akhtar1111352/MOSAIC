"""
utils/metrics.py
----------------
Evaluation metrics for multilingual speech deepfake detection.
Primary metric: EER (Equal Error Rate), consistent with SpeechFake-MD
and MLAAD benchmark protocols.
"""

import numpy as np
from sklearn.metrics import roc_curve, f1_score, accuracy_score


def compute_eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """EER in percent. labels: {0=real, 1=fake}, scores: fake prob."""
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float(np.mean([fpr[idx], fnr[idx]])) * 100.0


def compute_accuracy(labels: np.ndarray, scores: np.ndarray,
                     threshold: float = 0.5) -> float:
    preds = (scores >= threshold).astype(int)
    return accuracy_score(labels, preds) * 100.0


def compute_macro_f1(labels: np.ndarray, scores: np.ndarray,
                     threshold: float = 0.5) -> float:
    preds = (scores >= threshold).astype(int)
    return f1_score(labels, preds, average="macro") * 100.0


def compute_all_metrics(labels: np.ndarray, scores: np.ndarray,
                        threshold: float = 0.5) -> dict:
    return {
        "eer":      compute_eer(labels, scores),
        "accuracy": compute_accuracy(labels, scores, threshold),
        "macro_f1": compute_macro_f1(labels, scores, threshold),
    }


def print_metrics(metrics: dict, prefix: str = "") -> None:
    tag = f"[{prefix}] " if prefix else ""
    print(
        f"{tag}"
        f"EER: {metrics['eer']:.2f}% | "
        f"Acc: {metrics['accuracy']:.2f}% | "
        f"F1: {metrics['macro_f1']:.2f}"
    )
