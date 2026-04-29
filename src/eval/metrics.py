from __future__ import annotations
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, log_loss


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    logits = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(logits)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def ece_score(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """
    Expected Calibration Error (ECE) with equal-width bins over confidence.
    probs: [N, C]
    y_true: [N]
    """
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(np.float32)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if not np.any(mask):
            continue
        bin_acc = acc[mask].mean()
        bin_conf = conf[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)

    return float(ece)


def brier_score(probs: np.ndarray, y_true: np.ndarray, n_classes: int) -> float:
    """
    Multi-class Brier score.
    """
    y_onehot = np.zeros((len(y_true), n_classes), dtype=np.float32)
    y_onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))


def nll_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """
    Negative log likelihood.
    """
    eps = 1e-12
    p = np.clip(probs[np.arange(len(y_true)), y_true], eps, 1.0)
    return float(-np.mean(np.log(p)))


def classification_metrics(logits: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> dict:
    probs = softmax(logits, axis=1)
    y_pred = probs.argmax(axis=1)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    ece = ece_score(probs, y_true, n_bins=n_bins)
    brier = brier_score(probs, y_true, n_classes=probs.shape[1])
    nll = nll_score(probs, y_true)
    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "ece": float(ece),
        "brier": float(brier),
        "nll": float(nll),
    }