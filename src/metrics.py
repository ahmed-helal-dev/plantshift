"""Evaluation metrics, computed with NumPy from true labels and predicted probabilities.

Primary metric: macro-F1 over the classes (every class counts equally, so the large
classes cannot hide the small ones). Uncertainty: bootstrap over test images.
"""
from __future__ import annotations

import numpy as np


def confusion(y, pred, k: int) -> np.ndarray:
    """k x k matrix: rows = true class, columns = predicted class."""
    return np.bincount(np.asarray(y) * k + np.asarray(pred), minlength=k * k).reshape(k, k)


def per_class(y, pred, k: int):
    """Per-class precision, recall, F1 and support (number of true images)."""
    cm = confusion(y, pred, k)
    tp = np.diag(cm).astype(float)
    support, predicted = cm.sum(1), cm.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(precision + recall > 0,
                      2 * precision * recall / (precision + recall), 0.0)
    return precision, recall, f1, support


def macro_f1(y, pred, k: int) -> float:
    """Mean F1 over the classes that occur in y."""
    _, _, f1, support = per_class(y, pred, k)
    return float(f1[support > 0].mean())


def topk_acc(y, probs, k: int) -> float:
    top = np.argsort(-probs, axis=1)[:, :k]
    return float((top == np.asarray(y)[:, None]).any(1).mean())


def ece(y, probs, bins: int = 15) -> float:
    """Expected calibration error: |accuracy - confidence| averaged over confidence bins."""
    conf, correct = probs.max(1), probs.argmax(1) == np.asarray(y)
    edges, total = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (conf > lo) & (conf <= hi)
        if inside.any():
            total += inside.mean() * abs(correct[inside].mean() - conf[inside].mean())
    return float(total)


def summarize(y, probs, crop_of) -> dict:
    """All headline numbers for one prediction file."""
    y = np.asarray(y)
    k, pred = probs.shape[1], probs.argmax(1)
    return {"n": int(len(y)),
            "macro_f1": macro_f1(y, pred, k),
            "top1": float((pred == y).mean()),
            "top3": topk_acc(y, probs, 3),
            "crop_acc": float((crop_of[pred] == crop_of[y]).mean()),   # right plant
            "ece": ece(y, probs)}


def bootstrap(stat, n: int, B: int = 1000, seed: int = 0):
    """Resample the n test images with replacement B times and recompute stat(indices).
    Returns ([2.5th, 97.5th] percentiles, all B values)."""
    rng = np.random.default_rng(seed)
    values = np.array([stat(rng.integers(0, n, n)) for _ in range(B)])
    return np.nanpercentile(values, [2.5, 97.5], axis=0), values
