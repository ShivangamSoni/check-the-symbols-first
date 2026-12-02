"""Metrics.

Headline macro-F1 = the official Memotion Task B metric: for each label, the mean of the F1 of the positive
and the negative class; then the mean over the four labels. (Positive-class F1 alone is degenerate on
Memotion: predicting every meme positive gives 0.756 on validation.) Positive-class F1 is kept as a
secondary metric. Also PR-AUC, ECE (15 bins), Brier, sentiment macro-F1.
"""
import numpy as np
from sklearn.metrics import f1_score, average_precision_score

GRID = np.round(np.arange(0.10, 0.9001, 0.01), 2)


def f1_bin(y, yhat):
    tp = (y * yhat).sum(0); fp = ((1 - y) * yhat).sum(0); fn = (y * (1 - yhat)).sum(0)
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)


def f1_cls_avg(y, yhat):
    """Per column: mean of positive-class and negative-class F1."""
    return 0.5 * (f1_bin(y, yhat) + f1_bin(1 - y, 1 - yhat))


def tune_thresholds(P, Y):
    """Per-label threshold from a 0.10-0.90 grid maximising the class-averaged F1 on (P, Y)."""
    th = np.zeros(P.shape[1])
    for j in range(P.shape[1]):
        yh = (P[:, j:j + 1] >= GRID[None, :]).astype(float)          # N x G
        f = f1_cls_avg(np.repeat(Y[:, j:j + 1].astype(float), len(GRID), 1), yh)
        th[j] = GRID[int(np.argmax(f))]
    return th


def per_label_f1(P, Y, th):
    """Class-averaged F1 per label (official Memotion Task B per-label score)."""
    return f1_cls_avg(Y.astype(float), (P >= th[None, :]).astype(float))


def per_label_pos_f1(P, Y, th):
    return f1_bin(Y.astype(float), (P >= th[None, :]).astype(float))


def macro_f1(P, Y, th):
    return float(per_label_f1(P, Y, th).mean())


def ece_binary(p, y, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def all_metrics(P, Y, th, S_prob=None, S=None, prefix=""):
    pl = per_label_f1(P, Y, th); pp = per_label_pos_f1(P, Y, th)
    out = {f"{prefix}macro_f1": float(pl.mean()), f"{prefix}pos_f1": float(pp.mean())}
    for j, l in enumerate(["hum", "sar", "off", "mot"]):
        out[f"{prefix}f1_{l}"] = float(pl[j])
        out[f"{prefix}posf1_{l}"] = float(pp[j])
    out[f"{prefix}pr_auc"] = float(np.mean([average_precision_score(Y[:, j], P[:, j]) for j in range(Y.shape[1])]))
    out[f"{prefix}ece"] = float(np.mean([ece_binary(P[:, j], Y[:, j]) for j in range(Y.shape[1])]))
    out[f"{prefix}brier"] = float(np.mean((P - Y) ** 2))
    if S_prob is not None and S is not None:
        out[f"{prefix}sent_macro_f1"] = float(f1_score(S, S_prob.argmax(1), average="macro"))
    return out
