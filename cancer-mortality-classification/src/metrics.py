# src/metrics.py
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

def qwk(y_true, y_pred, n_classes: int = 3) -> float:
    """
    Quadratic Weighted Kappa, robust to single-class cases (returns 0.0).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    labels = np.arange(n_classes)
    O = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    N = O.sum()
    if N == 0:
        return 0.0
    hist_true = O.sum(axis=1)
    hist_pred = O.sum(axis=0)
    E = np.outer(hist_true, hist_pred) / N
    i = np.arange(n_classes).reshape(-1, 1)
    j = np.arange(n_classes).reshape(1, -1)
    W = ((i - j) ** 2) / ((n_classes - 1) ** 2)
    num = (W * O).sum()
    den = (W * E).sum()
    if den == 0:
        return 0.0
    return float(1.0 - num / den)

def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro",labels=[0,1,2], zero_division=0)

def per_class_f1(y_true, y_pred):
    # returns array [F1_0, F1_1, F1_2]
    return f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)

def macro_ovr_auc(y_true, proba):
    """
    Safe macro OVR AUC:
    - For each class k, compute binary AUC only if both classes (0/1) are present.
    - Average over available classes; if none available, return np.nan.
    """
    y_true = np.asarray(y_true, dtype=int)
    n_classes = proba.shape[1]
    aucs = []
    for k in range(n_classes):
        yk = (y_true == k).astype(int)
        # Need both positives and negatives
        if yk.min() == yk.max():
            continue
        try:
            aucs.append(roc_auc_score(yk, proba[:, k]))
        except ValueError:
            pass
    if len(aucs) == 0:
        return float("nan")
    return float(np.mean(aucs))

def multiclass_brier(y_true, proba):
    """
    Safe multiclass Brier score.
    If proba has fewer columns than the number of labels present in y_true,
    pad missing class columns with zeros to avoid index errors.
    """
    y_true = np.asarray(y_true, dtype=int)
    # choose a safe number of classes to one-hot against
    inferred = (int(y_true.max()) + 1) if y_true.size > 0 else proba.shape[1]
    n_classes = max(proba.shape[1], inferred)
    # pad/truncate proba as needed (alignment to class indices is handled upstream)
    if proba.shape[1] < n_classes:
        pad = np.zeros((proba.shape[0], n_classes - proba.shape[1]))
        proba = np.hstack([proba, pad])
    elif proba.shape[1] > n_classes:
        proba = proba[:, :n_classes]
    y_true_onehot = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((proba - y_true_onehot) ** 2, axis=1)))

def plot_cm_ordered(y_true, y_pred, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["0", "1", "2"], yticklabels=["0", "1", "2"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Ordered Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def plot_roc_pr(y_true, proba, out_roc, out_pr):
    """
    Skip classes where y_true has a single label (no valid ROC/PR).
    Save a placeholder plot if no classes are valid.
    """
    y_true = np.asarray(y_true, dtype=int)
    n_classes = proba.shape[1]
    valid = []

    # ROC
    plt.figure(figsize=(6, 5))
    for k in range(n_classes):
        yk = (y_true == k).astype(int)
        if yk.min() == yk.max():
            continue
        fpr, tpr, _ = roc_curve(yk, proba[:, k])
        plt.plot(fpr, tpr, label=f"Class {k}")
        valid.append(k)
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    title = "ROC (OVR)" if valid else "ROC (OVR) — insufficient class diversity"
    plt.title(title)
    if valid:
        plt.legend()
    plt.tight_layout()
    plt.savefig(out_roc, dpi=200)
    plt.close()

    # PR
    plt.figure(figsize=(6, 5))
    valid = []
    for k in range(n_classes):
        yk = (y_true == k).astype(int)
        if yk.min() == yk.max():
            continue
        p, r, _ = precision_recall_curve(yk, proba[:, k])
        plt.plot(r, p, label=f"Class {k}")
        valid.append(k)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    title = "PR (OVR)" if valid else "PR (OVR) — insufficient class diversity"
    plt.title(title)
    if valid:
        plt.legend()
    plt.tight_layout()
    plt.savefig(out_pr, dpi=200)
    plt.close()

def plot_calibration(y_true, proba, out_path, bins=10):
    pred_label = proba.argmax(axis=1)
    pred_conf = proba.max(axis=1)
    correct = (pred_label == np.asarray(y_true))
    bins_edges = np.linspace(0, 1, bins + 1)
    idx = np.digitize(pred_conf, bins_edges, right=True)
    acc = [correct[idx == b].mean() if np.any(idx == b) else 0 for b in range(1, bins + 1)]
    conf = [pred_conf[idx == b].mean() if np.any(idx == b) else (bins_edges[b-1]+bins_edges[b])/2 for b in range(1, bins + 1)]

    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.plot(conf, acc, marker="o")
    plt.xlabel("Mean predicted confidence")
    plt.ylabel("Observed accuracy")
    plt.title("Calibration")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
