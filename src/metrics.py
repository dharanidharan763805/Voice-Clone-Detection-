import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)


def compute_eer(y_true, scores):
    """Equal Error Rate and the threshold where it occurs (label 1 = fake)."""
    y_true = np.asarray(y_true)
    fpr, tpr, thr = roc_curve(y_true, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def summarize(y_true, scores, threshold=0.5):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }
    if len(np.unique(y_true)) == 2:
        out["auc"] = float(roc_auc_score(y_true, scores))
        out["eer"], out["eer_threshold"] = compute_eer(y_true, scores)
    else:
        out["auc"] = out["eer"] = out["eer_threshold"] = None
    return out
