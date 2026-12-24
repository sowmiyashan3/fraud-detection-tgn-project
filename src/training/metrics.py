"""Metrics suited to rare fraud."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def fraud_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """PR-AUC, ROC-AUC, recall at 1% false positive rate, and the KS statistic."""
    if len(np.unique(labels)) < 2:
        raise ValueError("Metrics need both fraud and non-fraud transactions in the period.")
    fpr, tpr, _ = roc_curve(labels, scores)
    return {
        "pr_auc": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "recall_at_1pct_fpr": float(tpr[fpr <= 0.01].max()),
        "ks": float((tpr - fpr).max()),
        "fraud_rate": float(np.mean(labels)),
    }
