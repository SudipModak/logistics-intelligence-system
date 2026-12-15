import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def evaluate_predictions(y_true, y_prob, top_k_pct=0.10):
    """Compute ranking, top-K ops queue, and probability calibration metrics."""

    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    n = len(y_true_arr)
    k = max(1, int(n * top_k_pct))

    top_idx = np.argsort(y_prob_arr)[::-1][:k]
    top_hits = int(y_true_arr[top_idx].sum())
    total_positives = int(y_true_arr.sum())

    precision_at_k = top_hits / k
    recall_at_k = top_hits / total_positives if total_positives > 0 else 0.0

    return {
        "sample": n,
        "positive_rate": round(float(y_true_arr.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4),
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)), 4),
        f"precision_at{int(top_k_pct * 100)}pct": round(precision_at_k, 4),
        f"recall_at_{int(top_k_pct * 100)}pct": round(recall_at_k, 4),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 4),
    }
