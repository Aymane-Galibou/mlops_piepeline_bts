from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

import numpy as np

def compute_metrics(prefix: str, y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(np.int8)
    return {
        f"{prefix}_roc_auc": float(roc_auc_score(y_true, y_prob)),
        f"{prefix}_pr_auc": float(average_precision_score(y_true, y_prob)),
        f"{prefix}_logloss": float(log_loss(y_true, y_prob)),
        f"{prefix}_accuracy": float(accuracy_score(y_true, y_pred)),
        f"{prefix}_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def get_metrics_set(y_val,val_prob,y_test,test_prob,best_thresh,best_iteration,best_val_accu,total_train_rows,current_iteration):
    metrics = {}
    metrics.update(compute_metrics("val", y_val, val_prob, best_thresh))
    metrics.update(compute_metrics("test", y_test, test_prob, best_thresh))
    metrics["best_iteration"] = float(best_iteration or current_iteration)
    metrics["best_threshold"] = best_thresh
    metrics["val_best_accu_at_tuned_thresh"] = best_val_accu
    metrics["train_rows"] = float(total_train_rows)
    metrics["val_rows"] = float(len(y_val))
    metrics["test_rows"] = float(len(y_test))

    return metrics

def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.15, 0.85, 71):
        score = accuracy_score(y_true, (y_prob >= thresh).astype(np.int8))

        if score> best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return best_thresh, float(best_f1)