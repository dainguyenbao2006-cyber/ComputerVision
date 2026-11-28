"""Evaluation module for Wavelet Image Similarity.

Computes classification metrics (Accuracy, Sensitivity/Recall, Specificity, Precision, F1),
performs threshold sweeping (Youden's J, Max Accuracy), plots ROC curve and Confusion Matrix.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.compare import predict
from src.config import RESULTS_DIR


def confusion_values(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, int, int, int]:
    """Compute confusion matrix components (TP, TN, FP, FN).

    Positive class (1) represents 'Similar', Negative class (0) represents 'Dissimilar'.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    return tp, tn, fp, fn


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate Accuracy, Sensitivity, Specificity, Precision, F1-score."""
    tp, tn, fp, fn = confusion_values(y_true, y_pred)
    total = tp + tn + fp + fn

    accuracy = (tp + tn) / total if total > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Recall / TPR
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # TNR
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * precision * sensitivity / (precision + sensitivity)) if (precision + sensitivity) > 0 else 0.0

    return {
        "accuracy": float(accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "f1": float(f1),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def sweep_thresholds(
    df_dist: pd.DataFrame,
    thresholds: Optional[np.ndarray] = None,
    use_normalized: bool = False,
) -> pd.DataFrame:
    """Evaluate performance across an array of distance cutoffs.

    Returns:
        pd.DataFrame with columns: threshold, accuracy, sensitivity, specificity, youden_j, precision, f1.
    """
    col = "hamming_norm" if use_normalized else "hamming"
    y_true = df_dist["label"].values

    if thresholds is None:
        max_val = int(df_dist[col].max()) if not use_normalized else 1.0
        if use_normalized:
            thresholds = np.linspace(0.0, 1.0, 101)
        else:
            thresholds = np.arange(0, max_val + 2, 1)

    records = []
    for t in thresholds:
        y_pred = predict(df_dist, threshold=t, use_normalized=use_normalized)
        m = compute_metrics(y_true, y_pred)
        m["threshold"] = t
        m["youden_j"] = m["sensitivity"] + m["specificity"] - 1.0
        records.append(m)

    df_sweep = pd.DataFrame(records)
    return df_sweep


def best_threshold(sweep_df: pd.DataFrame, criterion: str = "youden") -> float:
    """Find the optimal threshold based on Youden's J statistic or maximum Accuracy."""
    if criterion == "youden":
        best_row = sweep_df.loc[sweep_df["youden_j"].idxmax()]
    elif criterion == "accuracy":
        best_row = sweep_df.loc[sweep_df["accuracy"].idxmax()]
    elif criterion == "f1":
        best_row = sweep_df.loc[sweep_df["f1"].idxmax()]
    else:
        raise ValueError(f"Unknown criterion: {criterion}. Use 'youden', 'accuracy', or 'f1'.")

    return float(best_row["threshold"])


def compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute ROC curve (FPR, TPR) and Area Under the Curve (AUC) using pure NumPy."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)

    desc_indices = np.argsort(scores)[::-1]
    y_sorted = y_true[desc_indices]
    scores_sorted = scores[desc_indices]

    # Threshold points where score changes
    distinct_mask = np.diff(scores_sorted, append=np.nan) != 0
    threshold_idxs = np.where(distinct_mask)[0]

    tps = np.cumsum(y_sorted == 1)[threshold_idxs]
    fps = np.cumsum(y_sorted == 0)[threshold_idxs]

    # Prepend (0, 0) for origin
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))

    tpr = tps / n_pos if n_pos > 0 else np.zeros_like(tps, dtype=float)
    fpr = fps / n_neg if n_neg > 0 else np.zeros_like(fps, dtype=float)

    # Trapezoidal numerical integration for AUC
    roc_auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr, tpr, roc_auc


def plot_roc(
    y_true: np.ndarray,
    scores: np.ndarray,
    label: str = "Wavelet Hash",
    save_path: Optional[Union[str, Path]] = None,
) -> float:
    """Plot ROC curve with AUC displayed in legend, with random baseline reference."""
    fpr, tpr, roc_auc = compute_roc_auc(y_true, scores)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#1f77b4", lw=2.5, label=f"{label} (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Random Chance (AUC = 0.5000)")

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    ax.set_title("Receiver Operating Characteristic (ROC) Curve", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=11)

    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved ROC plot to: {save_path}")
    plt.close()

    return roc_auc


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: Optional[float] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot annotated Confusion Matrix heatmap."""
    tp, tn, fp, fn = confusion_values(y_true, y_pred)
    matrix = np.array([[tn, fp], [fn, tp]])

    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)

    classes = ["Dissimilar (0)", "Similar (1)"]
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(classes, fontsize=10)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(classes, fontsize=10)

    # Annotate cells
    thresh_val = matrix.max() / 2.0
    cell_labels = [
        [f"TN\n{tn}", f"FP\n{fp}"],
        [f"FN\n{fn}", f"TP\n{tp}"]
    ]
    for i in range(2):
        for j in range(2):
            color = "white" if matrix[i, j] > thresh_val else "black"
            ax.text(j, i, cell_labels[i][j], ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    title_str = "Confusion Matrix"
    if threshold is not None:
        title_str += f" (Threshold = {threshold})"
    ax.set_title(title_str, fontsize=12, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_xlabel("Predicted Label", fontsize=11)

    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved confusion matrix to: {save_path}")
    plt.close()


def evaluate_pipeline(df_dist: pd.DataFrame) -> Tuple[pd.DataFrame, float, Dict[str, float]]:
    """Complete evaluation pipeline execution: sweep, best threshold, metrics, and plots."""
    sweep_df = sweep_thresholds(df_dist)
    opt_t = best_threshold(sweep_df, criterion="youden")

    y_true = df_dist["label"].values
    y_pred = predict(df_dist, threshold=opt_t)
    metrics = compute_metrics(y_true, y_pred)
    metrics["best_threshold"] = opt_t

    # Save metrics table
    metrics_df = pd.DataFrame([metrics])
    metrics_path = RESULTS_DIR / "metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Saved evaluation metrics to: {metrics_path}")

    # Plot ROC
    roc_path = RESULTS_DIR / "roc_curve.png"
    auc_val = plot_roc(y_true, df_dist["score"].values, label="Wavelet Hash (Haar, L5)", save_path=roc_path)
    metrics["auc"] = auc_val

    # Plot Confusion Matrix
    cm_path = RESULTS_DIR / "confusion_matrix.png"
    plot_confusion_matrix(y_true, y_pred, threshold=opt_t, save_path=cm_path)

    print("=" * 60)
    print(f"OPTIMAL THRESHOLD (Youden's J): T = {opt_t}")
    print(f"ROC AUC:      {auc_val:.4f}")
    print(f"Accuracy:     {metrics['accuracy'] * 100:.2f}%")
    print(f"Sensitivity:  {metrics['sensitivity'] * 100:.2f}% (Recall / TPR)")
    print(f"Specificity:  {metrics['specificity'] * 100:.2f}% (TNR)")
    print(f"Precision:    {metrics['precision'] * 100:.2f}%")
    print(f"F1-score:     {metrics['f1']:.4f}")
    print("=" * 60)

    return sweep_df, opt_t, metrics


if __name__ == "__main__":
    dist_file = RESULTS_DIR / "pairs_with_distance.csv"
    if not dist_file.exists():
        print("Missing pairs_with_distance.csv. Run src.compare first.")
    else:
        df_dist = pd.read_csv(dist_file)
        evaluate_pipeline(df_dist)
