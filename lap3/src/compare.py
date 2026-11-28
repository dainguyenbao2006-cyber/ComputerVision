"""Hamming distance comparison and analysis module for Wavelet Image Hashes.

Computes exact Hamming distance, normalized distance, similarity score,
and distance distribution breakdown across different image transformations.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import PAIRS_PATH, RESULTS_DIR
from src.hashing import compute_hashes


def hamming_distance(h1: np.ndarray, h2: np.ndarray) -> int:
    """Calculate the Hamming distance (number of bit positions differing) between two hashes."""
    if len(h1) != len(h2):
        raise ValueError(f"Hash length mismatch: {len(h1)} vs {len(h2)}")
    return int(np.count_nonzero(h1 != h2))


def normalized_hamming(h1: np.ndarray, h2: np.ndarray) -> float:
    """Calculate normalized Hamming distance in range [0.0, 1.0]."""
    if len(h1) == 0:
        return 0.0
    return float(hamming_distance(h1, h2) / len(h1))


def compute_pair_distances(
    df_pairs: pd.DataFrame,
    hashes: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """Compute Hamming distance, normalized distance, and similarity score for each image pair.

    Args:
        df_pairs: DataFrame with 'img1', 'img2', 'label', 'transform'.
        hashes: Dict mapping resolved path string -> 1D boolean array hash.

    Returns:
        New DataFrame with appended columns:
          - 'hamming': integer distance
          - 'hamming_norm': distance divided by hash length
          - 'score': similarity score = 1.0 - hamming_norm
    """
    df_out = df_pairs.copy()
    hamming_list = []
    hamming_norm_list = []
    score_list = []

    for _, row in df_out.iterrows():
        p1 = str(Path(row["img1"]).resolve())
        p2 = str(Path(row["img2"]).resolve())

        h1 = hashes[p1]
        h2 = hashes[p2]

        d = hamming_distance(h1, h2)
        d_norm = d / len(h1)

        hamming_list.append(d)
        hamming_norm_list.append(d_norm)
        score_list.append(1.0 - d_norm)

    df_out["hamming"] = hamming_list
    df_out["hamming_norm"] = hamming_norm_list
    df_out["score"] = score_list

    return df_out


def predict(
    df_dist: pd.DataFrame,
    threshold: float,
    use_normalized: bool = False,
) -> np.ndarray:
    """Predict label (1 = similar, 0 = dissimilar) based on distance threshold.

    If distance <= threshold -> predict 1; else -> predict 0.
    """
    col = "hamming_norm" if use_normalized else "hamming"
    return (df_dist[col].values <= threshold).astype(int)


def plot_distance_histogram(
    df_dist: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Plot overlay histogram of Hamming distances for Similar vs Dissimilar pairs."""
    sim_dist = df_dist[df_dist["label"] == 1]["hamming"]
    dissim_dist = df_dist[df_dist["label"] == 0]["hamming"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.arange(0, df_dist["hamming"].max() + 3) - 0.5

    ax.hist(
        sim_dist,
        bins=bins,
        alpha=0.65,
        color="#2ca02c",
        edgecolor="black",
        label=f"Similar Pairs (Label=1, n={len(sim_dist)})",
        density=True,
    )
    ax.hist(
        dissim_dist,
        bins=bins,
        alpha=0.65,
        color="#d62728",
        edgecolor="black",
        label=f"Dissimilar Pairs (Label=0, n={len(dissim_dist)})",
        density=True,
    )

    ax.set_title("Hamming Distance Distribution: Similar vs Dissimilar Pairs", fontsize=13, fontweight="bold")
    ax.set_xlabel("Hamming Distance (number of differing bits)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=11)

    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved distance histogram to: {save_path}")
    plt.close()


def get_transform_statistics(df_dist: pd.DataFrame) -> pd.DataFrame:
    """Group similar pairs by perturbation type and compute mean/std distance."""
    sim_df = df_dist[df_dist["label"] == 1]
    stats = sim_df.groupby("transform").agg(
        count=("hamming", "count"),
        mean_hamming=("hamming", "mean"),
        std_hamming=("hamming", "std"),
        mean_score=("score", "mean"),
        min_hamming=("hamming", "min"),
        max_hamming=("hamming", "max"),
    ).reset_index()

    stats = stats.sort_values(by="mean_hamming", ascending=True)
    return stats


if __name__ == "__main__":
    # Smoke test and validation
    h_a = np.array([True, False, True, False, True])
    h_b = np.array([True, True, True, False, False])
    # Assert properties
    assert hamming_distance(h_a, h_a) == 0, "Distance to self must be 0"
    assert hamming_distance(h_a, h_b) == hamming_distance(h_b, h_a), "Hamming distance must be symmetric"
    assert hamming_distance(h_a, h_b) == 2, "Bits at pos 1 and 4 differ"
    print("Hamming property asserts passed.")

    if Path(PAIRS_PATH).exists():
        df_p = pd.read_csv(PAIRS_PATH)
        print("Computing hashes for all dataset pairs...")
        cache = compute_hashes(df_p, method="median")
        df_dist = compute_pair_distances(df_p, cache)

        # Save to results
        out_csv = RESULTS_DIR / "pairs_with_distance.csv"
        df_dist.to_csv(out_csv, index=False)
        print(f"Saved pair distances to: {out_csv}")

        # Histogram
        out_png = RESULTS_DIR / "distance_distribution.png"
        plot_distance_histogram(df_dist, save_path=out_png)

        # Transform stats
        stats_df = get_transform_statistics(df_dist)
        print("\nDistance statistics by transformation type:")
        print(stats_df.to_string(index=False))
