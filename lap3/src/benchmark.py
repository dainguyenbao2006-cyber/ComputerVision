"""Benchmark module for comparing Wavelet Hashing configurations and baseline algorithms.

Evaluates combinations of wavelets, levels, hash sizes, and quantization strategies,
as well as standard baselines (aHash, pHash, dHash, wHash from imagehash).
Generates benchmark.csv and a multi-ROC curve plot.
"""

from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.compare import (
    compute_pair_distances,
    hamming_distance,
    predict,
)
from src.config import PAIRS_PATH, RESULTS_DIR
from src.dataset import load_image
from src.evaluate import (
    best_threshold,
    compute_metrics,
    compute_roc_auc,
    sweep_thresholds,
)
from src.hashing import compute_hashes, wavelet_hash


def compute_baseline_hash(img_path: Union[str, Path], algo: str) -> np.ndarray:
    """Compute perceptual hash using external imagehash library (aHash, pHash, dHash, wHash)."""
    import imagehash
    pil_img = Image.open(str(img_path)).convert("L")
    if algo == "ahash":
        h = imagehash.average_hash(pil_img)
    elif algo == "phash":
        h = imagehash.phash(pil_img)
    elif algo == "dhash":
        h = imagehash.dhash(pil_img)
    elif algo == "whash":
        h = imagehash.whash(pil_img)
    else:
        raise ValueError(f"Unknown imagehash algorithm: '{algo}'")
    return h.hash.flatten()


def run_benchmark(
    df_pairs: pd.DataFrame,
    configs: Optional[List[Dict]] = None,
    include_baselines: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Tuple[np.ndarray, np.ndarray, float]]]:
    """Execute grid benchmark across multiple hashing setups.

    Args:
        df_pairs: Pair dataset with 'img1', 'img2', 'label'.
        configs: List of configuration dictionaries.
        include_baselines: If True, evaluates aHash, pHash, dHash, wHash.

    Returns:
        (summary_df, roc_data_dict)
    """
    if configs is None:
        # Curated representative grid for robust, speedy comparison
        configs = [
            # 1. Default baseline
            {"name": "Haar (L5, 8x8, median)", "wavelet": "haar", "level": 5, "hash_side": 8, "method": "median"},
            # 2. Quantization method comparison
            {"name": "Haar (L5, 8x8, mean)", "wavelet": "haar", "level": 5, "hash_side": 8, "method": "mean"},
            {"name": "Haar (L5, 8x8, multiband)", "wavelet": "haar", "level": 5, "hash_side": 8, "method": "multiband"},
            {"name": "Haar (L5, 8x8, sign)", "wavelet": "haar", "level": 5, "hash_side": 8, "method": "sign"},
            # 3. Wavelet family comparison
            {"name": "Daubechies-2 (db2, L5, 8x8)", "wavelet": "db2", "level": 5, "hash_side": 8, "method": "median"},
            {"name": "Daubechies-4 (db4, L5, 8x8)", "wavelet": "db4", "level": 5, "hash_side": 8, "method": "median"},
            {"name": "Symlet-4 (sym4, L5, 8x8)", "wavelet": "sym4", "level": 5, "hash_side": 8, "method": "median"},
            {"name": "Biorthogonal-1.3 (bior1.3, L5, 8x8)", "wavelet": "bior1.3", "level": 5, "hash_side": 8, "method": "median"},
            # 4. Level comparison
            {"name": "Haar (L3, 8x8, median)", "wavelet": "haar", "level": 3, "hash_side": 8, "method": "median"},
            {"name": "Haar (L4, 8x8, median)", "wavelet": "haar", "level": 4, "hash_side": 8, "method": "median"},
            # 5. Hash resolution comparison (16x16 = 256 bits)
            {"name": "Haar (L5, 16x16, median)", "wavelet": "haar", "level": 5, "hash_side": 16, "method": "median"},
        ]

    unique_paths = list(pd.unique(df_pairs[["img1", "img2"]].values.ravel()))
    y_true = df_pairs["label"].values
    results = []
    roc_dict = {}

    print(f"Starting Benchmark across {len(configs)} Wavelet configurations...")

    # 1. Evaluate Wavelet Configurations
    for cfg in configs:
        name = cfg.get("name", f"{cfg['wavelet']}_{cfg['method']}_{cfg['hash_side']}")
        wavelet = cfg.get("wavelet", "haar")
        level = cfg.get("level", 5)
        hash_side = cfg.get("hash_side", 8)
        method = cfg.get("method", "median")

        # Time hash generation
        t0 = time.perf_counter()
        cache = {}
        for p in unique_paths:
            img = load_image(p)
            cache[p] = wavelet_hash(img, wavelet=wavelet, level=level, hash_side=hash_side, method=method)
        elapsed_sec = time.perf_counter() - t0
        time_ms_per_image = (elapsed_sec / len(unique_paths)) * 1000.0

        # Compute pair distances & scores
        df_dist = compute_pair_distances(df_pairs, cache)
        scores = df_dist["score"].values

        # ROC & Sweep
        fpr, tpr, auc_val = compute_roc_auc(y_true, scores)
        roc_dict[name] = (fpr, tpr, auc_val)

        sweep_df = sweep_thresholds(df_dist)
        opt_t = best_threshold(sweep_df, criterion="youden")
        y_pred = predict(df_dist, threshold=opt_t)
        metrics = compute_metrics(y_true, y_pred)

        results.append({
            "config": name,
            "wavelet": wavelet,
            "level": level,
            "hash_side": hash_side,
            "method": method,
            "auc": auc_val,
            "accuracy": metrics["accuracy"],
            "sensitivity": metrics["sensitivity"],
            "specificity": metrics["specificity"],
            "precision": metrics["precision"],
            "f1": metrics["f1"],
            "best_threshold": opt_t,
            "time_ms_per_image": time_ms_per_image,
        })
        print(f"  [DONE] {name:<35} | AUC: {auc_val:.4f} | Acc: {metrics['accuracy']*100:.1f}% | Time: {time_ms_per_image:.2f}ms/img")

    # 2. Evaluate External ImageHash Baselines if requested
    if include_baselines:
        print("\nEvaluating ImageHash Baselines (aHash, pHash, dHash, wHash)...")
        baselines = ["ahash", "phash", "dhash", "whash"]
        for algo in baselines:
            name = f"Baseline: {algo.upper()}"
            t0 = time.perf_counter()
            cache = {p: compute_baseline_hash(p, algo) for p in unique_paths}
            elapsed_sec = time.perf_counter() - t0
            time_ms_per_image = (elapsed_sec / len(unique_paths)) * 1000.0

            df_dist = compute_pair_distances(df_pairs, cache)
            scores = df_dist["score"].values

            fpr, tpr, auc_val = compute_roc_auc(y_true, scores)
            roc_dict[name] = (fpr, tpr, auc_val)

            sweep_df = sweep_thresholds(df_dist)
            opt_t = best_threshold(sweep_df, criterion="youden")
            y_pred = predict(df_dist, threshold=opt_t)
            metrics = compute_metrics(y_true, y_pred)

            results.append({
                "config": name,
                "wavelet": "-",
                "level": "-",
                "hash_side": 8,
                "method": algo,
                "auc": auc_val,
                "accuracy": metrics["accuracy"],
                "sensitivity": metrics["sensitivity"],
                "specificity": metrics["specificity"],
                "precision": metrics["precision"],
                "f1": metrics["f1"],
                "best_threshold": opt_t,
                "time_ms_per_image": time_ms_per_image,
            })
            print(f"  [DONE] {name:<35} | AUC: {auc_val:.4f} | Acc: {metrics['accuracy']*100:.1f}% | Time: {time_ms_per_image:.2f}ms/img")

    summary_df = pd.DataFrame(results).sort_values(by="auc", ascending=False).reset_index(drop=True)
    return summary_df, roc_dict


def plot_multi_roc(
    roc_dict: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    save_path: Optional[Union[str, Path]] = None,
    top_k: int = 6,
) -> None:
    """Plot multi-curve ROC overlay for top performing setups and baselines."""
    # Sort by AUC descending
    sorted_items = sorted(roc_dict.items(), key=lambda kv: kv[1][2], reverse=True)
    selected = sorted_items[:top_k]

    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = plt.get_cmap("tab10")

    for idx, (name, (fpr, tpr, auc_val)) in enumerate(selected):
        ax.plot(fpr, tpr, lw=2.2, color=cmap(idx), label=f"{name} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Random Chance")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    ax.set_title("Multi-Configuration ROC Benchmark Comparison", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=9.5)

    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved multi-ROC curve to: {save_path}")
    plt.close()


if __name__ == "__main__":
    if not Path(PAIRS_PATH).exists():
        print(f"Missing {PAIRS_PATH}. Run src.dataset first.")
    else:
        df_p = pd.read_csv(PAIRS_PATH)
        bench_df, rocs = run_benchmark(df_p, include_baselines=True)

        out_csv = RESULTS_DIR / "benchmark.csv"
        bench_df.to_csv(out_csv, index=False)
        print(f"\nSaved benchmark results to: {out_csv}")

        out_png = RESULTS_DIR / "benchmark_multi_roc.png"
        plot_multi_roc(rocs, save_path=out_png, top_k=6)

        print("\nTOP 5 CONFIGURATIONS BY AUC:")
        cols_to_show = ["config", "auc", "accuracy", "sensitivity", "specificity", "time_ms_per_image"]
        print(bench_df[cols_to_show].head(5).to_string(index=False))
