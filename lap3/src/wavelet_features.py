"""Wavelet feature extraction module using 2D Discrete Wavelet Transform (DWT).

Decomposes 2D images into multi-level approximation (cA / LL) and detail
coefficients (cH, cV, cD) using PyWavelets.
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np
import pywt

from src.config import (
    IMG_SIZE,
    LEVEL,
    MODE,
    RESULTS_DIR,
    WAVELET,
)
from src.dataset import load_image


def wavelet_decompose(
    img: np.ndarray,
    wavelet: str = WAVELET,
    level: Optional[int] = LEVEL,
    mode: str = MODE,
) -> List[Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Perform 2D multi-level wavelet decomposition on a grayscale image.

    Args:
        img: 2D array [0, 255] or [0, 1].
        wavelet: Wavelet family name (e.g. 'haar', 'db2', 'db4', 'sym4', 'bior1.3').
        level: Decomposition depth. If None, uses max allowable level.
        mode: Signal extension mode ('symmetric', 'periodization', etc.).

    Returns:
        List of coefficients: [cA_n, (cH_n, cV_n, cD_n), ..., (cH_1, cV_1, cD_1)].
    """
    # Normalize image to float in [0, 1] if not already normalized
    img_norm = img.astype(np.float64)
    if img_norm.max() > 1.0:
        img_norm = img_norm / 255.0

    # Ensure level does not exceed max possible for image dimension & wavelet
    max_level = pywt.dwt_max_level(min(img.shape), wavelet)
    if level is None:
        level = max_level
    else:
        level = min(level, max_level)

    coeffs = pywt.wavedec2(img_norm, wavelet=wavelet, mode=mode, level=level)
    return coeffs


def get_approx(
    coeffs: List[Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]]
) -> np.ndarray:
    """Extract approximation coefficients cA (LL) at the coarsest level."""
    return coeffs[0]


def get_wavelet_matrix(
    coeffs: List[Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]]
) -> Tuple[np.ndarray, list]:
    """Combine multi-level wavelet coefficients into a single 2D composite array.

    Returns:
        (arr, slices): 2D composite coefficient matrix and coefficient slice locations.
    """
    arr, slices = pywt.coeffs_to_array(coeffs)
    return arr, slices


def visualize_decomposition(
    img: np.ndarray,
    wavelet: str = WAVELET,
    level: int = LEVEL,
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """Visualize original image, LL (approximation), and first-level details (LH, HL, HH)."""
    coeffs = wavelet_decompose(img, wavelet=wavelet, level=level)
    cA = coeffs[0]
    # Details at coarsest level (level n)
    cH_n, cV_n, cD_n = coeffs[1]

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    titles = [
        "Original Image",
        f"LL (cA_{level}) - Approx",
        f"LH (cH_{level}) - Horiz",
        f"HL (cV_{level}) - Vert",
        f"HH (cD_{level}) - Diag",
    ]
    images = [img, cA, cH_n, cV_n, cD_n]
    cmaps = ["gray", "gray", "magma", "magma", "magma"]

    for ax, im, title, cmap in zip(axes, images, titles, cmaps):
        pos = ax.imshow(im, cmap=cmap)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")
        fig.colorbar(pos, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved wavelet visualization to: {save_path}")
    plt.close()


def print_wavelet_shapes(
    img: np.ndarray,
    wavelets: Optional[List[str]] = None,
    level: int = LEVEL,
) -> dict:
    """Inspect and print the shape of cA for different wavelet families."""
    if wavelets is None:
        wavelets = ["haar", "db2", "db4", "sym4", "bior1.3"]

    results = {}
    print(f"\nDecomposition Level: {level} (Image shape: {img.shape})")
    print(f"{'Wavelet':<12} | {'cA Shape':<12} | {'Max Level':<10}")
    print("-" * 40)
    for w in wavelets:
        max_l = pywt.dwt_max_level(min(img.shape), w)
        eff_l = min(level, max_l)
        coeffs = wavelet_decompose(img, wavelet=w, level=eff_l)
        cA = get_approx(coeffs)
        results[w] = cA.shape
        print(f"{w:<12} | {str(cA.shape):<12} | {max_l:<10}")

    return results


if __name__ == "__main__":
    from src.config import RAW_DIR
    raw_files = list(Path(RAW_DIR).glob("*.jpg")) + list(Path(RAW_DIR).glob("*.png"))
    if not raw_files:
        print("No raw images found. Please run src.dataset first.")
    else:
        sample_img = load_image(raw_files[0])
        print(f"Testing wavelet decomposition on: {raw_files[0].name}")
        out_fig = RESULTS_DIR / "wavelet_decomposition_sample.png"
        visualize_decomposition(sample_img, wavelet=WAVELET, level=LEVEL, save_path=out_fig)
        print_wavelet_shapes(sample_img)
