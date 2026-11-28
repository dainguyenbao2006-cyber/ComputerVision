"""Wavelet Hash Generation Module.

Implements perceptual image hashing using multi-level 2D Wavelet approximation
and detail subbands with various quantization strategies (median, mean, multiband, sign).
"""

from pathlib import Path
from typing import Dict, Optional, Union
import cv2
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_METHOD,
    HASH_SIDE,
    IMG_SIZE,
    LEVEL,
    REMOVE_DC,
    WAVELET,
)
from src.dataset import load_image
from src.wavelet_features import wavelet_decompose


def wavelet_hash(
    img: Union[np.ndarray, str, Path],
    wavelet: str = WAVELET,
    level: int = LEVEL,
    hash_side: int = HASH_SIDE,
    method: str = DEFAULT_METHOD,
    remove_dc: bool = REMOVE_DC,
) -> np.ndarray:
    """Generate a binary hash vector for an image using wavelet coefficients.

    Args:
        img: 2D image array or file path.
        wavelet: Wavelet family (e.g. 'haar', 'db2', 'db4', 'sym4', 'bior1.3').
        level: Decomposition depth.
        hash_side: Side length of the quantized subband (e.g. 8 for 64-bit, 16 for 256-bit).
        method: Quantization strategy:
                - 'median': LL thresholded by median(LL).
                - 'mean': LL thresholded by mean(LL).
                - 'multiband': LL + LH + HL concatenated, each thresholded by its median.
                - 'sign': detail coefficients thresholded by sign (val > 0).
        remove_dc: If True, suppresses DC component (cA[0, 0] = 0) to improve
                   robustness against global brightness shifts.

    Returns:
        1D boolean numpy array representing the perceptual hash.
    """
    if isinstance(img, (str, Path)):
        img = load_image(img, size=IMG_SIZE)

    # 1. 2D Wavelet decomposition
    coeffs = wavelet_decompose(img, wavelet=wavelet, level=level)
    cA = coeffs[0].copy()

    # 2. Remove DC component if requested
    if remove_dc:
        cA[0, 0] = 0.0

    # 3. Resize approximation to (hash_side, hash_side) if needed
    if cA.shape[0] != hash_side or cA.shape[1] != hash_side:
        cA = cv2.resize(cA, (hash_side, hash_side), interpolation=cv2.INTER_AREA)

    # 4. Quantization based on chosen method
    if method == "median":
        med = float(np.median(cA))
        bits = (cA > med).flatten()

    elif method == "mean":
        mean_val = float(np.mean(cA))
        bits = (cA > mean_val).flatten()

    elif method == "multiband":
        # Multi-band: Combines LL, LH, and HL subbands for rich structural info
        cH_n, cV_n, _ = coeffs[1]
        if cH_n.shape[0] != hash_side or cH_n.shape[1] != hash_side:
            cH_n = cv2.resize(cH_n, (hash_side, hash_side), interpolation=cv2.INTER_AREA)
        if cV_n.shape[0] != hash_side or cV_n.shape[1] != hash_side:
            cV_n = cv2.resize(cV_n, (hash_side, hash_side), interpolation=cv2.INTER_AREA)

        b_ll = (cA > np.median(cA)).flatten()
        b_lh = (cH_n > np.median(cH_n)).flatten()
        b_hl = (cV_n > np.median(cV_n)).flatten()
        bits = np.concatenate([b_ll, b_lh, b_hl])

    elif method == "sign":
        # Sign of detail coefficients at the coarsest level
        cH_n, cV_n, cD_n = coeffs[1]
        detail_avg = (cH_n + cV_n + cD_n) / 3.0
        if detail_avg.shape[0] != hash_side or detail_avg.shape[1] != hash_side:
            detail_avg = cv2.resize(detail_avg, (hash_side, hash_side), interpolation=cv2.INTER_AREA)
        bits = (detail_avg > 0.0).flatten()

    else:
        raise ValueError(f"Unknown hashing method: '{method}'. Choose from 'median', 'mean', 'multiband', 'sign'.")

    return bits.astype(bool)


def hash_to_hex(h: np.ndarray) -> str:
    """Convert a 1D boolean numpy array hash to a compact hexadecimal string."""
    # Pad to multiple of 8 bits if needed
    pad_len = (8 - (len(h) % 8)) % 8
    if pad_len > 0:
        h_padded = np.pad(h, (0, pad_len), mode="constant", constant_values=False)
    else:
        h_padded = h

    # Pack bits into bytes
    packed_bytes = np.packbits(h_padded.astype(np.uint8))
    return packed_bytes.tobytes().hex()


def hex_to_hash(hex_str: str, n_bits: int) -> np.ndarray:
    """Reconstruct a 1D boolean numpy array hash from a hexadecimal string."""
    byte_data = bytes.fromhex(hex_str)
    unpacked = np.unpackbits(np.frombuffer(byte_data, dtype=np.uint8))
    return unpacked[:n_bits].astype(bool)


def compute_hashes(
    df_pairs: pd.DataFrame,
    **hash_kwargs,
) -> Dict[str, np.ndarray]:
    """Compute and cache wavelet hashes for all unique image paths referenced in df_pairs.

    Args:
        df_pairs: DataFrame containing 'img1' and 'img2' path columns.
        **hash_kwargs: Arguments forwarded to `wavelet_hash`.

    Returns:
        Dict mapping resolved string path -> 1D boolean hash array.
    """
    unique_paths = pd.unique(df_pairs[["img1", "img2"]].values.ravel())
    hash_cache: Dict[str, np.ndarray] = {}

    for p in unique_paths:
        p_str = str(Path(p).resolve())
        if p_str not in hash_cache:
            img = load_image(p_str, size=IMG_SIZE)
            h = wavelet_hash(img, **hash_kwargs)
            hash_cache[p_str] = h

    return hash_cache


if __name__ == "__main__":
    from src.config import AUG_DIR, RAW_DIR
    raw_files = sorted(Path(RAW_DIR).glob("*.jpg")) + sorted(Path(RAW_DIR).glob("*.png"))
    if not raw_files:
        print("No raw images found.")
    else:
        img_path = raw_files[0]
        img = load_image(img_path)

        # Baseline hash (median)
        h_median = wavelet_hash(img, method="median")
        hex_val = hash_to_hex(h_median)
        recovered = hex_to_hash(hex_val, len(h_median))

        print(f"Image: {img_path.name}")
        print(f"Hash bits (first 32 of {len(h_median)}): {h_median[:32].astype(int).tolist()}")
        print(f"Hash hex: {hex_val}")
        print(f"Hex round-trip match: {np.array_equal(h_median, recovered)}")

        # Check self-distance
        dist_self = np.count_nonzero(h_median != wavelet_hash(img, method="median"))
        print(f"Self-distance (identical image): {dist_self} (must be 0)")
        assert dist_self == 0, "Self-distance must be zero!"

        # Check augmented image distance
        aug_files = list(Path(AUG_DIR).glob(f"{img_path.stem}_*"))
        if aug_files:
            aug_img = load_image(aug_files[0])
            h_aug = wavelet_hash(aug_img, method="median")
            dist_aug = np.count_nonzero(h_median != h_aug)
            print(f"Distance to augmented '{aug_files[0].name}': {dist_aug}/{len(h_median)} bits")

        # Test other variants
        for m in ["mean", "multiband", "sign"]:
            h_var = wavelet_hash(img, method=m)
            print(f"Method: {m:<10} | Hash size: {len(h_var)} bits | Hex: {hash_to_hex(h_var)[:16]}...")
