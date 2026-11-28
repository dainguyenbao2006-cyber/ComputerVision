"""Dataset preparation and pair construction for Wavelet Image Similarity.

Provides image loading, category mapping for the user's real dataset
(Landscape, Animals, Food, Sports Balls, Household Objects), and pair construction:
  - Similar pairs (Label = 1): two different real images from the SAME category.
  - Dissimilar pairs (Label = 0): two real images from DIFFERENT categories.

Does NOT generate synthetic/augmented images for the primary dataset evaluation.
"""

from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple, Union
import random
import cv2
import numpy as np
import pandas as pd

from src.config import (
    AUG_DIR,
    DATA_DIR,
    IMG_SIZE,
    PAIRS_PATH,
    RAW_DIR,
    SEED,
)

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif"}

# Ground truth category mapping for the user's 51 downloaded images
CATEGORY_PATTERNS = {
    "landscape": [
        "phong-canh-viet-nam-ha-",
        "na-hang-terraced-fields-",
    ],
    "sports_balls": [
        "images.jfif",
        "images (1).jfif",
        "images (2).jfif",
        "images (3).jfif",
        "images (4).jfif",
        "images (5).jfif",
        "images (6).jfif",
        "images (7).jfif",
        "images (8).jfif",
        "images (9).jfif",
        "images (28).jfif",
        "source_bruno_10.jpg",
    ],
    "animals": [
        "images (10).jfif",
        "images (11).jfif",
        "images (12).jfif",
        "images (13).jfif",
        "images (14).jfif",
        "images (15).jfif",
        "images (16).jfif",
        "images (17).jfif",
        "images (18).jfif",
        "images (19).jfif",
    ],
    "household_objects": [
        "images (20).jfif",
        "images (21).jfif",
        "images (22).jfif",
        "images (23).jfif",
        "images (24).jfif",
        "images (25).jfif",
        "images (26).jfif",
        "images (27).jfif",
        "images (29).jfif",
    ],
    "food": [
        "images (30).jfif",
        "images (31).jfif",
        "images (32).jfif",
        "images (33).jfif",
        "images (34).jfif",
        "images (35).jfif",
        "images (36).jfif",
        "images (37).jfif",
        "images (38).jfif",
        "images (39).jfif",
    ],
}


def load_image(path: Union[str, Path], size: int = IMG_SIZE) -> np.ndarray:
    """Read image, convert to grayscale, resize to (size, size), return float32 [0, 255]."""
    path_str = str(path)
    try:
        data = np.fromfile(path_str, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except Exception:
        img = cv2.imread(path_str, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(f"Could not load image at '{path_str}'")

    if img.shape[0] != size or img.shape[1] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

    return img.astype(np.float32)


def get_image_category(image_path: Union[str, Path]) -> str:
    """Determine the semantic category of an image from its filename."""
    fname = Path(image_path).name.lower()

    for cat, patterns in CATEGORY_PATTERNS.items():
        for pat in patterns:
            pat_lower = pat.lower()
            if pat_lower.endswith(("-", "_")):
                if fname.startswith(pat_lower):
                    return cat
            else:
                if fname == pat_lower:
                    return cat

    # Default fallback
    return "general"


def get_raw_images(raw_dir: Union[str, Path] = RAW_DIR) -> List[Path]:
    """Retrieve all user-provided raw images from raw_dir, data/images, or data/raw."""
    candidate_dirs = [Path(raw_dir), DATA_DIR / "images", DATA_DIR / "raw"]
    existing_images = []

    for d in candidate_dirs:
        if d.exists():
            files = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS]
            if files:
                existing_images = files
                break

    if not existing_images:
        raise FileNotFoundError(
            f"No raw images found in '{raw_dir}' or '{DATA_DIR / 'images'}'. "
            f"Please ensure images ({', '.join(VALID_IMAGE_EXTENSIONS)}) are placed in the dataset directory."
        )

    return sorted(existing_images)


# Alias for backward compatibility
ensure_sample_data = get_raw_images


def augment_image(img: np.ndarray, kind: str, **kwargs) -> np.ndarray:
    """Apply an optional transformation to an image (utility for stress testing)."""
    h, w = img.shape[:2]
    out = img.copy()

    if kind == "gaussian_noise":
        sigma = kwargs.get("sigma", 20.0)
        rng = kwargs.get("rng", np.random.default_rng())
        noise = rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
        out = np.clip(out + noise, 0.0, 255.0)

    elif kind == "salt_and_pepper":
        amount = kwargs.get("amount", 0.02)
        rng = kwargs.get("rng", np.random.default_rng())
        mask = rng.random(out.shape)
        out[mask < (amount / 2.0)] = 255.0
        out[(mask >= (amount / 2.0)) & (mask < amount)] = 0.0

    elif kind == "gaussian_blur":
        kernel = kwargs.get("kernel", 5)
        if kernel % 2 == 0:
            kernel += 1
        out = cv2.GaussianBlur(out, (kernel, kernel), 0)

    elif kind == "rotate":
        angle = kwargs.get("angle", 10.0)
        center = (w / 2.0, h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        out = cv2.warpAffine(
            out, rot_mat, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101
        )

    elif kind == "brightness_contrast":
        factor = kwargs.get("factor", 1.2)
        shift = kwargs.get("shift", 0.0)
        out = np.clip(out * factor + shift, 0.0, 255.0)

    elif kind == "resize":
        scale = kwargs.get("scale", 0.5)
        low_w = max(4, int(w * scale))
        low_h = max(4, int(h * scale))
        down = cv2.resize(out, (low_w, low_h), interpolation=cv2.INTER_AREA)
        out = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)

    elif kind == "jpeg_compression":
        quality = kwargs.get("quality", 50)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        u8 = np.clip(out, 0, 255).astype(np.uint8)
        success, enc = cv2.imencode(".jpg", u8, encode_param)
        if success:
            out = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32)

    elif kind == "crop":
        crop_ratio = kwargs.get("crop_ratio", 0.92)
        crop_h = int(h * crop_ratio)
        crop_w = int(w * crop_ratio)
        start_y = (h - crop_h) // 2
        start_x = (w - crop_w) // 2
        cropped = out[start_y:start_y + crop_h, start_x:start_x + crop_w]
        out = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    else:
        raise ValueError(f"Unknown augmentation kind: '{kind}'")

    return np.clip(out, 0.0, 255.0).astype(np.float32)


def build_pairs(
    raw_dir: Union[str, Path] = RAW_DIR,
    aug_dir: Union[str, Path] = AUG_DIR,
    pairs_path: Union[str, Path] = PAIRS_PATH,
    seed: int = SEED,
) -> pd.DataFrame:
    """Build pairs of similar (label=1) and dissimilar (label=0) real images.

    Uses exclusively the user's downloaded dataset in data/images:
      - Similar pairs (Label = 1): two different real images from the SAME category.
      - Dissimilar pairs (Label = 0): two real images from DIFFERENT categories.

    Returns:
        pd.DataFrame with columns: img1, img2, label, transform, category1, category2
    """
    raw_dir = Path(raw_dir)
    pairs_path = Path(pairs_path)

    raw_images = get_raw_images(raw_dir=raw_dir)
    py_rng = random.Random(seed)

    # 1. Group images by category
    category_groups: Dict[str, List[Path]] = {}
    for img_p in raw_images:
        cat = get_image_category(img_p)
        category_groups.setdefault(cat, []).append(img_p)

    print("Image count per category:")
    for cat, imgs in category_groups.items():
        print(f"  - {cat:20s}: {len(imgs)} images")

    # 2. Generate Similar Pairs (Label = 1): all unique pairs within each category
    similar_pairs = []
    for cat, imgs in category_groups.items():
        n_cat = len(imgs)
        for i in range(n_cat):
            for j in range(i + 1, n_cat):
                similar_pairs.append({
                    "img1": str(imgs[i].resolve()),
                    "img2": str(imgs[j].resolve()),
                    "label": 1,
                    "transform": f"same_{cat}",
                    "category1": cat,
                    "category2": cat,
                })

    num_similar = len(similar_pairs)

    # 3. Generate Dissimilar Pairs (Label = 0): pairs across different categories
    # Balanced count: exactly equal to num_similar
    all_categories = list(category_groups.keys())
    dissimilar_pairs_set = set()

    attempts = 0
    max_attempts = num_similar * 50
    while len(dissimilar_pairs_set) < num_similar and attempts < max_attempts:
        attempts += 1
        cat1, cat2 = py_rng.sample(all_categories, 2)
        img1 = py_rng.choice(category_groups[cat1])
        img2 = py_rng.choice(category_groups[cat2])

        p1_str = str(img1.resolve())
        p2_str = str(img2.resolve())
        pair_key = tuple(sorted([p1_str, p2_str]))

        if pair_key not in dissimilar_pairs_set:
            dissimilar_pairs_set.add(pair_key)

    dissimilar_pairs = []
    for p1_str, p2_str in dissimilar_pairs_set:
        c1 = get_image_category(p1_str)
        c2 = get_image_category(p2_str)
        dissimilar_pairs.append({
            "img1": p1_str,
            "img2": p2_str,
            "label": 0,
            "transform": f"diff_{c1}_{c2}",
            "category1": c1,
            "category2": c2,
        })

    # Combine and shuffle deterministically
    all_pairs = similar_pairs + dissimilar_pairs
    df_pairs = pd.DataFrame(all_pairs)
    df_pairs = df_pairs.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Save to pairs.csv
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    df_pairs.to_csv(str(pairs_path), index=False)

    print("=" * 60)
    print("DATASET PREPARATION SUMMARY (REAL USER DATASET - NATURAL CATEGORIES)")
    print("=" * 60)
    print(f"Total raw user images:  {len(raw_images)}")
    print(f"Total pairs generated:  {len(df_pairs)}")
    print(f"Similar pairs (1):      {(df_pairs['label'] == 1).sum()}")
    print(f"Dissimilar pairs (0):   {(df_pairs['label'] == 0).sum()}")
    print("\nPair distribution by category (Label = 1):")
    print(df_pairs[df_pairs['label'] == 1]['category1'].value_counts().to_string())
    print(f"\nSaved pairs to: {pairs_path}")
    print("=" * 60)

    return df_pairs


if __name__ == "__main__":
    build_pairs()
