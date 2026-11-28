"""Configuration parameters for Wavelet Image Similarity project.

All hyperparameters and paths are centralized here to avoid hardcoding.
"""

import os
import tempfile
from pathlib import Path

# Redirect matplotlib config directory to avoid permission warning
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cv"))

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Prefer data/images if it exists, otherwise data/raw
if (DATA_DIR / "images").exists() and any((DATA_DIR / "images").iterdir()):
    RAW_DIR = DATA_DIR / "images"
else:
    RAW_DIR = DATA_DIR / "raw"

AUG_DIR = DATA_DIR / "augmented"
PAIRS_PATH = DATA_DIR / "pairs.csv"
RESULTS_DIR = BASE_DIR / "results"
INDEX_PATH = RESULTS_DIR / "index.npz"

# Image settings
IMG_SIZE: int = 256

# Wavelet decomposition settings
WAVELET: str = "haar"  # Candidates: "haar", "db2", "db4", "sym4", "bior1.3"
LEVEL: int = 5         # 256 / 2^5 = 8 -> cA dimension is 8x8
MODE: str = "symmetric"

# Hashing settings
HASH_SIDE: int = 8     # 8x8 = 64-bit hash
DEFAULT_METHOD: str = "median"  # "median", "mean", "multiband", "sign"
REMOVE_DC: bool = True

# Reproducibility
SEED: int = 42

# Ensure essential output directories exist
RAW_DIR.mkdir(parents=True, exist_ok=True)
AUG_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
