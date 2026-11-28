import os
import torch

# Path configurations
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
EMBEDDINGS_PATH = os.path.join(DATA_DIR, "embeddings.npz")

# Face recognition settings
THRESHOLD = 0.7            # Cosine similarity threshold (> 0.7 is Matched, <= 0.7 is Unknown)
IMAGE_SIZE = 160           # Input image size for FaceNet (160x160)
MARGIN = 20                # Margin around face crop in MTCNN
NUM_SAMPLES = 5            # Default number of samples during registration
MIN_FACE_SIZE = 40         # Minimum face size for MTCNN detection

# Camera settings
CAMERA_INDEX = 0

# Hardware device
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
