import numpy as np
import torch
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1
from src.config import DEVICE


class FaceEmbedder:
    """
    FaceNet embedder using InceptionResnetV1 pretrained on VGGFace2.
    Extracts 512-dimensional L2-normalized feature embeddings.
    """

    def __init__(self, device: str = DEVICE):
        """
        Initialize FaceNet model.
        
        Args:
            device: 'cuda:0' or 'cpu'.
        """
        self.device = device
        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

    def embed(self, face_tensors: torch.Tensor) -> np.ndarray:
        """
        Extract 512-d L2-normalized embeddings for input face tensors.
        
        Args:
            face_tensors: torch.Tensor of shape (N, 3, 160, 160).
            
        Returns:
            np.ndarray of shape (N, 512), with L2 norm equal to 1.
        """
        if face_tensors is None or len(face_tensors) == 0:
            return np.empty((0, 512), dtype=np.float32)

        face_tensors = face_tensors.to(self.device)
        # Ensure input values are in [-1, 1]. If raw [0, 255] tensor is passed, standardize it.
        if face_tensors.max() > 2.0:
            face_tensors = (face_tensors - 127.5) / 128.0

        with torch.no_grad():
            embeddings = self.model(face_tensors)
            # L2-normalize embeddings so that cosine similarity equals dot product
            embeddings = F.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().numpy()
