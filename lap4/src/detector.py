import numpy as np
import torch
from PIL import Image
from facenet_pytorch import MTCNN, extract_face, fixed_image_standardization
from src.config import DEVICE, IMAGE_SIZE, MARGIN, MIN_FACE_SIZE


class FaceDetector:
    """
    MTCNN face detector wrapper for detecting and cropping faces from images/video frames.
    """

    def __init__(self, keep_all: bool = True, device: str = DEVICE):
        """
        Initialize MTCNN model.
        
        Args:
            keep_all: Whether to detect all faces in a frame or only the single most confident face.
            device: 'cuda:0' or 'cpu'.
        """
        self.device = device
        self.keep_all = keep_all
        self.mtcnn = MTCNN(
            image_size=IMAGE_SIZE,
            margin=MARGIN,
            min_face_size=MIN_FACE_SIZE,
            keep_all=keep_all,
            post_process=True,  # Normalizes face tensors to [-1, 1] for FaceNet
            device=self.device
        )

    def detect(self, frame_rgb: np.ndarray):
        """
        Detect faces in an RGB frame.
        
        Args:
            frame_rgb: RGB image numpy array (H, W, 3).
            
        Returns:
            boxes: np.ndarray of shape (N, 4) with [x1, y1, x2, y2] coordinates, or None.
            probs: np.ndarray of shape (N,) with detection confidence probabilities, or None.
            faces: torch.Tensor of shape (N, 3, 160, 160) ready for FaceNet, or None.
        """
        if frame_rgb is None:
            return None, None, None

        # Convert numpy array to PIL Image as expected by MTCNN
        pil_img = Image.fromarray(frame_rgb)

        # Detect bounding boxes and probabilities
        boxes, probs = self.mtcnn.detect(pil_img)

        if boxes is None or len(boxes) == 0:
            return None, None, None

        # Extract normalized face crops
        face_tensors = []
        valid_boxes = []
        valid_probs = []

        for box, prob in zip(boxes, probs):
            if prob is None or prob < 0.6:
                continue
            
            try:
                face = extract_face(pil_img, box, image_size=IMAGE_SIZE, margin=MARGIN)
                if face is not None:
                    face = fixed_image_standardization(face)
                    face_tensors.append(face)
                    valid_boxes.append(box)
                    valid_probs.append(prob)
            except Exception:
                continue

        if not face_tensors:
            return None, None, None

        # Stack into a batch tensor: (N, 3, 160, 160)
        faces_batch = torch.stack(face_tensors).to(self.device)
        return np.array(valid_boxes), np.array(valid_probs), faces_batch

    def extract_single_face(self, frame_rgb: np.ndarray):
        """
        Detect and extract the single most prominent face (for registration).
        
        Args:
            frame_rgb: RGB image numpy array.
            
        Returns:
            box: Single bounding box [x1, y1, x2, y2] or None.
            prob: Probability float or None.
            face_tensor: torch.Tensor of shape (1, 3, 160, 160) or None.
        """
        boxes, probs, faces = self.detect(frame_rgb)
        if faces is None or len(faces) == 0:
            return None, None, None

        # Choose the face with the highest probability
        best_idx = int(np.argmax(probs))
        return boxes[best_idx], probs[best_idx], faces[best_idx:best_idx + 1]
