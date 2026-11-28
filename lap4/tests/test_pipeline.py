import os
import sys
import numpy as np
import torch
import cv2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.config import THRESHOLD, IMAGE_SIZE, EMBEDDINGS_PATH
from src.database import FaceDatabase
from src.embedder import FaceEmbedder
from src.detector import FaceDetector

def test_embedder_normalization():
    print("[TEST] Initializing FaceEmbedder...")
    embedder = FaceEmbedder()
    
    # Create standardized dummy face tensor in [-1, 1]
    dummy_faces = torch.clamp(torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE), -1.0, 1.0)
    embeddings = embedder.embed(dummy_faces)
    
    assert embeddings.shape == (2, 512), f"Expected shape (2, 512), got {embeddings.shape}"
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4), f"Embeddings not L2 normalized: {norms}"
    print("[TEST PASS] Embedder produces 512-d L2 normalized vectors.")

def test_matching_with_real_faces():
    print("[TEST] Testing real faces with MTCNN & FaceNet...")
    detector = FaceDetector(keep_all=False)
    embedder = FaceEmbedder()
    
    test_db_path = os.path.join(os.path.dirname(EMBEDDINGS_PATH), "test_embeddings.npz")
    db = FaceDatabase(filepath=test_db_path)
    
    # Path to test portraits generated
    path_a = r"C:\Users\HP\.gemini\antigravity\brain\e4dbb0ac-6a87-4617-9714-adf0bdedd741\person_a_face_1794360924231.jpg"
    path_b = r"C:\Users\HP\.gemini\antigravity\brain\e4dbb0ac-6a87-4617-9714-adf0bdedd741\person_b_face_1794360941641.jpg"
    
    if os.path.exists(path_a) and os.path.exists(path_b):
        img_a = cv2.imread(path_a)
        img_b = cv2.imread(path_b)
        
        rgb_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB)
        rgb_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB)
        
        _, _, face_a = detector.extract_single_face(rgb_a)
        _, _, face_b = detector.extract_single_face(rgb_b)
        
        emb_a = embedder.embed(face_a)[0]
        emb_b = embedder.embed(face_b)[0]
        
        # Register Person A
        db.add_person("Person_A", emb_a)
        
        # Match Person A against DB -> MUST be Matched
        name, sim, matched = db.match(emb_a, threshold=THRESHOLD)
        print(f"[TEST] Matching Person A: Name={name}, Sim={sim:.4f}, Matched={matched}")
        assert matched is True and name == "Person_A", "Person A should be Matched with Person A!"
        assert sim > 0.8, f"Expected similarity > 0.8, got {sim}"
        
        # Match Person B against DB -> MUST be Unknown
        name_b, sim_b, matched_b = db.match(emb_b, threshold=THRESHOLD)
        print(f"[TEST] Matching Person B (Stranger): Name={name_b}, Sim={sim_b:.4f}, Matched={matched_b}")
        assert matched_b is False, f"Person B must NOT match Person A! Sim was {sim_b}"
        assert name_b == "Unknown"
        assert sim_b < 0.4, f"Stranger similarity should be < 0.4, got {sim_b}"
        print(f"[TEST PASS] Stranger successfully rejected as Unknown with low score ({sim_b:.4f})!")
        
        # Clean up test DB
        if os.path.exists(test_db_path):
            os.remove(test_db_path)
    else:
        print("[WARN] Test face images not found on disk, skipping real face test.")

def test_detector_blank():
    print("[TEST] Initializing FaceDetector on blank image...")
    detector = FaceDetector(keep_all=True)
    dummy_img = np.zeros((300, 300, 3), dtype=np.uint8)
    boxes, probs, faces = detector.detect(dummy_img)
    assert boxes is None and faces is None, "Blank image should have no face detections"
    print("[TEST PASS] Detector handles blank frame correctly.")

if __name__ == "__main__":
    test_embedder_normalization()
    test_matching_with_real_faces()
    test_detector_blank()
    print("\nALL PIPELINE TESTS PASSED!")
