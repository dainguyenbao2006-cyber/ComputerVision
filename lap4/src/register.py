import argparse
import sys
import os
import cv2
import numpy as np

# Add project root to sys.path so src imports work smoothly
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.config import CAMERA_INDEX, NUM_SAMPLES
from src.database import FaceDatabase
from src.detector import FaceDetector
from src.embedder import FaceEmbedder


def open_camera(camera_index: int):
    """
    Open camera using DirectShow backend on Windows, falling back to default backend.
    """
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[WARN] Failed to open camera with DirectShow, trying default backend...")
        cap = cv2.VideoCapture(camera_index)
    return cap


def main():
    parser = argparse.ArgumentParser(description="Register face embeddings from webcam.")
    parser.add_argument("--name", type=str, required=True, help="Name of the person to register.")
    parser.add_argument("--num-samples", type=int, default=NUM_SAMPLES, help="Number of face samples to capture (default: 5).")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX, help="Webcam index (default: 0).")
    parser.add_argument("--clear", action="store_true", help="Clear all existing entries in database before registering.")
    args = parser.parse_args()

    name = args.name.strip()
    if not name:
        print("[ERROR] Name cannot be empty.")
        sys.exit(1)

    print(f"[INFO] Initializing Face Detector (MTCNN) and FaceNet embedder...")
    detector = FaceDetector(keep_all=False)
    embedder = FaceEmbedder()
    db = FaceDatabase()
    if args.clear:
        db.clear()

    print(f"[INFO] Opening webcam (index {args.camera})...")
    cap = open_camera(args.camera)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open webcam at index {args.camera}. Check TROUBLESHOOTING.md.")
        sys.exit(1)

    captured_embeddings = []
    window_name = f"Face Registration - {name}"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    print(f"\n==========================================")
    print(f" ĐĂNG KÝ KHUÔN MẶT CHO: {name}")
    print(f" Cần thu thập: {args.num_samples} mẫu")
    print(f" - Nhấn [SPACE] để chụp mẫu khi khuôn mặt nằm trong khung")
    print(f" - Nhấn [q] để huỷ và thoát")
    print(f"==========================================\n")

    while len(captured_embeddings) < args.num_samples:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[ERROR] Failed to grab frame from camera.")
            break

        # Flip horizontally for natural mirror feel
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Convert BGR to RGB for MTCNN & FaceNet
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect face
        box, prob, face_tensor = detector.extract_single_face(rgb_frame)

        display_frame = frame.copy()

        if box is not None:
            x1, y1, x2, y2 = [int(v) for v in box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            # Draw green bounding box for valid detected face
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                display_frame,
                f"Conf: {prob:.2f}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )
        else:
            # Guide message when no face detected
            cv2.putText(
                display_frame,
                "No face detected! Look at camera.",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        # Overlay instructions and progress
        info_text = f"Samples: {len(captured_embeddings)} / {args.num_samples}  |  Press [SPACE] to capture, [q] to quit"
        cv2.putText(
            display_frame,
            info_text,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        cv2.imshow(window_name, display_frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("[INFO] Registration cancelled by user.")
            break
        elif key == 32:  # SPACE key
            if face_tensor is not None:
                # Extract 512-d embedding
                emb = embedder.embed(face_tensor)
                captured_embeddings.append(emb[0])
                print(f"[INFO] Captured sample {len(captured_embeddings)}/{args.num_samples}")

                # Visual flash feedback
                cv2.rectangle(display_frame, (0, 0), (w, h), (255, 255, 255), 10)
                cv2.imshow(window_name, display_frame)
                cv2.waitKey(100)
            else:
                print("[WARN] No clear face detected to capture. Please adjust position.")

    cap.release()
    cv2.destroyAllWindows()

    if len(captured_embeddings) == args.num_samples:
        embeddings_array = np.array(captured_embeddings)
        db.add_person(name, embeddings_array)
        print(f"\n[SUCCESS] Successfully registered '{name}' with {args.num_samples} samples!")
        print(f"[INFO] Database saved at: {db.filepath}")
    else:
        print(f"\n[INFO] Registration incomplete ({len(captured_embeddings)}/{args.num_samples} captured). Not saved.")


if __name__ == "__main__":
    main()
