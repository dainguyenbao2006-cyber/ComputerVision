import argparse
import sys
import os
import time
import cv2
import numpy as np

# Add project root to sys.path so src imports work smoothly
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.config import CAMERA_INDEX, THRESHOLD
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
    parser = argparse.ArgumentParser(description="Real-time Face Recognition with FaceNet and MTCNN.")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX, help="Webcam index (default: 0).")
    parser.add_argument("--threshold", type=float, default=THRESHOLD, help="Cosine similarity threshold (default: 0.7).")
    parser.add_argument("--frame-skip", type=int, default=1, help="Process every Nth frame to boost FPS on CPU (default: 1).")
    args = parser.parse_args()

    print("[INFO] Loading FaceNet embedder & MTCNN detector...")
    detector = FaceDetector(keep_all=True)
    embedder = FaceEmbedder()
    db = FaceDatabase()

    registered_names = db.get_registered_names()
    print(f"[INFO] Registered individuals in database: {registered_names if registered_names else 'None (Run register.py first)'}")
    print(f"[INFO] Threshold: {args.threshold} (> {args.threshold} -> Matched, <= {args.threshold} -> Unknown)")

    print(f"[INFO] Opening webcam (index {args.camera})...")
    cap = open_camera(args.camera)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open webcam at index {args.camera}. Check TROUBLESHOOTING.md.")
        sys.exit(1)

    window_name = "Real-time Face Recognition (FaceNet + MTCNN)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    prev_time = time.time()
    fps = 0.0
    frame_count = 0

    # Cache last detected results for frame-skipping
    last_detections = []

    print("\n[INFO] Starting recognition loop. Press 'q' to exit.\n")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[ERROR] Failed to read frame from camera.")
            break

        # Flip horizontally for natural mirror feel
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        frame_count += 1

        # Calculate FPS
        current_time = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(1e-5, current_time - prev_time))
        prev_time = current_time

        if frame_count % args.frame_skip == 0:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Detect faces
            boxes, probs, faces = detector.detect(rgb_frame)

            last_detections = []
            if boxes is not None and faces is not None:
                # Extract 512-d embeddings for all detected faces
                embeddings = embedder.embed(faces)

                for box, prob, emb in zip(boxes, probs, embeddings):
                    name, sim, is_matched = db.match(emb, threshold=args.threshold)
                    last_detections.append({
                        "box": [int(v) for v in box],
                        "name": name,
                        "similarity": sim,
                        "matched": is_matched,
                        "prob": float(prob)
                    })

        # Draw detections
        for det in last_detections:
            x1, y1, x2, y2 = det["box"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            is_matched = det["matched"]
            sim = det["similarity"]
            name = det["name"]

            # Visual styling: Green for Matched, Red for Unknown
            if is_matched:
                color = (0, 255, 0)      # Green
                label = f"Matched: {name} ({sim:.2f})"
            else:
                color = (0, 0, 255)      # Red
                label = f"Unknown ({sim:.2f})"

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label banner
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), color, -1)
            cv2.putText(
                frame,
                label,
                (x1 + 5, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        # Draw HUD info (FPS, threshold, database count)
        hud_text = f"FPS: {fps:.1f} | Threshold: {args.threshold} | Registered: {len(registered_names)} | Exit: 'q'"
        cv2.putText(frame, hud_text, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        if not registered_names:
            cv2.putText(
                frame,
                "Warning: Database is empty. Run register.py first!",
                (15, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 140, 255),
                2
            )

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Recognition stopped.")


if __name__ == "__main__":
    main()
