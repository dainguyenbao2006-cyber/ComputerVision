import numpy as np
import cv2
from skimage.feature import canny as sk_canny


def canny_cv2(gray, low=100, high=200, sigma=None):
    """cv2.Canny; nếu truyền sigma thì làm mờ Gaussian trước."""
    if sigma:
        gray = cv2.GaussianBlur(gray, (0, 0), sigma)
    return cv2.Canny(gray, low, high)


def canny_skimage(gray, sigma=1.0, low=None, high=None):
    """skimage.feature.canny (ngưỡng low/high theo thang 0-255 của ảnh uint8)."""
    return (sk_canny(gray, sigma=sigma, low_threshold=low, high_threshold=high) * 255).astype(np.uint8)


def auto_canny(gray, sigma=0.33):
    """Chọn ngưỡng tự động theo median của ảnh."""
    v = np.median(gray)
    return cv2.Canny(gray, int(max(0, (1 - sigma) * v)), int(min(255, (1 + sigma) * v)))


def canny_color(img_bgr, low=100, high=200):
    """Canny cho ảnh màu: chạy từng kênh rồi gộp (OR)."""
    edges = [cv2.Canny(img_bgr[:, :, c], low, high) for c in range(3)]
    return np.maximum.reduce(edges)


def edge_density(edges):
    """Tỉ lệ pixel cạnh — chỉ số đơn giản để so sánh các tham số."""
    return float((edges > 0).mean())


def canny_video(path, out_path="outputs/canny_video.mp4", low=100, high=200):
    """Áp dụng Canny cho từng frame của video."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h), False)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 1.4)
        writer.write(cv2.Canny(g, low, high))
    cap.release()
    writer.release()
