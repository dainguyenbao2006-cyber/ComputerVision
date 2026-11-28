import numpy as np
import cv2


def convolve(gray, kernel):
    """Tự cài đặt tích chập 2D (zero padding) để giải thích bản chất kernel."""
    k = np.flipud(np.fliplr(kernel)).astype(np.float32)
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(gray.astype(np.float32), ((ph, ph), (pw, pw)), mode="constant")
    out = np.zeros(gray.shape, dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            out += k[i, j] * padded[i:i + gray.shape[0], j:j + gray.shape[1]]
    return np.clip(out, 0, 255).astype(np.uint8)


def mean_kernel(size=5):
    return np.ones((size, size), np.float32) / (size * size)


def gaussian_kernel(size=5, sigma=1.0):
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return (k / k.sum()).astype(np.float32)


SHARPEN_KERNEL = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)


def unsharp_mask(img, sigma=2.0, amount=1.5):
    """sharp = img + amount * (img - blur)."""
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)
