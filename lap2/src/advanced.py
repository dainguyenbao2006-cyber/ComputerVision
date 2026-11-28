import numpy as np
import cv2
from .linear_filters import convolve

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
SOBEL_Y = SOBEL_X.T
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
PREWITT_Y = PREWITT_X.T
LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)


def gradient_magnitude(gray, kx, ky):
    """|G| = sqrt(Gx^2 + Gy^2) với kernel (kx, ky)."""
    g = gray.astype(np.float32)
    gx = cv2.filter2D(g, -1, kx)
    gy = cv2.filter2D(g, -1, ky)
    mag = np.sqrt(gx**2 + gy**2)
    return np.clip(mag / mag.max() * 255, 0, 255).astype(np.uint8)


def sobel(gray):
    return gradient_magnitude(gray, SOBEL_X, SOBEL_Y)


def prewitt(gray):
    return gradient_magnitude(gray, PREWITT_X, PREWITT_Y)


def laplacian(gray):
    lap = np.abs(cv2.filter2D(gray.astype(np.float32), -1, LAPLACIAN))
    return np.clip(lap / lap.max() * 255, 0, 255).astype(np.uint8)


def median_filter(img, k=5):
    return cv2.medianBlur(img, k)


def bilateral_filter(img, d=9, sigma_color=75, sigma_space=75):
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def add_salt_pepper(img, amount=0.03, seed=0):
    """Thêm nhiễu muối tiêu để so sánh các filter."""
    rng = np.random.default_rng(seed)
    out = img.copy()
    mask = rng.random(img.shape[:2])
    out[mask < amount / 2] = 0
    out[mask > 1 - amount / 2] = 255
    return out


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)
