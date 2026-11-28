import numpy as np


def adjust_brightness(img, beta):
    """g(x,y) = f(x,y) + beta, clip về [0,255]."""
    return np.clip(img.astype(np.int16) + beta, 0, 255).astype(np.uint8)


def adjust_contrast(img, alpha):
    """g(x,y) = alpha * f(x,y). alpha>1 tăng, 0<alpha<1 giảm tương phản."""
    return np.clip(img.astype(np.float32) * alpha, 0, 255).astype(np.uint8)


def negative(img):
    """g(x,y) = 255 - f(x,y)."""
    return (255 - img).astype(np.uint8)


def threshold(gray, t=127):
    """Ảnh nhị phân: 255 nếu f > t, ngược lại 0."""
    return np.where(gray > t, 255, 0).astype(np.uint8)
