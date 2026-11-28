from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "images"
FIG_DIR = ROOT / "outputs" / "figures"


def load_image(name=None):
    """Đọc ảnh BGR từ data/images.
    - name=None: lấy ảnh đầu tiên (jpg/jpeg/png/bmp/webp) trong thư mục.
    - Dùng np.fromfile + imdecode để đọc được cả đường dẫn có dấu tiếng Việt trên Windows.
    - Nếu không đọc được thì báo rõ lý do rồi mới dùng ảnh mẫu.
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    if name:
        path = IMG_DIR / name
    else:
        files = sorted(p for p in IMG_DIR.glob("*") if p.suffix.lower() in exts)
        path = files[0] if files else None

    if path is not None and path.exists():
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            print(f"[load_image] Đã đọc ảnh của bạn: {path}")
            return img
        print(f"[load_image] Tìm thấy {path} nhưng không giải mã được (file hỏng/sai định dạng).")
    else:
        print(f"[load_image] KHÔNG thấy ảnh trong: {IMG_DIR}")
    print("[load_image] -> dùng ảnh mẫu astronaut của skimage.")
    from skimage import data
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def show(images, titles=None, cols=3, figsize=(14, 4), save_as=None):
    """Hiển thị lưới ảnh (tự chuyển BGR -> RGB)."""
    n = len(images)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(figsize[0], figsize[1] * rows))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < n:
            im = images[i]
            if im.ndim == 3:
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            else:
                ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            if titles:
                ax.set_title(titles[i])
    plt.tight_layout()
    if save_as:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / save_as, dpi=150)
    plt.show()


def compare_hist(before, after, title_b="Trước", title_a="Sau"):
    """Ảnh + histogram trước/sau: thấy rõ brightness làm dịch, contrast làm giãn/co phân bố."""
    fig, ax = plt.subplots(2, 2, figsize=(12, 6))
    for col, (im, t) in enumerate([(before, title_b), (after, title_a)]):
        ax[0, col].imshow(im, cmap="gray", vmin=0, vmax=255); ax[0, col].set_title(t); ax[0, col].axis("off")
        ax[1, col].hist(im.ravel(), bins=64, range=(0, 255), color="steelblue")
        ax[1, col].set_xlim(0, 255); ax[1, col].set_title(f"Histogram (mean = {im.mean():.0f})")
    plt.tight_layout(); plt.show()


def diff_map(before, after, title="Khác biệt |before - after|"):
    """Bản đồ khác biệt: chỗ nào trên ảnh bị filter thay đổi (màu sáng = thay đổi nhiều)."""
    d = cv2.absdiff(before, after)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].imshow(before, cmap="gray", vmin=0, vmax=255); ax[0].set_title("Trước")
    ax[1].imshow(after, cmap="gray", vmin=0, vmax=255);  ax[1].set_title("Sau")
    im = ax[2].imshow(d, cmap="hot"); ax[2].set_title(title); plt.colorbar(im, ax=ax[2], fraction=0.046)
    for a in ax: a.axis("off")
    plt.tight_layout(); plt.show()


def zoom_and_profile(images, titles, y=None, box=(100, 100, 40)):
    """Phóng to một vùng tới mức thấy từng pixel + vẽ giá trị pixel dọc một dòng ngang."""
    x0, y0, s = box
    y = y if y is not None else images[0].shape[0] // 2
    fig, ax = plt.subplots(2, len(images), figsize=(4 * len(images), 7))
    for i, (im, t) in enumerate(zip(images, titles)):
        ax[0, i].imshow(im[y0:y0+s, x0:x0+s], cmap="gray", interpolation="nearest", vmin=0, vmax=255)
        ax[0, i].set_title(t); ax[0, i].axis("off")
        ax[1, i].plot(im[y, :], lw=1); ax[1, i].set_ylim(0, 255)
        ax[1, i].set_title(f"Giá trị pixel dọc dòng y={y}")
    plt.tight_layout(); plt.show()


def show_kernel(kernel, title="Kernel"):
    """Vẽ kernel dạng heatmap kèm giá trị: đỏ = dương, xanh = âm."""
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    m = max(np.abs(kernel).max(), 1e-9)
    ax.imshow(kernel, cmap="coolwarm", vmin=-m, vmax=m)
    for (i, j), v in np.ndenumerate(kernel):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10)
    ax.set_title(title); ax.axis("off"); plt.show()


def explain_pixel(gray, kernel, r=120, c=120):
    """In vùng lân cận của 1 pixel, kernel và kết quả tích chập tại pixel đó."""
    k = kernel.shape[0] // 2
    patch = gray[r-k:r+k+1, c-k:c+k+1].astype(np.float32)
    print(f"Vùng lân cận (patch) quanh pixel ({r},{c}):\n", patch.astype(int))
    print("Kernel:\n", np.round(kernel, 2))
    print("Kết quả = sum(patch * kernel) =", round(float((patch * kernel).sum()), 2))


def canny_steps(gray, sigma=1.4, low=30, high=80):
    """Canny từng bước: Gaussian -> gradient -> hướng -> NMS -> double threshold -> hysteresis."""
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy); mag = mag / max(mag.max(), 1e-9) * 255
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180

    # Non-maximum suppression: giữ pixel nếu >= 2 láng giềng theo hướng gradient
    H, W = mag.shape
    q = np.round(ang / 45).astype(int) % 4
    offs = {0: ((0, 1), (0, -1)), 1: ((1, 1), (-1, -1)), 2: ((1, 0), (-1, 0)), 3: ((1, -1), (-1, 1))}
    pad = np.pad(mag, 1)
    nms = np.zeros_like(mag)
    for k, ((r1, c1), (r2, c2)) in offs.items():
        n1 = pad[1+r1:1+r1+H, 1+c1:1+c1+W]; n2 = pad[1+r2:1+r2+H, 1+c2:1+c2+W]
        m = (q == k) & (mag >= n1) & (mag >= n2)
        nms[m] = mag[m]

    # Double threshold + hysteresis (giữ weak nếu cùng thành phần liên thông với strong)
    strong = nms >= high
    weak = (nms >= low) & ~strong
    n, lab = cv2.connectedComponents((strong | weak).astype(np.uint8), connectivity=8)
    keep = np.unique(lab[strong]); final = np.isin(lab, keep[keep > 0])

    thr_vis = np.zeros((H, W, 3), np.uint8)
    thr_vis[weak] = (255, 80, 80); thr_vis[strong] = (255, 255, 255)   # trắng = strong, đỏ = weak

    steps = [(blur, "1. Gaussian blur"), (mag, "2. Gradient magnitude"),
             (ang, "3. Hướng gradient (độ)"), (nms, "4. Non-maximum suppression"),
             (thr_vis, "5. Double threshold (trắng=strong, đỏ=weak)"), (final, "6. Hysteresis → kết quả")]
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    for a, (im, t) in zip(ax.ravel(), steps):
        a.imshow(im, cmap="hsv" if "Hướng" in t else "gray"); a.set_title(t); a.axis("off")
    plt.tight_layout(); plt.show()