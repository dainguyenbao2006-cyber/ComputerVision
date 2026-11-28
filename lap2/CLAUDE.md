# CLAUDE.md — Bài thực hành chương 2: Xử lý ảnh

## Mục tiêu dự án
Hoàn thành bài thực hành chương 2 (Image Processing) và trình bày cuối cùng bằng **một file notebook duy nhất**
(`notebooks/final_presentation.ipynb`) để **vấn đáp**. Notebook phải chạy được từ đầu đến cuối (Restart & Run All) không lỗi.

## Người dùng
- Sinh viên ngành Khoa học dữ liệu & AI, học bằng tiếng Việt, **giữ thuật ngữ chuyên ngành tiếng Anh**
  (kernel, threshold, gradient, non-maximum suppression, hysteresis...).
- Môi trường: Windows, VS Code, Jupyter Notebook; dùng Google Colab nếu cần.

## Phạm vi bài làm
### I. Point operations (src/point_operations.py)
1. Brightness: cộng/trừ hằng số (clip 0–255)
2. Contrast: nhân hằng số
3. Negative (image negative): 255 - pixel
4. Thresholding: ảnh nhị phân (global threshold, có thể thêm Otsu để so sánh)

### II. Linear filtering (src/linear_filters.py)
1. Mean filter  2. Gaussian filter  3. Sharpening (kernel làm sắc nét, unsharp masking)

### III. Advanced (src/advanced.py)
1. Edge detection: Sobel, Prewitt  2. Custom kernels  3. So sánh các loại filter trên cùng một ảnh
4. Non-linear filters: median, bilateral

### Phần 2 — Canny Edge Detector (src/canny_experiments.py)
- Lý thuyết: 4 bước (Gaussian smoothing → gradient → non-maximum suppression → double threshold + hysteresis);
  so sánh với Sobel, Laplacian; vai trò sigma, low/high threshold; ưu/nhược điểm; ứng dụng.
- Thực hành: `cv2.Canny` và `skimage.feature.canny`; thay đổi sigma/low/high và quan sát;
  áp dụng cho ảnh nhiễu nhiều / tương phản thấp / nhiều chi tiết; kết hợp segmentation / shape recognition.
- Câu hỏi mở rộng: đánh giá chất lượng cạnh, cải thiện Canny, Canny cho ảnh màu, Canny cho video.

## Cấu trúc thư mục
```
lap2/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── data/images/                  # ảnh đầu vào (đặt ít nhất 3 ảnh: bình thường, nhiễu, nhiều chi tiết)
├── src/                          # code tái sử dụng, notebook import từ đây
│   ├── point_operations.py
│   ├── linear_filters.py
│   ├── advanced.py
│   ├── canny_experiments.py
│   └── utils.py                  # load ảnh, hiển thị lưới ảnh
├── notebooks/
│   └── final_presentation.ipynb  # BẢN TRÌNH BÀY CUỐI — dùng để vấn đáp
└── outputs/figures/              # hình xuất ra để dán vào báo cáo
```

## Quy ước code
- Python 3.10+, thư viện: numpy, opencv-python, scikit-image, matplotlib.
- Hàm nhận/trả `np.ndarray` uint8; luôn `np.clip(..., 0, 255).astype(np.uint8)` sau khi cộng/nhân.
- OpenCV đọc ảnh theo BGR → chuyển sang RGB khi hiển thị bằng matplotlib.
- Đường dẫn dùng `pathlib.Path` (tương thích Windows). Không hardcode đường dẫn tuyệt đối.
- Mỗi hàm có docstring ngắn tiếng Việt, nêu công thức.
- Ưu tiên tự cài đặt bằng NumPy trước, rồi đối chiếu với hàm OpenCV để chứng minh hiểu bản chất.

## Quy ước notebook trình bày (final_presentation.ipynb)
- Mỗi mục: **Markdown giải thích (lý thuyết + công thức) → code → hình kết quả → nhận xét 2–3 dòng**.
- Hình ảnh: before/after cạnh nhau, có title, tắt axis.
- Cuối mỗi phần có ô "Câu hỏi vấn đáp thường gặp" kèm đáp án ngắn.
- Cuối notebook có "Kết luận" và "Hạn chế / hướng cải thiện".
- Không để output lỗi; không dùng đường dẫn máy cá nhân.

## Khi hỗ trợ người dùng
- Trả lời bằng tiếng Việt, giữ thuật ngữ tiếng Anh.
- Giải thích *vì sao* (để người dùng trả lời được vấn đáp), không chỉ đưa code.
- Khi sửa code, chỉ thay phần cần thiết, giữ nguyên cấu trúc thư mục.
