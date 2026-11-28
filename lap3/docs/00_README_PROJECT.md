# 00_README_PROJECT: Tổng Quan Dự Án So Sánh Sự Tương Đồng Của Hình Ảnh Bằng Wavelet

Tài liệu ngữ cảnh chính (Main Context) quy định kiến trúc tổng thể, luồng xử lý và tiêu chuẩn kỹ thuật cho toàn bộ dự án.

---

## 1. Purpose (Mục tiêu)
- Ứng dụng biến đổi Wavelet rời rạc 2 chiều (2D Discrete Wavelet Transform - 2D DWT) để phân rã hình ảnh thành các miền tần số khác nhau và trích xuất đặc trưng cấu trúc ảnh.
- Thiết kế và đánh giá hàm băm tri giác **Wavelet Hashing (Perceptual Hashing)** để xác định độ tương đồng giữa các ảnh, phân loại ảnh tương tự và ảnh khác biệt.
- Phân loại 51 ảnh thực tế thành 5 nhóm chủ đề tự nhiên (`landscape`, `sports_balls`, `animals`, `food`, `household_objects`) và đánh giá độ tương đồng giữa các ảnh trong cùng nhóm ($Label=1$) và giữa các nhóm khác nhau ($Label=0$), hoàn toàn không dùng ảnh biến đổi nhân tạo để tạo nhãn dữ liệu đánh giá.
- Xây dựng quy trình đánh giá chuẩn mực qua khoảng cách Hamming, quét ngưỡng phân loại tối ưu theo Youden's $J$, vẽ đường cong ROC và tính diện tích dưới đường cong (AUC).
- Mở rộng khảo sát benchmark đa cấu hình (wavelet families, quantization methods) so với các baseline thư viện và triển khai ứng dụng tìm kiếm ảnh Top-K (Image Search Engine).

---

## 2. Input (Đầu vào)
- **Dữ liệu hình ảnh đầu vào:**
  - Tập ảnh gốc thực tế đặt trong thư mục `data/images/` hoặc `data/raw/` (hỗ trợ các định dạng ảnh phổ biến: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.jfif`).
- **Siêu tham số cấu hình toàn cục (`src/config.py`):**
  - Kích thước ảnh chuẩn hóa: `IMG_SIZE = 256`.
  - Họ Wavelet mặc định: `WAVELET = "haar"` (hỗ trợ `"db2"`, `"db4"`, `"sym4"`, `"bior1.3"`).
  - Độ sâu phân rã: `LEVEL = 5` ($256 / 2^5 = 8$).
  - Kích thước mã băm: `HASH_SIDE = 8` ($8\times 8 = 64$ bits).
  - Hạt giống ngẫu nhiên: `SEED = 42` (đảm bảo tính tái lập).
- **Thư viện phụ thuộc (`requirements.txt`):**
  - `numpy`, `opencv-python`, `pillow`, `PyWavelets`, `scikit-learn`, `matplotlib`, `pandas`, `tqdm`, `streamlit`, `imagehash`.

---

## 3. Output (Đầu ra)
- **Mã nguồn module hóa hoàn chỉnh trong thư mục `src/`:**
  - `config.py`: Quản lý tập trung mọi tham số và đường dẫn, tránh hard-code.
  - `dataset.py`: Tiền xử lý, augmentations, tạo tập cặp ảnh cân bằng (`data/pairs.csv`).
  - `wavelet_features.py`: Phân rã 2D DWT đa mức, trích xuất hệ số xấp xỉ $cA$ (LL) và chi tiết.
  - `hashing.py`: Lượng tử hóa hệ số, sinh mã băm 64-bit/256-bit và bộ codec chuyển đổi Hexadecimal.
  - `compare.py`: Tính khoảng cách Hamming, xuất bảng `results/pairs_with_distance.csv` và biểu đồ phân phối khoảng cách.
  - `evaluate.py`: Quét ngưỡng Youden, xuất `results/metrics.csv`, vẽ ROC/AUC và ma trận nhầm lẫn.
  - `benchmark.py`: Khảo sát 15 cấu hình và baseline, xuất `results/benchmark.csv` và biểu đồ `benchmark_multi_roc.png`.
  - `search_app.py`: Lập chỉ mục `results/index.npz` và giao diện Web App tìm kiếm ảnh tương tác Streamlit.
- **Báo cáo tổng hợp:**
  - Notebook `notebooks/main.ipynb` thực thi end-to-end có sẵn đồ thị và giải thích lý thuyết.
  - Tài liệu tổng quan `README.md` tại thư mục gốc.

---

## 4. Success Valuable (Tiêu chí thành công & Giá trị đạt được)
- **Kiến trúc phần mềm chuẩn mực:** Toàn bộ mã nguồn viết bằng Python 3.10+, có type hints, docstring ngắn gọn, tham số tập trung trong `config.py`.
- **Độ chính xác phân loại và phân tách thực tế:**
  - Độ đặc hiệu Specificity đạt **`94.94%`** và Precision đạt **`75.00%`** tại ngưỡng tối ưu Youden $T^* = 20.0$ bits.
  - Diện tích dưới đường cong ROC AUC đạt **`0.5632`** (vượt trội hơn toàn bộ các baseline `wHash`, `aHash`, `dHash`, `pHash`).
- **Hiệu năng và tốc độ vượt bậc:**
  - Tốc độ trích xuất và băm cực nhanh ($\approx 13 - 17$ ms/ảnh), nhanh hơn gấp **$2.3 - 2.4$ lần** so với baseline `wHash` và `pHash` ($38.6 - 39.1$ ms/ảnh).
- **Khả năng ứng dụng thực tế:** Hệ thống tìm kiếm ảnh vector hóa truy xuất đúng các ảnh cùng nhóm chủ đề trong Top-K ngay lập tức.

---

## 5. How To Do (Hướng dẫn thực hiện)

### Sơ đồ Pipeline tổng thể:
```
Ảnh đầu vào
    │
    ├──► (1) Chuẩn bị dữ liệu (01_DATA_PREPARATION.md) ──► data/pairs.csv
    │
    ├──► (2) Trích xuất đặc trưng Wavelet (02_WAVELET_FEATURE_EXTRACTION.md) ──► cA (LL)
    │
    ├──► (3) Tạo mã băm nhị phân (03_HASH_GENERATION.md) ──► 64-bit Hash / Hex Code
    │
    ├──► (4) So sánh khoảng cách Hamming (04_HASH_COMPARISON.md) ──► Histogram & Stats
    │
    ├──► (5) Đánh giá hiệu năng phân loại (05_EVALUATION.md) ──► ROC Curve, AUC, Metrics
    │
    └──► (6) Nâng cao (06_ADVANCED.md) ──► Benchmark đối chiếu & Streamlit Search App
```

### Cấu trúc thư mục dự án:
```
lap3/
├── data/
│   ├── images/              # Ảnh gốc do người dùng cung cấp
│   ├── raw/                 # Đồng bộ với data/images
│   ├── augmented/           # Ảnh biến đổi sinh tự động
│   └── pairs.csv            # Bảng các cặp ảnh và nhãn (1: tương tự, 0: khác)
├── docs/                    # Tài liệu đặc tả từng bước (00 đến 07)
├── notebooks/
│   └── main.ipynb           # Báo cáo Jupyter Notebook tổng hợp
├── results/                 # Toàn bộ biểu đồ và kết quả thực nghiệm
├── src/                     # Toàn bộ mã nguồn của dự án
├── requirements.txt         # Danh sách thư viện phụ thuộc
└── README.md                # Báo cáo tổng kết dự án
```

### Thứ tự thực hiện tuần tự:
1. `01_DATA_PREPARATION.md`: Chuẩn bị ảnh và sinh cặp tương tự / không tương tự.
2. `02_WAVELET_FEATURE_EXTRACTION.md`: Phân rã 2D DWT, khảo sát hệ số $cA$.
3. `03_HASH_GENERATION.md`: Thiết kế thuật toán lượng tử hóa tạo mã băm.
4. `04_HASH_COMPARISON.md`: Tính khoảng cách Hamming, phân tích phân phối khoảng cách.
5. `05_EVALUATION.md`: Đánh giá các chỉ số Accuracy, Recall, Specificity, ROC, AUC.
6. `06_ADVANCED.md`: Chạy grid benchmark và phát triển ứng dụng tìm kiếm ảnh Streamlit.
7. `07_NOTEBOOK_REPORT.md`: Tích hợp và hoàn thiện báo cáo trong `notebooks/main.ipynb`.
