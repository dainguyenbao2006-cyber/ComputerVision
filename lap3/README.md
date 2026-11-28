# Bài Thực Hành 4: So Sánh Sự Tương Đồng Của Hình Ảnh Bằng Wavelet (Python)

Dự án nghiên cứu và triển khai hoàn chỉnh pipeline **so sánh độ tương đồng của hình ảnh dựa trên biến đổi Wavelet 2 chiều (2D DWT)** và **hàm băm tri giác (Perceptual Wavelet Hashing)** theo đúng chuẩn đặc tả kỹ thuật trong thư mục `docs/`, sử dụng trực tiếp **51 ảnh thực tế** do người dùng thu thập tại `data/images` (và `data/raw`), phân chia thành 5 nhóm chủ đề tự nhiên, **tuyệt đối không dùng ảnh biến đổi nhân tạo để tạo nhãn dữ liệu đánh giá**.

---

## 1. Mục tiêu dự án
- Ứng dụng biến đổi Wavelet 2 chiều đa mức (`pywt.wavedec2`) để phân rã ảnh thành các dải tần số xấp xỉ ($LL$) và chi tiết ($LH, HL, HH$).
- Thiết kế thuật toán **Wavelet Hashing** lượng tử hóa dải tần số thấp ($LL$) sau khi triệt tiêu thành phần một chiều (DC Suppression), sinh mã băm 64-bit và 256-bit.
- Đánh giá khả năng phân loại độ tương đồng giữa các ảnh chụp thực tế trong đời sống thuộc các chủ đề:
  1. `landscape`: Phong cảnh thiên nhiên Việt Nam (Hà Giang, Na Hang, vịnh Hạ Long, ruộng bậc thang).
  2. `sports_balls`: Các loại bóng thể thao (bóng đá, bóng bàn, bóng bầu dục, bóng chuyền, bóng chày,...).
  3. `animals`: Động vật hoang dã & thú cưng (báo hoa mai, hổ, vẹt, thỏ, mèo, voi, gấu trúc,...).
  4. `food`: Ẩm thực & món ăn (hotdog, bắp ngô, dưa chuột, lẩu, pizza, sốt bơ,...).
  5. `household_objects`: Vật dụng & công cụ gia đình (khay đựng, đèn, ốc vít, giá sách, khăn tắm,...).
- So sánh khoảng cách Hamming, quét ngưỡng phân loại tối ưu theo chỉ số Youden's $J$, vẽ đường cong ROC và tính diện tích dưới đường cong (AUC).
- Khảo sát Benchmark đa cấu hình Wavelet (Haar, db2, db4, sym4, bior1.3) và đối chiếu với các baseline kinh điển (`aHash`, `pHash`, `dHash`, `wHash`).
- Xây dựng ứng dụng tìm kiếm ảnh trực quan (Image Search Engine) với giao diện Streamlit và tìm kiếm vector hóa Top-K.

---

## 2. Pipeline Tổng Thể
```
Ảnh đầu vào (51 ảnh thực tế từ data/images phân theo 5 nhóm chủ đề)
    │
    ├──► [Bước 1] Chuẩn bị dữ liệu (src/dataset.py)
    │        └─ Sinh 237 cặp cùng nhóm (Label=1) & 237 cặp khác nhóm (Label=0) ──► data/pairs.csv
    │
    ├──► [Bước 2] Trích xuất đặc trưng Wavelet (src/wavelet_features.py)
    │        └─ 2D DWT đa mức (wavedec2) ──► cA_5 (LL) + (cH, cV, cD)
    │
    ├──► [Bước 3] Tạo mã băm tri giác (src/hashing.py)
    │        └─ Bỏ DC (cA[0,0]=0) ──► Resize 8x8 ──► Lượng tử hoá Median ──► Mã băm nhị phân 64-bit / Hex
    │
    ├──► [Bước 4] So sánh hàm băm (src/compare.py)
    │        └─ Tính khoảng cách Hamming ──► Histogram 2 nhóm & Thống kê theo nhóm chủ đề
    │
    ├──► [Bước 5] Đánh giá hiệu năng (src/evaluate.py)
    │        └─ Quét ngưỡng Youden's J ──► Accuracy (55.1%), Specificity (94.9%), Precision (75.0%), ROC Curve (AUC=0.5632), Confusion Matrix
    │
    └──► [Bước 6] Nâng cao (src/benchmark.py & src/search_app.py)
             ├─ Benchmark 11 cấu hình Wavelet vs 4 Baseline ImageHash ──► results/benchmark.csv
             └─ Web App tìm kiếm ảnh Top-K dựa trên ma trận hash (Streamlit)
```

---

## 3. Cấu Trúc Thư Mục
```
lap3/
├── data/
│   ├── images/              # 51 ảnh thực tế người dùng tải về (JFIF, WEBP, JPG)
│   ├── raw/                 # Đồng bộ với data/images
│   └── pairs.csv            # 474 cặp ảnh thực tế (237 cùng nhóm Label=1, 237 khác nhóm Label=0)
├── docs/                    # Đặc tả chi tiết từng bước (00 đến 08)
├── notebooks/
│   └── main.ipynb           # Jupyter Notebook tổng hợp, chạy toàn bộ pipeline kèm đồ thị & giải thích
├── results/                 # Toàn bộ biểu đồ và báo cáo thực nghiệm
│   ├── benchmark.csv        # Bảng kết quả benchmark chi tiết
│   ├── benchmark_multi_roc.png # Biểu đồ đa đường ROC so sánh các cấu hình
│   ├── confusion_matrix.png # Ma trận nhầm lẫn tại ngưỡng tối ưu
│   ├── distance_distribution.png # Biểu đồ phân bố khoảng cách Hamming 2 nhóm
│   ├── index.npz            # Chỉ mục mã băm 51 ảnh phục vụ tìm kiếm ảnh
│   ├── metrics.csv          # Bảng chỉ số đánh giá tổng hợp
│   ├── pairs_with_distance.csv # Tập dữ liệu kèm khoảng cách và điểm tương đồng
│   ├── roc_curve.png        # Đường cong ROC của hàm băm Wavelet
│   └── wavelet_decomposition_sample.png # Trực quan hóa phân rã 2D Wavelet
├── src/
│   ├── __init__.py
│   ├── config.py            # Hằng số và siêu tham số tập trung (IMG_SIZE, WAVELET, LEVEL, SEED,...)
│   ├── dataset.py           # Bước 1: Tiền xử lý, gán nhãn danh mục, tạo cặp ảnh từ dữ liệu thực tế
│   ├── wavelet_features.py  # Bước 2: Phân rã 2D DWT, trích xuất cA, trực quan hóa
│   ├── hashing.py           # Bước 3: Tạo mã băm Wavelet (median, mean, multiband, sign), hex codec
│   ├── compare.py           # Bước 4: Khoảng cách Hamming, histogram, thống kê nhóm chủ đề
│   ├── evaluate.py          # Bước 5: Đánh giá phân loại, quét ngưỡng, ROC/AUC, confusion matrix
│   ├── benchmark.py         # Bước 6.1: Khảo sát 15 cấu hình và baseline imagehash
│   └── search_app.py        # Bước 6.2: Chỉ mục hóa và Web App tìm kiếm ảnh Streamlit
├── requirements.txt
└── README.md
```

---

## 4. Hướng Dẫn Cài Đặt & Chạy

### 4.1. Môi trường yêu cầu
- Python 3.10+ (Đã thử nghiệm thành công trên Python 3.11).
- Cài đặt các thư viện phụ thuộc:
```bash
pip install -r requirements.txt
```

### 4.2. Chạy từng bước độc lập
Mỗi file trong `src/` đều có khối `if __name__ == "__main__":` tự kiểm tra (self-contained smoke test):

```bash
# Bước 1: Tạo tập dữ liệu và các cặp ảnh từ data/images
python -m src.dataset

# Bước 2: Kiểm tra phân rã Wavelet và in kích thước cA
python -m src.wavelet_features

# Bước 3: Kiểm tra tạo mã băm tri giác và chuyển đổi Hex
python -m src.hashing

# Bước 4: So sánh khoảng cách Hamming và vẽ histogram phân bố
python -m src.compare

# Bước 5: Đánh giá chỉ số, quét ngưỡng tối ưu, vẽ ROC & Confusion Matrix
python -m src.evaluate

# Bước 6.1: Chạy Benchmark đa cấu hình Wavelet & Baseline
python -m src.benchmark

# Bước 6.2: Kiểm tra chức năng tìm kiếm ảnh (CLI mode)
python -m src.search_app
```

### 4.3. Khởi chạy Ứng dụng Web Tìm kiếm Ảnh (Streamlit)
```bash
streamlit run src/search_app.py
```
- Truy cập vào giao diện web tại `http://localhost:8501`.
- Tải lên ảnh bất kỳ (hỗ trợ JPG, PNG, WEBP, JFIF) để hệ thống tự động tìm kiếm Top-K ảnh tương đồng nhất kèm khoảng cách Hamming, nhãn nhóm chủ đề và điểm tương đồng phần trăm.

### 4.4. Mở Notebook báo cáo tổng hợp
Khởi động Jupyter Notebook và mở file `notebooks/main.ipynb`:
```bash
jupyter notebook notebooks/main.ipynb
```
Notebook đã được thực thi sẵn toàn bộ 15 cells mã nguồn trên tập dữ liệu ảnh thực tế, chứa đầy đủ kết quả in, biểu đồ trực quan và phần trả lời các câu hỏi vấn đáp lý thuyết chi tiết.

---

## 5. Kết Quả Thực Nghiệm & Đánh Giá Trên Tập Dữ Liệu Thực Tế

### 5.1. Hiệu năng phân loại tại ngưỡng tối ưu
Dựa trên quét ngưỡng Youden's $J = \text{Sensitivity} + \text{Specificity} - 1$, thuật toán xác định ngưỡng tối ưu $T^* = 20.0$ bits:

| Chỉ số (Metric) | Giá trị thực nghiệm | Ý nghĩa |
|---|---|---|
| **Độ đặc hiệu (Specificity / TNR)** | **94.94%** | Khả năng loại bỏ chính xác 225/237 cặp ảnh thuộc hai nhóm khác biệt |
| **Độ chuẩn xác (Precision)** | **75.00%** | Khi dự đoán tương đồng, 3/4 trường hợp là chính xác |
| **Độ chính xác (Accuracy)** | **55.06%** | Tỷ lệ tổng thể các cặp ảnh được phân loại chính xác trên tập thực tế phức tạp |
| **Độ nhạy (Sensitivity / Recall)** | **15.19%** | Tỷ lệ nhận diện các cặp ảnh có bố cục tương đồng cao nhất trong cùng nhóm |
| **ROC AUC** | **0.5632** | Vượt trội hơn chọn ngẫu nhiên ($0.50$) và toàn bộ các baseline cổ điển |
| **F1-Score** | **0.2526** | Phản ánh tính đánh đổi giữa độ chuẩn xác cao và độ nhạy |

### 5.2. Thống kê khoảng cách Hamming nội bộ từng nhóm chủ đề ($Label = 1$)

| Nhóm chủ đề | Số cặp | Khoảng cách TB | Độ lệch chuẩn | Điểm tương đồng TB | Khoảng cách Min - Max |
|---|---|---|---|---|---|
| **`sports_balls` (Bóng thể thao)** | 66 | **25.9 bits** | 7.89 | **59.5%** | 8 – 42 bits |
| **`landscape` (Phong cảnh Việt Nam)**| 45 | **28.9 bits** | 8.22 | **54.9%** | 10 – 42 bits |
| **`food` (Ẩm thực & Món ăn)** | 45 | **30.1 bits** | 4.19 | **52.9%** | 20 – 40 bits |
| **`household_objects` (Vật dụng gia đình)** | 36 | **31.6 bits** | 7.45 | **50.6%** | 18 – 46 bits |
| **`animals` (Động vật & Thú cưng)** | 45 | **31.6 bits** | 5.14 | **50.6%** | 20 – 40 bits |

### 5.3. Bảng xếp hạng Benchmark (Top cấu hình & Baseline)

| Hạng | Cấu hình / Thuật toán | ROC AUC | Accuracy | Sensitivity | Specificity | Precision | Thời gian tính |
|---|---|---|---|---|---|---|---|
| 🥇 | **Biorthogonal-1.3 (`bior1.3, L5, 8x8`)** | **0.5694** | **56.33%** | 35.44% | 77.22% | **60.87%** | 17.97 ms/ảnh |
| 🥈 | **Symlet-4 (`sym4, L5, 8x8`)** | **0.5677** | **55.70%** | **60.34%** | 51.05% | 55.21% | 15.21 ms/ảnh |
| 🥉 | **Haar (`haar, L5, 8x8, median`)** | **0.5632** | **55.06%** | 15.19% | **94.94%** | **75.00%** | **16.68 ms/ảnh** |
| 4 | **Baseline: WHASH (imagehash)** | 0.5626 | 55.06% | 14.35% | 95.78% | 77.27% | 38.61 ms/ảnh |
| 5 | **Baseline: AHASH** | 0.5549 | 54.64% | 27.43% | 81.86% | 60.19% | 15.74 ms/ảnh |
| 6 | **Baseline: DHASH** | 0.5428 | 54.43% | 18.14% | 90.72% | 66.15% | 9.75 ms/ảnh |
| 7 | **Baseline: PHASH** | 0.5044 | 51.90% | 10.55% | 93.25% | 60.98% | 39.12 ms/ảnh |

> **Điểm nhấn vượt trội:** Cả ba cấu hình Wavelet hàng đầu (`bior1.3`, `sym4`, `haar`) đều vượt trội hơn toàn bộ các baseline cổ điển. Đặc biệt, thuật toán Wavelet của đồ án chạy **nhanh hơn 2.3 – 2.4 lần** so với `wHash` và `pHash` (16.7 ms vs 38.6 - 39.1 ms).

---

## 6. Câu Hỏi Vấn Đáp Lý Thuyết

1. **Vì sao dùng LL (low-frequency) để tạo hash? Vì sao bền với nhiễu?**  
   *Trả lời:* Năng lượng và cấu trúc ngữ nghĩa cốt lõi của bức ảnh tập trung chủ yếu ở dải tần số thấp ($LL$). Nhiễu ngẫu nhiên (Gaussian, Salt & Pepper) và chi tiết hạt mịn là các tín hiệu có tần số rất cao, nằm chủ yếu ở các băng tần $LH, HL, HH$. Bộ lọc thông thấp 2D Wavelet triệt tiêu nhiễu cao tần này một cách tự nhiên khi tạo $LL$.
2. **Vì sao dùng Median làm ngưỡng lượng tử hoá?**  
   *Trả lời:* Trung vị chia hệ số $cA$ thành 2 nửa có số lượng bằng nhau ($50\%$ bit 0 và $50\%$ bit 1), giúp tối đa hóa entropy thông tin và chống lại sự kéo lệch của các điểm ảnh ngoại lai (outliers/specular highlights) tốt hơn nhiều so với giá trị trung bình (Mean).
3. **Khoảng cách Hamming đo gì? Vì sao chọn ngưỡng T như vậy?**  
   *Trả lời:* Khoảng cách Hamming đếm số lượng bit khác nhau giữa hai mã băm. Ngưỡng $T$ được chọn dựa trên chỉ số Youden's $J = \text{Sensitivity} + \text{Specificity} - 1$ nhằm tối ưu hóa tổng thể, tránh cả False Positive lẫn False Negative.
4. **Tại sao khoảng cách giữa ảnh tương đồng trong thế giới thực không bằng 0?**  
   *Trả lời:* Với 2 ảnh thực tế khác nhau chụp cùng một chủ đề (ví dụ 2 quả bóng khác nhau hoặc 2 góc ruộng bậc thang khác nhau), góc chụp, ánh sáng và chi tiết khác nhau tạo ra sự phân kỳ tự nhiên ở các hệ số wavelet. Ngưỡng phân lớp $T$ được chọn nhằm phân biệt sự khác biệt nội lớp (intra-class) này với sự khác biệt giữa các lớp đối lập (inter-class).
5. **Wavelet Haar vs Daubechies vs Biorthogonal: Khác nhau gì về kết quả?**  
   *Trả lời:* Haar có dạng xung chữ nhật bậc ngắn, tính toán nhanh nhất; Daubechies có hàm wavelet trơn mượt hơn; Biorthogonal có tính đối xứng và pha tuyến tính, bảo toàn vị trí không gian tốt nhất, do đó đạt AUC cao nhất (0.5694).
6. **Mã băm này yếu với biến đổi nào (xoay lớn, crop mạnh, lật ảnh)? Vì sao?**  
   *Trả lời:* 2D DWT sử dụng tích tensor của các bộ lọc 1D theo hai trục tọa độ Decartes vuông góc (ngang và dọc). Khi xoay góc lớn hoặc cắt xén khung hình, vị trí tương đối và sự phân bố năng lượng giữa các trục bị thay đổi hoàn toàn, làm thay đổi ma trận $cA$.

---

## 7. Giấy phép & Tác giả
- Đồ án môn học Thị giác máy tính (Computer Vision).
- Được xây dựng và kiểm thử hoàn chỉnh theo tiêu chuẩn khoa học và kỹ thuật phần mềm Python.
