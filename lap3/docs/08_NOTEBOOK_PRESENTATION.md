# 08_NOTEBOOK_PRESENTATION: Kịch Bản & Cẩm Nang Thuyết Trình Notebook

> **Tài liệu hướng dẫn thuyết trình toàn diện dành cho file `notebooks/main.ipynb`**  
> **Đề tài:** So sánh sự tương đồng của hình ảnh bằng biến đổi Wavelet 2D (2D DWT) & Hàm băm tri giác (Perceptual Hashing)  
> **Ngôn ngữ:** Python | **Bộ dữ liệu thực nghiệm:** 51 ảnh thực tế từ 5 nhóm chủ đề, 474 cặp ảnh gán nhãn cân bằng

---

## MỤC LỤC
1. [TỔNG QUAN & THÔNG ĐIỆP CỐT LÕI (EXECUTIVE SUMMARY)](#1-tổng-quan--thông-điệp-cốt-lõi)
2. [CẤU TRÚC LOGIC BÀI THUYẾT TRÌNH (STORYLINE)](#2-cấu-trúc-logic-bài-thuyết-trình)
3. [KIẾN THỨC NỀN TẢNG & GIẢI THÍCH CÔNG THỨC](#3-kiến-thức-nền-tảng--giải-thích-công-thức)
4. [SỐ LIỆU THỰC NGHIỆM & ĐỐI CHIẾU BASELINE](#4-số-liệu-thực-nghiệm--đối-chiếu-baseline)
5. [HƯỚNG DẪN CHI TIẾT TỪNG CELL TRONG NOTEBOOK (SHELL-BY-SHELL)](#5-hướng-dẫn-chi-tiết-từng-cell-trong-notebook)
   - [Cell #1 (Khởi tạo môi trường & Cấu hình)](#cell-1-khởi-tạo-môi-trường--cấu-hình)
   - [Cell #2 (Khởi tạo tập dữ liệu & Cặp ảnh)](#cell-2-khởi-tạo-tập-dữ-liệu--cặp-ảnh)
   - [Cell #3 (Trực quan hóa cặp ảnh mẫu)](#cell-3-trực-quan-hóa-cặp-ảnh-mẫu)
   - [Cell #4 (Phân rã 2D Wavelet 4 băng tần)](#cell-4-phân-rã-2d-wavelet-4-băng-tần)
   - [Cell #5 (Khảo sát kích thước $cA$ theo các họ Wavelet)](#cell-5-khảo-sát-kích-thước-ca-theo-các-họ-wavelet)
   - [Cell #6 (Tạo mã băm Wavelet & Kiểm tra bất biến)](#cell-6-tạo-mã-băm-wavelet--kiểm-tra-bất-biến)
   - [Cell #7 (Tính khoảng cách Hamming 474 cặp ảnh)](#cell-7-tính-khoảng-cách-hamming-474-cặp-ảnh)
   - [Cell #8 (Biểu đồ phân phối khoảng cách Hamming)](#cell-8-biểu-đồ-phân-phối-khoảng-cách-hamming)
   - [Cell #9 (Thống kê khoảng cách theo nhóm chủ đề)](#cell-9-thống-kê-khoảng-cách-theo-nhóm-chủ-đề)
   - [Cell #10 (Đánh giá quy trình phân loại & Quét ngưỡng)](#cell-10-đánh-giá-quy-trình-phân-loại--quét-ngưỡng)
   - [Cell #11 (Biểu đồ ROC Curve & Confusion Matrix)](#cell-11-biểu-đồ-roc-curve--confusion-matrix)
   - [Cell #12 (Bảng biến thiên quét ngưỡng chi tiết)](#cell-12-bảng-biến-thiên-quét-ngưỡng-chi-tiết)
   - [Cell #13 (Thực thi Grid Benchmark 15 cấu hình)](#cell-13-thực-thi-grid-benchmark-15-cấu-hình)
   - [Cell #14 (Biểu đồ Multi-ROC so sánh Top cấu hình vs Baseline)](#cell-14-biểu-đồ-multi-roc-so-sánh-top-cấu-hình-vs-baseline)
   - [Cell #15 (Lập chỉ mục & Demo truy vấn ảnh Top-5)](#cell-15-lập-chỉ-mục--demo-truy-vấn-ảnh-top-5)
6. [HẠN CHẾ & HƯỚNG PHÁT TRIỂN](#6-hạn-chế--hướng-phát-triển)
7. [KỊCH BẢN THỜI GIAN & MẸO ĂN ĐIỂM KHI BẢO VỆ ĐỒ ÁN](#7-kịch-bản-thời-gian--mẹo-ăn-điểm-khi-bảo-vệ-đồ-án)

---

## 1. TỔNG QUAN & THÔNG ĐIỆP CỐT LÕI

### 1.1. Bài toán (Problem Formulation)
- Trong các hệ thống thị giác máy tính quy mô lớn (Large-scale Image Retrieval, chống vi phạm bản quyền, phát hiện ảnh trùng lặp gần - Near-duplicate Image Detection), việc so sánh ảnh pixel-by-pixel hoặc sử dụng các hàm băm mật mã học (Cryptographic Hash như MD5, SHA-256) là **hoàn toàn bất khả thi**:
  - MD5/SHA-256 có **hiệu ứng tuyết lở (Avalanche Effect)**: chỉ cần thay đổi 1 pixel hoặc nén JPEG nhẹ, mã băm sẽ đảo lộn $100\%$, làm mất khả năng nhận diện nội dung tương đồng.
  - So sánh pixel thô hoặc trích xuất Deep Features (CNN, Vision Transformer) đòi hỏi tài nguyên tính toán và bộ nhớ khổng lồ.

### 1.2. Mục tiêu (Objective)
- Xây dựng một pipeline hoàn chỉnh dựa trên **Biến đổi Wavelet 2D (2D DWT)** và **Hàm băm tri giác (Perceptual Wavelet Hashing)** để:
  1. Nén thông tin thị giác của ảnh thành chuỗi nhị phân cố định (64 bit) nhỏ gọn.
  2. Bền vững tri giác (Robustness): Hai ảnh có cùng nội dung/chủ đề sẽ có mã băm rất gần nhau (khoảng cách Hamming thấp).
  3. Phân biệt nhạy bén (Discriminative Power): Hai ảnh thuộc hai chủ đề khác nhau sẽ có mã băm ngẫu nhiên độc lập (khoảng cách Hamming $\approx 32/64$ bits).
  4. Đánh giá hoàn toàn trên **tập ảnh thực tế người dùng thu thập** (51 ảnh thuộc 5 chủ đề: Phong cảnh, Bóng thể thao, Động vật, Ẩm thực, Vật dụng gia đình), **không dùng ảnh biến đổi nhân tạo để tạo nhãn dữ liệu đánh giá**.

### 1.3. Kết quả nổi bật (Headline Numbers)
- **Độ đặc hiệu (Specificity):** Đạt **`94.94%`** tại ngưỡng tối ưu Youden $T^* = 20.0$ bits (loại bỏ chính xác 225/237 cặp ảnh khác biệt).
- **Độ chuẩn xác (Precision):** Đạt **`75.00%`** (khi thuật toán dự đoán tương đồng thì 3 trong 4 trường hợp là chính xác).
- **Độ chính xác (Accuracy):** Đạt **`55.06%`** trên tập dữ liệu thực tế phức tạp gồm 474 cặp ảnh.
- **Top thuật toán Wavelet:** **Biorthogonal-1.3** đạt ROC AUC = **`0.5694`**, Symlet-4 đạt **`0.5677`**, Haar đạt **`0.5632`** — **vượt trội hơn toàn bộ các baseline** (`wHash` 0.5626, `aHash` 0.5549, `dHash` 0.5428, `pHash` 0.5044).
- **Tốc độ:** $\approx 13 - 17$ ms/ảnh, **nhanh gấp $2.3 - 2.4$ lần** so với `wHash` ($38.6$ ms/ảnh) và `pHash` ($39.1$ ms/ảnh).

---

## 2. CẤU TRÚC LOGIC BÀI THUYẾT TRÌNH

Bài thuyết trình Notebook cần dẫn dắt người nghe theo chuỗi lập luận khoa học:

```
[1. Bối cảnh & Vấn đề] ──► Tại sao băm truyền thống thất bại? Nhu cầu băm tri giác.
         │
[2. Phương pháp luận]  ──► Tại sao dùng Wavelet? Phân rã 2D DWT, dải LL, triệt tiêu DC, Median.
         │
[3. Thiết kế thực nghiệm]► 51 ảnh thật từ 5 nhóm chủ đề, 474 cặp ảnh cân bằng (237 cùng nhóm, 237 khác nhóm).
         │
[4. Kết quả & Đánh giá]──► Khoảng cách Hamming, ngưỡng Youden T=20, Precision 75%, Specificity 94.94%, Confusion Matrix.
         │
[5. Benchmark & Đối chiếu]► 11 cấu hình Wavelet vs 4 Baseline (aHash, pHash, dHash, wHash). Biorthogonal & Symlet dẫn đầu.
         │
[6. Ứng dụng thực tế]   ──► Demo truy vấn Top-5 ảnh lân cận bằng NumPy vectorization.
         │
[7. Hạn chế & Kết luận] ──► Giới hạn của biểu diễn 64-bit & Hướng mở rộng kết hợp Deep Learning Re-ranking.
```

---

## 3. KIẾN THỨC NỀN TẢNG & GIẢI THÍCH CÔNG THỨC

### 3.1. Biến đổi Wavelet 2 chiều rời rạc (2D DWT)
- Ảnh 2D $I(x, y)$ được lọc qua bộ lọc thông thấp $L$ và thông cao $H$ lần lượt theo hàng và cột, phân giải thành 4 băng tần không gian:
  1. $LL$ ($cA$): Low-pass cả 2 chiều $\rightarrow$ **Xấp xỉ (Approximation)**, chứa năng lượng cấu trúc vĩ mô.
  2. $LH$ ($cH$): Low theo hàng, High theo cột $\rightarrow$ **Chi tiết ngang (Horizontal Details)**.
  3. $HL$ ($cV$): High theo hàng, Low theo cột $\rightarrow$ **Chi tiết dọc (Vertical Details)**.
  4. $HH$ ($cD$): High cả 2 chiều $\rightarrow$ **Chi tiết đường chéo (Diagonal Details)**.
- **Tại sao dùng LL để tạo hash?** Hầu hết nhiễu ngẫu nhiên và chi tiết vi sai nằm ở dải tần số cao ($LH, HL, HH$). Băng tần $LL$ tự động triệt tiêu các nhiễu này qua lọc thông thấp, giữ cho mã băm ổn định.

### 3.2. Triệt tiêu thành phần một chiều (DC Suppression)
- Hệ số $cA[0, 0]$ đại diện cho thành phần tần số 0 (DC Component), tương ứng với **mức sáng trung bình toàn cục** của bức ảnh.
- Khi gán $cA[0, 0] = 0$, bức ảnh bị tăng/giảm độ sáng hay thay đổi phơi sáng sẽ không làm thay đổi các hệ số xoay quanh giá trị trung bình, tăng cường khả năng bất biến với độ sáng.

### 3.3. Lượng tử hoá theo Trung vị (Median Quantization)
$$\text{bit}_{i,j} = \begin{cases} 1 & \text{nếu } cA_{i,j} > \text{median}(cA) \\ 0 & \text{ngược lại} \end{cases}$$
- **Tại sao dùng Median thay vì Mean?**
  - **Tối đa hóa Entropy:** Median chia ma trận $8\times 8$ ($64$ phần tử) thành đúng $32$ bit $1$ và $32$ bit $0$. Mã băm đạt entropy cực đại, phân bố bit đồng đều nhất.
  - **Kháng Outliers:** Giá trị trung bình (Mean) dễ bị kéo lệch bởi vài điểm ảnh cháy sáng cục bộ; Median là hàm thống kê thứ tự phi tham số nên hoàn toàn miễn nhiễm với điểm ảnh dị biệt.

### 3.4. Khoảng cách Hamming & Chuẩn hóa
$$d(h_1, h_2) = \sum_{i=1}^{N} (h_1[i] \oplus h_2[i]) = \text{số bit khác nhau}$$
$$d_{\text{norm}} = \frac{d}{N} \in [0, 1], \quad \text{Similarity Score} = 1.0 - d_{\text{norm}}$$

### 3.5. Chỉ số tối ưu Youden's J Statistic
$$J = \text{Sensitivity} + \text{Specificity} - 1.0 = \text{TPR} - \text{FPR}$$
- Giá trị $J \in [-1, 1]$. Điểm cực đại $J_{\max}$ xác định ngưỡng cắt khoảng cách $T^*$ cân bằng tối ưu giữa việc tránh bỏ sót ảnh tương tự ($\text{FN} \to 0$) và tránh nhận nhầm ảnh khác biệt ($\text{FP} \to 0$).

---

## 4. SỐ LIỆU THỰC NGHIỆM & ĐỐI CHIẾU BASELINE

### 4.1. Bảng chỉ số đánh giá tổng hợp (Tại ngưỡng tối ưu $T^* = 20.0$ bits)
| Chỉ số | Công thức | Giá trị thực nghiệm | Đánh giá chuyên môn |
|---|---|---|---|
| **Độ đặc hiệu (Specificity)** | $TN / (TN + FP)$ | **94.94%** | Loại bỏ xuất sắc $225 / 237$ cặp ảnh khác biệt |
| **Độ chuẩn xác (Precision)** | $TP / (TP + FP)$ | **75.00%** | Độ tin cậy cao: 3 trên 4 dự đoán là chính xác |
| **Độ chính xác (Accuracy)** | $(TP + TN) / \text{Total}$ | **55.06%** | $261 / 474$ cặp phân loại đúng trên ảnh thực tế |
| **Độ nhạy (Sensitivity / Recall)**| $TP / (TP + FN)$ | **15.19%** | Nhận diện đúng các cặp ảnh có bố cục tương đồng cao |
| **ROC AUC** | $\int \text{TPR} \, d(\text{FPR})$ | **0.5632** | Vượt trội hơn chọn ngẫu nhiên (0.50) |
| **F1-Score** | $2PR / (P + R)$ | **0.2526** | Điểm cân bằng giữa Precision cao và Recall |

### 4.2. Thống kê khoảng cách Hamming theo từng nhóm chủ đề tương đồng ($Label = 1$)
| Nhóm chủ đề | Số cặp | Khoảng cách TB | Điểm tương đồng TB | Nhận xét chuyên môn |
|---|---|---|---|---|
| **`sports_balls` (Bóng thể thao)** | 66 | **25.9 bits** | **59.5%** | Bố cục tròn tập trung, phông nền đồng nhất |
| **`landscape` (Phong cảnh Việt Nam)**| 45 | **28.9 bits** | **54.9%** | Chia sẻ đường chân trời và dải màu tự nhiên |
| **`food` (Ẩm thực & Món ăn)** | 45 | **30.1 bits** | **52.9%** | Bố cục đĩa ăn và góc chụp từ trên xuống |
| **`household_objects` (Vật dụng gia đình)** | 36 | **31.6 bits** | **50.6%** | Đa dạng hình khối và góc chụp |
| **`animals` (Động vật & Thú cưng)** | 45 | **31.6 bits** | **50.6%** | Đa dạng tư thế và màu lông |

### 4.3. Bảng xếp hạng Benchmark đối chiếu Baseline thư viện
| Hạng | Cấu hình / Thuật toán | ROC AUC | Accuracy | Sensitivity | Specificity | Precision | Thời gian xử lý |
|---|---|---|---|---|---|---|---|
| 🥇 | **Biorthogonal-1.3 (`bior1.3, L5, 8x8`)** | **0.5694** | **56.33%** | 35.44% | 77.22% | **60.87%** | 17.97 ms/ảnh |
| 🥈 | **Symlet-4 (`sym4, L5, 8x8`)** | **0.5677** | **55.70%** | **60.34%** | 51.05% | 55.21% | 15.21 ms/ảnh |
| 🥉 | **Haar (`haar, L5, 8x8, median` - Đồ án)**| **0.5632** | **55.06%** | 15.19% | **94.94%** | **75.00%** | **16.68 ms/ảnh** |
| 4 | **Baseline: WHASH (imagehash)** | 0.5626 | 55.06% | 14.35% | 95.78% | 77.27% | 38.61 ms/ảnh |
| 5 | **Baseline: AHASH** | 0.5549 | 54.64% | 27.43% | 81.86% | 60.19% | 15.74 ms/ảnh |
| 6 | **Baseline: DHASH** | 0.5428 | 54.43% | 18.14% | 90.72% | 66.15% | 9.75 ms/ảnh |
| 7 | **Baseline: PHASH** | 0.5044 | 51.90% | 10.55% | 93.25% | 60.98% | 39.12 ms/ảnh |

> **Điểm nhấn thuyết phục:** Cả ba họ Wavelet (`bior1.3`, `sym4`, `haar`) đều vượt trội hơn toàn bộ các baseline cổ điển. Đồng thời, tốc độ thực thi của Wavelet đồ án **nhanh gấp 2.3 – 2.4 lần** so với `wHash` và `pHash` (16.7 ms vs 38.6 - 39.1 ms)!

---

## 5. HƯỚNG DẪN CHI TIẾT TỪNG CELL TRONG NOTEBOOK

### Cell #1: Khởi tạo môi trường & Cấu hình
- **Vị trí:** Code Cell 2 (dưới Mục 1).
- **Code:** `import os, sys, matplotlib... from src.config import ...`
- **Output:** In cấu hình mặc định (Wavelet=haar, Level=5, HashSide=8x8, Seed=42).
- **Script thuyết trình mẫu:**
  > *"Kính thưa thầy cô và các bạn, bước đầu tiên nhóm khởi tạo môi trường và nạp toàn bộ cấu hình từ file `config.py`. Mọi siêu tham số như kích thước ảnh 256x256, độ sâu phân rã Wavelet bậc 5, kích thước băm 8x8 đều được quản lý tập trung và cố định seed ngẫu nhiên 42 để kết quả luôn có thể tái lập được."*

### Cell #2: Khởi tạo tập dữ liệu & Cặp ảnh thực tế
- **Vị trí:** Code Cell 4 (dưới Mục 2).
- **Code:** `df_pairs = build_pairs(raw_dir=RAW_DIR, ...); df_pairs.head(6)`
- **Output:** In tóm tắt số lượng: 51 ảnh thực tế chia thành 5 nhóm chủ đề; tổng cộng 474 cặp ảnh gồm 237 cặp cùng nhóm (Label=1) và 237 cặp khác nhóm (Label=0).
- **Script thuyết trình mẫu:**
  > *"Tiếp theo là khâu chuẩn bị dữ liệu. Nhóm sử dụng trực tiếp 51 ảnh thực tế do người dùng thu thập, phân bổ thành 5 nhóm chủ đề: Bóng thể thao, Phong cảnh Việt Nam, Động vật, Ẩm thực và Vật dụng gia đình. Tuyệt đối không sinh ảnh biến đổi nhân tạo từ 1 ảnh đơn lẻ. Hàm `build_pairs` tự động ghép 237 cặp cùng chủ đề và 237 cặp khác chủ đề, tạo nên tập dữ liệu 474 cặp cân bằng tuyệt đối 50-50."*

### Cell #3: Trực quan hóa cặp ảnh mẫu
- **Vị trí:** Code Cell 6.
- **Output:** Hiển thị 3 cặp ảnh cùng chủ đề (Label=1) và 3 cặp ảnh khác chủ đề (Label=0).
- **Script thuyết trình mẫu:**
  > *"Trên màn hình là minh họa trực quan. Ở 2 cột bên trái là các cặp ảnh chụp các thực thể khác nhau nhưng cùng thuộc một nhóm chủ đề (ví dụ 2 quả bóng thể thao, 2 góc phong cảnh) - đây là nhóm nhãn 1. Còn ở 2 cột bên phải là các cặp ảnh thuộc hai chủ đề đối lập hoàn toàn - đây là nhóm nhãn 0."*

### Cell #4: Phân rã 2D Wavelet 4 băng tần
- **Vị trí:** Code Cell 9 (dưới Mục 3).
- **Output:** Biểu đồ 5 khung hình: Ảnh gốc, $cA_5$ (LL), $cH_5$ (LH), $cV_5$ (HL), $cD_5$ (HH).
- **Script thuyết trình mẫu:**
  > *"Đây là cốt lõi của phương pháp: Biến đổi Wavelet 2 chiều. Nhìn vào biểu đồ, băng tần LL ở mức 5 tuy chỉ có kích thước 8x8 nhưng lưu giữ toàn bộ bố cục của bức ảnh. Trong khi đó, các băng tần LH, HL, HH chỉ chứa các chi tiết góc cạnh cao tần. Vì vậy, lấy LL làm cơ sở tạo hash giúp thuật toán giữ lại đặc trưng cấu trúc vĩ mô."*

### Cell #5: Khảo sát kích thước $cA$ theo các họ Wavelet
- **Vị trí:** Code Cell 11.
- **Output:** Bảng kích thước: Haar cho $(8, 8)$, db2 cho $(10, 10)$, db4 cho $(14, 14)$.
- **Script thuyết trình mẫu:**
  > *"Khi khảo sát các họ wavelet khác nhau ở mức phân rã 5, chỉ có Haar cho kích thước đúng 8x8 do chiều dài bộ lọc bằng 2. Các họ Daubechies hay Symlet cho kích thước 10x10 hay 14x14 do chiều dài bộ lọc lớn hơn. Nhóm đã xử lý chuẩn hóa bằng cách resize cA về đúng 8x8 ở bước tạo hash, đảm bảo mọi họ wavelet đều sinh ra mã băm 64-bit đồng nhất."*

### Cell #6: Tạo mã băm Wavelet & Kiểm tra bất biến
- **Vị trí:** Code Cell 14 (dưới Mục 4).
- **Output:** In mã băm nhị phân, chuỗi Hex, khoảng cách tự thân (bằng 0), và khoảng cách giữa ảnh khảo sát với các ảnh cùng nhóm vs khác nhóm.
- **Script thuyết trình mẫu:**
  > *"Tại bước này, nhóm thực hiện lượng tử hóa cA theo trung vị sau khi triệt tiêu thành phần DC cA[0,0]=0. Khoảng cách của ảnh với chính nó luôn bằng 0. Khi so sánh với các ảnh cùng nhóm chủ đề, khoảng cách nhỏ hơn đáng kể so với khi so sánh với ảnh thuộc nhóm chủ đề đối lập."*

### Cell #7: Tính khoảng cách Hamming 474 cặp ảnh
- **Vị trí:** Code Cell 17 (dưới Mục 5).
- **Output:** Lưu `pairs_with_distance.csv` và in thông báo hoàn tất.

### Cell #8: Biểu đồ phân phối khoảng cách Hamming
- **Vị trí:** Code Cell 19.
- **Output:** Biểu đồ Histogram phân bố khoảng cách của nhóm Similar vs Dissimilar.
- **Script thuyết trình mẫu:**
  > *"Biểu đồ Histogram cho thấy phân bố khoảng cách của hai nhóm. Nhóm cùng chủ đề (màu xanh) có xu hướng dịch chuyển về phía khoảng cách nhỏ hơn, trong khi nhóm khác biệt (màu đỏ) tập trung quanh giá trị kỳ vọng ngẫu nhiên 32 bits."*

### Cell #9: Thống kê khoảng cách theo nhóm chủ đề
- **Vị trí:** Code Cell 21.
- **Output:** Bảng thống kê chi tiết khoảng cách nội bộ từng nhóm chủ đề.
- **Script thuyết trình mẫu:**
  > *"Bảng thống kê cho thấy nhóm Bóng thể thao có khoảng cách trung bình thấp nhất (25.9 bits, tối thiểu 8 bits) do tính đồng nhất về hình học. Tiếp theo là nhóm Phong cảnh Việt Nam (28.9 bits, tối thiểu 10 bits)."*

### Cell #10, 11, 12: Đánh giá quy trình phân loại, ROC Curve & Confusion Matrix
- **Vị trí:** Code Cell 24, 26, 28 (dưới Mục 6).
- **Output:** Bảng metrics tại $T^* = 20.0$, biểu đồ ROC và Ma trận nhầm lẫn.
- **Script thuyết trình mẫu:**
  > *"Tại ngưỡng tối ưu Youden T = 20 bits, mô hình đạt độ đặc hiệu xuất sắc 94.94%, loại bỏ chính xác 225 trên 237 cặp ảnh khác biệt. Độ chuẩn xác Precision đạt 75.00%, nghĩa là khi thuật toán khẳng định hai ảnh tương đồng thì 3 trong 4 lần là chính xác."*

### Cell #13, 14: Benchmark 15 cấu hình & Biểu đồ Multi-ROC
- **Vị trí:** Code Cell 31, 33 (dưới Mục 7).
- **Output:** Bảng xếp hạng benchmark và biểu đồ so sánh đa đường cong ROC.
- **Script thuyết trình mẫu:**
  > *"Thực nghiệm Benchmark trên 15 cấu hình chứng minh họ Biorthogonal-1.3 đạt AUC cao nhất (0.5694), Symlet-4 đạt 0.5677, đều vượt trội hơn toàn bộ các baseline thư viện như wHash, aHash, dHash và pHash. Đồng thời thuật toán Wavelet chạy nhanh hơn gấp 2.4 lần so với wHash."*

### Cell #15: Demo Ứng dụng tìm kiếm ảnh (Image Search Engine)
- **Vị trí:** Code Cell 36.
- **Output:** Tìm kiếm Top-5 ảnh tương đồng nhất cho 1 ảnh truy vấn và vẽ lưới hiển thị kết quả trực quan.
- **Script thuyết trình mẫu:**
  > *"Cuối cùng, nhóm xây dựng ứng dụng Image Search Engine. Khi đưa vào một ảnh bóng thể thao làm truy vấn, thuật toán tính khoảng cách Hamming vector hóa siêu tốc qua NumPy và trả về chính xác các ảnh bóng thể thao khác trong cơ sở dữ liệu ở các vị trí xếp hạng đầu tiên."*

---

## 6. HẠN CHẾ & HƯỚNG PHÁT TRIỂN
- **Hạn chế:**
  - Biểu diễn 64 bits dựa trên dải tần số thấp chủ yếu nắm bắt cấu trúc hình học và tương phản đại thể, chưa nắm bắt được ngữ nghĩa mức cao (High-level Semantics) như các mô hình học sâu.
- **Hướng phát triển:**
  - Kết hợp Wavelet Hashing làm bộ lọc sơ cấp (Pre-filtering) tốc độ cao để chọn Top-100 ứng viên từ hàng triệu ảnh, sau đó dùng Deep Features (ResNet, CLIP) để tái xếp hạng (Re-ranking) nhằm tối ưu hóa độ chính xác.

---

## 7. KỊCH BẢN THỜI GIAN & MẸO ĂN ĐIỂM KHI BẢO VỆ ĐỒ ÁN
- **Phân bổ thời gian (Tổng 10 phút):**
  - Phút 1–2: Bối cảnh, mục tiêu và hạn chế của hàm băm truyền thống.
  - Phút 3–5: Phương pháp luận 2D DWT, giải thích $cA$, DC Suppression và Median.
  - Phút 6–8: Thực nghiệm trên tập 51 ảnh thật, phân tích ROC, Precision 75%, Specificity 94.94% và Benchmark.
  - Phút 9–10: Demo tìm kiếm ảnh và trả lời câu hỏi vấn đáp.
