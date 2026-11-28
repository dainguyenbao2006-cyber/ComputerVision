# Kịch bản Thuyết trình & Phân tích Notebook: `final_presentation.ipynb`

Tài liệu chuẩn bị thuyết trình và vấn đáp cho toàn bộ notebook [`notebooks/final_presentation.ipynb`](file:///d:/computerevisionincholl/lap2/notebooks/final_presentation.ipynb), được thiết kế theo mạch logic chuẩn học thuật:  
**Bối cảnh/Vấn đề $\to$ Phương pháp $\to$ Thực nghiệm $\to$ Kết quả $\to$ Phân tích $\to$ Hạn chế & Hướng phát triển**, đi kèm giải thích chi tiết **Input / Output / Ý nghĩa biểu đồ** cho từng cell.

---

# PHẦN A: KHUNG THUYẾT TRÌNH TỔNG THỂ (6 BƯỚC LOGIC)

## 1. Bối cảnh, Bài toán & Mục tiêu
* **Bối cảnh & Vấn đề**: Ảnh số thu được từ cảm biến thực tế thường gặp các vấn đề: thiếu/thừa sáng, tương phản kém, nhiễu tín hiệu (nhiễu muối tiêu, nhiễu Gaussian) và cấu trúc biên cạnh phức tạp. Để các hệ thống Thị giác máy tính (phân đoạn, đếm đối tượng, nhận dạng hình dạng) hoạt động chính xác, cần các bước tiền xử lý trong miền không gian và phát hiện biên hiệu quả.
* **Mục tiêu của bài thực hành**:
  1. Làm chủ 4 nhóm kỹ thuật cốt lõi: **Point operations**, **Linear filtering**, **Non-linear filtering & Gradient edge detection**, và **Canny Edge Detector**.
  2. **Hiểu bản chất toán học**: Tự cài đặt thuật toán nền tảng bằng NumPy (tích chập 2D `convolve`, phân rã 6 bước Canny) rồi đối chiếu với thư viện chuẩn (`OpenCV`, `scikit-image`).
  3. **Đánh giá định lượng & trực quan**: Không chỉ nhìn bằng mắt thường mà chứng minh bằng số liệu (`PSNR`, `edge_density`, `mean/std`, số đối tượng phát hiện) và công cụ trực quan (`histogram`, `diff_map`, `zoom_and_profile`, `heatmap kernel`).

---

## 2. Phương pháp & Cách tiếp cận
Dự án tách biệt mã nguồn xử lý tái sử dụng trong [`src/`](file:///d:/computerevisionincholl/lap2/src) và trình bày thực nghiệm trong một notebook duy nhất chạy thông suốt (`Restart & Run All`):

```mermaid
flowchart LR
    A["Ảnh đầu vào\n(bruno.jpg / coins)"] --> B["I. Point Operations\ng = T[f(x,y)]"]
    B --> C["II. Linear Filters\ng = f * h (Convolution)"]
    C --> D["III. Edge & Non-linear\nSobel/Prewitt/Median/Bilateral"]
    D --> E["IV. Canny Detector\nNMS + Hysteresis"]
    E --> F["Ứng dụng\nContours, Hough, Color Canny"]
```

* **Baseline đối chiếu**:
  * Ảnh gốc `gray` làm baseline cho các phép biến đổi điểm ảnh và lọc tuyến tính.
  * Ảnh dính 5% nhiễu muối tiêu (`PSNR = 18.04 dB`) làm baseline cho bài toán khử nhiễu.
  * Toán tử `Sobel` và `Canny mặc định (100, 200)` làm baseline cho các thí nghiệm tối ưu tham số Canny.

---

## 3. Thiết lập Thực nghiệm
* **Dữ liệu chính**: [`data/images/bruno.jpg`](file:///d:/computerevisionincholl/lap2/data/images/bruno.jpg) — ảnh thực tế độ phân giải Full HD `(1180, 1920, 3)`, kiểu `uint8`; ảnh xám có `mean = 84.06`, `std = 47.05`.
* **Dữ liệu bổ trợ**: Ảnh `skimage.data.coins()` (24 đồng xu) dùng để kiểm chứng bài toán nhiều chi tiết, tìm Contour và nhận dạng đường tròn Hough.
* **Thước đo (Metrics)**:
  * **Histogram Mean / Std**: Đánh giá dịch chuyển và độ trải dải sáng.
  * **Max Absolute Difference**: Đối chiếu độ chính xác của `convolve` tự cài với `OpenCV`.
  * **PSNR (dB)**: $\text{PSNR} = 10 \log_{10}\left(\frac{255^2}{\text{MSE}}\right)$ — đánh giá chất lượng khử nhiễu (càng cao càng tốt).
  * **Edge Density**: $\frac{\sum [\text{edges} > 0]}{H \times W}$ — đánh giá mật độ cạnh khi thay đổi tham số Canny.
  * **Object Count**: Số lượng đối tượng trích xuất được (ground truth = 24 đồng xu).

---

## 4. Tổng hợp Kết quả Định lượng (Số liệu thuyết phục)

### Bảng 1: Biến đổi thống kê trong Point Operations (trên `bruno.jpg`)
| Phép biến đổi | Công thức | Mean (độ sáng TB) | Std (độ phân tán) | Hiện tượng Histogram |
| :--- | :--- | :---: | :---: | :--- |
| **Ảnh gốc (Baseline)** | $f(x,y)$ | `84.06` | `47.05` | Phân bố chuẩn lệch tối nhẹ |
| **Brightness (+60)** | $\text{clip}(f + 60)$ | `142.75` | — | Dịch phải ~60 đơn vị (chênh 1.31 do clip tại 255) |
| **Brightness (-60)** | $\text{clip}(f - 60)$ | `32.37` | — | Dịch trái, tích lũy mạnh tại 0 (clip đáy) |
| **Contrast (×1.5)** | $\text{clip}(1.5f)$ | `122.45` | `61.24` | Kéo giãn rộng ra 2 phía (std tăng +30.2%) |
| **Contrast (×0.5)** | $\text{clip}(0.5f)$ | `41.78` | `23.53` | Co cụm chính xác còn một nửa (`47.05 / 2`) |
| **Negative** | $255 - f$ | `170.94` | `47.05` | Lật đối xứng hoàn hảo ($255 - 84.06 = 170.94$) |
| **Otsu Threshold** | Tự tối ưu phương sai | Ngưỡng $T = 80$ | — | Tự động tách nền/chủ thể theo 2 đỉnh histogram |

### Bảng 2: So sánh các bộ lọc khử nhiễu muối tiêu 5% (Cell 37)
| Phương pháp lọc | Loại bộ lọc | PSNR so với ảnh gốc | Chênh lệch so với Baseline | Đánh giá |
| :--- | :--- | :---: | :---: | :--- |
| **Ảnh nhiễu 5% (Baseline)** | — | `18.04 dB` | `0.00 dB` | Nhiễu xung 0/255 phá vỡ toàn ảnh |
| **Bilateral (d=9, 75, 75)** | Phi tuyến | `22.42 dB` | `+4.38 dB` | Thất bại với muối tiêu (nhầm nhiễu là cạnh) |
| **Mean 5×5** | Tuyến tính | `27.28 dB` | `+9.24 dB` | Trải nhiễu thành đốm xám, mờ cạnh nặng |
| **Gaussian 5×5 (σ=1.2)** | Tuyến tính | `27.52 dB` | `+9.48 dB` | Nhỉnh hơn Mean nhưng vẫn làm mờ khắp ảnh |
| **Median 5×5** | **Phi tuyến** | **`30.38 dB`** | **`+12.34 dB`** | **Tốt nhất — loại bỏ hoàn toàn outlier 0/255** |

### Bảng 3: Khảo sát tham số Canny Edge Detector (Cell 47 & Cell 55)
| Thí nghiệm | Cấu hình tham số | Edge Density | Tỉ lệ % pixel cạnh | Nhận xét |
| :--- | :--- | :---: | :---: | :--- |
| **Thay đổi $\sigma$** (`skimage`, `50/150`) | $\sigma = 0.5$ | `0.0537` | `5.37%` | Rất nhạy chi tiết nhỏ & nhiễu |
| | $\sigma = 1.0$ | `0.0162` | `1.62%` | Cân bằng chi tiết và độ sạch |
| | $\sigma = 2.0$ | `0.0047` | `0.47%` | Chỉ giữ đường biên cấu trúc chính |
| | $\sigma = 3.0$ | `0.0019` | `0.19%` | Giảm ~28 lần so với $\sigma=0.5$, mất nhiều cạnh |
| **Thay đổi ngưỡng** (`cv2.Canny`) | `low=30, high=90` | `0.1991` | `19.91%` | Quá nhiều cạnh giả/nhiễu (gần 1/5 ảnh) |
| | `low=50, high=150` | `0.0994` | `9.94%` | Bắt đầy đủ chi tiết nhưng hơi rối nền |
| | `low=100, high=200` | `0.0449` | `4.49%` | Hợp lý, nổi bật chủ thể |
| | `low=150, high=250` | `0.0234` | `2.34%` | Giảm ~8.5 lần, có nguy cơ đứt cạnh mờ |
| **Ảnh màu vs Grayscale** (`100/200`) | Grayscale Canny | `0.0449` | `4.49%` | Mất biên giữa 2 màu cùng độ sáng |
| | **Color Canny (OR 3 kênh)** | **`0.0642`** | **`6.42%`** | **Tăng +43% pixel cạnh, giữ biên chuyển màu** |
| **Ứng dụng đếm đối tượng** (`coins`) | Canny + Closing + Contours | **24 / 24** | — | Đếm chính xác 100% số đồng xu |
| | Hough Circle (`param1=150`) | **24 / 24** | — | Khớp hoàn toàn với Contours |

---

## 5. Phân tích Chuyên sâu (Những điểm "ăn điểm" khi vấn đáp)
1. **Tại sao Cell 24 sai khác tối đa giữa `convolve` tự cài và OpenCV lên tới `89` (Mean) và `74` (Gaussian)?**
   * **Phân tích**: Nếu kiểm tra phần lõi bên trong ảnh (`[2:-2, 2:-2]`), sai khác tối đa chỉ là **1** (do sai số làm tròn `float32` $\to$ `uint8`). Con số `89` và `74` chỉ xuất hiện ở **2 hàng/cột viền ngoài cùng**, vì hàm `lf.convolve` dùng **Zero Padding** (`mode="constant"`, đệm số 0 làm viền bị tối lại), còn OpenCV mặc định dùng **`BORDER_REFLECT_101`** (đối xứng gương).
2. **Tại sao `Bilateral` là lọc phi tuyến cao cấp nhưng PSNR lại thấp nhất (`22.42 dB`) trên nhiễu muối tiêu?**
   * **Phân tích**: Bilateral lọc theo độ chênh cường độ màu ($\sigma_{\text{color}}$). Hạt nhiễu muối tiêu có giá trị cực đoan `0` hoặc `255`, chênh lệch cực lớn với láng giềng nên trọng số quang trắc $G_{\sigma_c} \approx 0$. Bilateral **hiểu nhầm hạt nhiễu là biên cạnh sắc nét** và cố tình giữ nó lại! Bilateral chỉ mạnh với **nhiễu Gaussian biên độ nhỏ**, còn nhiễu xung phải dùng **Median**.
3. **Tại sao cùng ngưỡng `(100, 200)` nhưng `cv2.Canny` ra mật độ `4.49%` còn `skimage.feature.canny` chỉ ra `0.73%`?**
   * **Phân tích**: `cv2.Canny` tính độ lớn gradient trực tiếp bằng Sobel không chuẩn hóa (biên độ lớn, có thể vượt 255), trong khi `skimage` tính đạo hàm trên Gaussian đã chuẩn hóa biên độ nên cùng ngưỡng `100/200` đối với `skimage` là ngưỡng rất khắt khe.

---

## 6. Kết luận, Hạn chế & Hướng phát triển
* **Kết luận**:
  * **Point operations** nhanh, độc lập từng pixel nhưng không khai thác cấu trúc không gian.
  * **Linear filters** (tích chập) giải quyết tốt bài toán làm mờ/làm nét nhưng đánh đổi giữa khử nhiễu và độ sắc cạnh.
  * **Non-linear filters**: Median là lựa chọn số 1 cho nhiễu xung; Bilateral tối ưu cho làm mịn giữ biên với nhiễu nhẹ.
  * **Canny** vượt trội Sobel/Laplacian nhờ **NMS** (cạnh mỏng 1 px) và **Hysteresis** (liên tục, ít nhiễu), làm nền tảng vững chắc cho Contours và Hough Transform.
* **Hạn chế**:
  * Global thresholding thất bại khi ánh sáng không đều.
  * Canny nhạy cảm với bộ 3 tham số $(\sigma, T_{\text{low}}, T_{\text{high}})$ khi điều kiện ánh sáng/tương phản thay đổi.
  * Chưa có bộ ground-truth cạnh chuẩn (như BSDS500) để đo Precision/Recall/F1-score cho ảnh `bruno.jpg`.
* **Hướng phát triển**:
  * Tiền xử lý tương phản cục bộ bằng **CLAHE** và chọn ngưỡng thích nghi (**Adaptive Thresholding**, **Auto-Canny**).
  * Áp dụng các mô hình phát hiện biên học sâu (**HED**, **DexiNed**) để nhận diện biên ngữ nghĩa (semantic edges) thay vì chỉ dựa vào gradient mức xám.

---
---

# PHẦN B: KỊCH BẢN THUYẾT TRÌNH CHI TIẾT TỪNG CELL

> Dưới đây là hướng dẫn chi tiết cho từng cell trong [`notebooks/final_presentation.ipynb`](file:///d:/computerevisionincholl/lap2/notebooks/final_presentation.ipynb): **Input**, **Output**, **Biểu đồ thể hiện điều gì**, và **Câu dẫn thuyết trình**.

---

## Khởi tạo & Khảo sát dữ liệu (Cell 0 – Cell 2)

### Cell 0 (Markdown) & Cell 1 (Code) — Nạp thư viện & Ảnh đầu vào
* **Input**: Đường dẫn mặc định tới `data/images/bruno.jpg` thông qua `load_image()`.
* **Output**:
  * Console: Đọc thành công `bruno.jpg`, kích thước `(1180, 1920, 3)`, kiểu `uint8`.
  * Mảng `img` (BGR 3 kênh) và `gray` (1 kênh mức xám, `mean = 84.06`).
  * Hiển thị 2 ảnh cạnh nhau (Color vs Grayscale).
* **Biểu đồ thể hiện điều gì**: Xác nhận ảnh đầu vào được nạp đúng hệ màu RGB (nhờ hàm `show()` tự chuyển BGR $\to$ RGB) và bản chuyển đổi mức xám vẫn giữ đầy đủ cấu trúc chủ thể (cầu thủ Bruno trên nền khán đài nhiều chi tiết).
* **Lời dẫn**: *"Đầu tiên, em nạp ảnh đầu vào `bruno.jpg` kích thước Full HD 1180×1920. Em dùng ảnh này vì nó có đủ 3 đặc trưng thử thách: chủ thể có biên rõ, mặt cỏ có vân mịn, và khán đài phía sau có rất nhiều chi tiết tần số cao."*

### Cell 2 (Markdown) — Giới thiệu bộ công cụ trực quan hóa
* **Ý nghĩa**: Nhấn mạnh trước với giảng viên rằng toàn bộ bài không chỉ nhìn ảnh bằng mắt thường mà sẽ soi sâu bằng 5 công cụ trong `src/utils.py`: Histogram, Diff map, Zoom & Profile, Kernel Heatmap, và Canny 6 bước.

---

## Phần I: Toán tử điểm ảnh — Point Operations (Cell 3 – Cell 22)

### Cell 3, 4 (Markdown) & Cell 5 (Code) — Thay đổi độ sáng (Brightness)
* **Input**: Ảnh xám `gray` và tham số $\beta \in \{+60, -60\}$.
* **Output**:
  * 3 ảnh `uint8`: Gốc, sáng hơn ($\beta=+60$), tối hơn ($\beta=-60$).
  * Lưu hình tại [`outputs/figures/1_brightness.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/1_brightness.png).
* **Biểu đồ thể hiện điều gì**: Toàn bộ bức ảnh sáng lên hoặc tối đi đồng đều. Khi $\beta = +60$, vùng áo trắng và mảng sáng đạt bão hòa (255); khi $\beta = -60$, vùng tối ở khán đài chìm về 0.
* **Kiến thức cần nhấn**: Bắt buộc ép kiểu sang `int16` trước khi cộng rồi `np.clip(0, 255)` về `uint8` để tránh lỗi tràn số (overflow/underflow).

### Cell 6 (Markdown) & Cell 7 (Code) — Histogram của Brightness
* **Input**: `gray` và `po.adjust_brightness(gray, 60)`.
* **Output**: Lưới $2 \times 2$ gồm 2 ảnh và 2 biểu đồ Histogram 64 bins.
* **Biểu đồ thể hiện điều gì**: Toàn bộ hình dáng đồ thị histogram **dịch chuyển tịnh tiến sang phải đúng ~60 đơn vị** (`mean` tăng từ `84` lên `143`), cấu trúc các đỉnh không đổi, chỉ có một cột nhỏ tích lũy tại mức `255` do cơ chế `clip`.

### Cell 8 (Markdown) & Cell 9 (Code) — Thay đổi độ tương phản (Contrast)
* **Input**: `gray` và hệ số $\alpha \in \{1.5, 0.5\}$.
* **Output**:
  * 3 ảnh `uint8`: Gốc, tăng tương phản ($\alpha=1.5$), giảm tương phản ($\alpha=0.5$).
  * Lưu hình tại [`outputs/figures/2_contrast.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/2_contrast.png).
* **Biểu đồ thể hiện điều gì**: Với $\alpha=1.5$, vùng sáng sáng rực và tách biệt hẳn vùng tối (ảnh sắc nét hơn về cảm quan); với $\alpha=0.5$, ảnh xám xịt, mờ đục, các chi tiết khó phân biệt.

### Cell 10 (Markdown) & Cell 11 (Code) — Histogram của Contrast
* **Input**: `gray`, `Contrast ×1.5`, `Contrast ×0.5`.
* **Output**: 2 khung so sánh $2 \times 2$ ảnh + histogram.
* **Biểu đồ thể hiện điều gì**:
  * Với $\alpha = 1.5$: Phân bố bị **kéo giãn (stretch)** rộng ra toàn dải $[0, 255]$ (`std` tăng từ `47.05` lên `61.24`), xuất hiện cột cao tại `255` do các pixel $> 170$ bị clip.
  * Với $\alpha = 0.5$: Phân bố bị **co cụm (shrink)** vào nửa trái $[0, 127]$ (`std` giảm đúng một nửa còn `23.53`).

### Cell 12 (Markdown) & Cell 13, 14 (Code) — Ảnh âm bản (Negative)
* **Input**: `gray`.
* **Output**:
  * Cell 13: 2 ảnh (Gốc và Negative), lưu tại [`outputs/figures/3_negative.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/3_negative.png).
  * Cell 14: So sánh ảnh + Histogram (`mean` gốc = `84`, `mean` negative = `171`).
* **Biểu đồ thể hiện điều gì**: Mọi sắc độ đảo ngược ($g = 255 - f$): quần trắng thành đen, nền tối thành sáng trắng. Trên biểu đồ, hình dạng Histogram **lật đối xứng gương hoàn toàn** qua trục giữa $127.5$.

### Cell 15 (Markdown) & Cell 16 (Code) — Cắt ngưỡng (Thresholding & Otsu)
* **Input**: `gray`, ngưỡng tay `T = 100`, `T = 160`, và thuật toán tự động `cv2.THRESH_OTSU`.
* **Output**:
  * Tìm được ngưỡng Otsu tự động: **`T = 80`**.
  * Hiển thị 4 ảnh nhị phân, lưu tại [`outputs/figures/4_threshold.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/4_threshold.png).
* **Biểu đồ thể hiện điều gì**: Ngưỡng `T = 160` quá cao nên chỉ giữ lại quần trắng và mảng phản sáng; `T = 100` và `Otsu (T = 80)` tách được dáng cầu thủ và mặt sân rõ hơn, tuy nhiên do ánh sáng nền phức tạp nên vẫn lẫn một phần khán đài.

### Cell 17, 18, 19 (Code) — Histogram so sánh từng mức ngưỡng
* **Input**: `gray` và ảnh nhị phân tại $T = 100, 160, 80$.
* **Output**: 3 khung `compare_hist` tương ứng.
* **Biểu đồ thể hiện điều gì**: Histogram đầu ra chỉ còn **đúng 2 cột duy nhất tại `0` và `255`**. Khi $T$ tăng từ `80` $\to$ `100` $\to$ `160`, cột `0` (đen) cao dần lên và cột `255` (trắng) thấp dần xuống (mean giảm tương ứng).

### Cell 20 (Markdown) & Cell 21 (Code) — Tổng hợp các vạch ngưỡng trên Histogram
* **Input**: `gray`, các ngưỡng `100` (đỏ), `160` (cam), `otsu_t = 80` (xanh lá) và ảnh kết quả `otsu`.
* **Output**: Biểu đồ 2 cột: Trái là Histogram gốc kèm 3 vạch đứng; Phải là kết quả Otsu.
* **Biểu đồ thể hiện điều gì**: Minh họa trực quan cách ngưỡng chia đôi phân bố — toàn bộ pixel bên phải vạch biến thành trắng (255), bên trái thành đen (0). Vạch xanh Otsu (`T = 80`) nằm đúng vị trí tối ưu hóa phương sai giữa 2 lớp (between-class variance).

### Cell 22 (Markdown) — Tiểu kết Phần I
* **Lời dẫn**: Chốt lại sự khác biệt giữa dịch histogram (brightness) và co giãn histogram (contrast), chuyển sang Phần II vì toán tử điểm không xử lý được thông tin không gian/nhiễu.

---

## Phần II: Lọc tuyến tính — Linear Filtering (Cell 23 – Cell 28)

### Cell 23 (Markdown) & Cell 24 (Code) — Tích chập 2D tự cài & Các bộ lọc tuyến tính
* **Input**: `gray`, `mean_kernel(5)`, `gaussian_kernel(5, sigma=1.2)`, `SHARPEN_KERNEL` ($3\times 3$), `unsharp_mask(sigma=2.0, amount=1.5)`.
* **Output**:
  * Console: `Sai khác tối đa (mean vs cv2.blur): 89`, `Sai khác tối đa (gauss vs cv2.Gaussian): 74` *(phần lõi bên trong ảnh sai khác tối đa chỉ = 1)*.
  * 5 ảnh so sánh, lưu tại [`outputs/figures/5_linear.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/5_linear.png).
* **Biểu đồ thể hiện điều gì**:
  * `Mean 5x5`: Mờ đều, làm nhòe khán đài và viền áo mạnh nhất.
  * `Gaussian 5x5`: Mờ mượt và tự nhiên hơn Mean.
  * `Sharpen kernel`: Cạnh sắc nhưng khá gắt, dễ nổi hạt ở khán đài.
  * `Unsharp masking`: Nét hài hòa, nổi bật nếp áo và khuôn mặt cầu thủ.
* **Điểm nhấn vấn đáp**: Chủ động giải thích con số `89` và `74` là do khác biệt **Zero padding vs Reflect padding** ở 2 pixel viền ngoài, còn bên trong khớp hoàn toàn với OpenCV.

### Cell 25 (Markdown) & Cell 26 (Code) — Heatmap Kernel & Giải thích 1 pixel cụ thể
* **Input**: `mean_k`, `gauss_k`, `SHARPEN_KERNEL`, và vùng lân cận quanh pixel `(120, 120)` của `gray`.
* **Output**:
  * 3 đồ thị Heatmap (đỏ = trọng số dương, xanh = trọng số âm).
  * Console in ma trận patch $3\times 3$ tại `(120, 120)`, kernel Sharpen, và phép tính tường minh: `sum(patch * kernel) = 7.0` (từ giá trị gốc `40` bị kéo xuống `7` vì nó tối hơn các pixel xung quanh `47, 55, 48, 43` $\implies$ tăng tương phản cục bộ!).
* **Biểu đồ thể hiện điều gì**:
  * Heatmap Mean: Đỏ đồng đều (`0.04` ở cả 25 ô).
  * Heatmap Gaussian: Đỏ đậm ở tâm (`0.11`) và nhạt dần ra 4 góc (`0.01`) theo hình chuông 2D.
  * Heatmap Sharpen: Tâm đỏ rực (`+5`), 4 lân cận xanh đậm (`-1`), tổng bằng `1`.

### Cell 27 (Code) — Zoom vi mô, Profile 1D và Diff Map
* **Input**: `[gray, gauss_img, unsharp]` cho `zoom_and_profile`, và `(gray, gauss_img)` cho `diff_map`.
* **Output**:
  * Hình 1: Lưới $2 \times 3$ gồm ảnh crop $40\times 40$ pixel (hàng 1) và đồ thị giá trị pixel dọc dòng giữa `y=590` (hàng 2).
  * Hình 2: Bản đồ nhiệt sai khác tuyệt đối `|gray - gauss_img|`.
* **Biểu đồ thể hiện điều gì**:
  * **Zoom & Profile**: Đường tín hiệu của `Gaussian` được làm nhẵn, bo tròn các đỉnh nhọn (giảm tần số cao); ngược lại `Unsharp masking` có sườn dốc dựng đứng và đỉnh vọt cao hơn hẳn (overshoot/undershoot tại biên).
  * **Diff Map**: Vùng sáng rực màu vàng/đỏ tập trung dày đặc ở viền cầu thủ và khán đài, còn mặt sân phẳng gần như đen $\implies$ chứng minh Gaussian tác động mạnh nhất ở vùng có biên cạnh (tần số cao).

### Cell 28 (Markdown) — Tiểu kết Phần II
* **Lời dẫn**: Tóm tắt đánh đổi của lọc tuyến tính (làm mờ khử nhiễu thì mất cạnh; làm nét thì khuếch đại nhiễu) để dẫn sang Phần III.

---

## Phần III: Bài tập nâng cao — Edge Detection & Non-linear Filters (Cell 29 – Cell 40)

### Cell 29, 30 (Markdown) & Cell 31 (Code) — Phát hiện cạnh Sobel, Prewitt, Laplacian
* **Input**: `gray`.
* **Output**: 4 ảnh (Gốc, Sobel, Prewitt, Laplacian), lưu tại [`outputs/figures/6_edges.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/6_edges.png).
* **Biểu đồ thể hiện điều gì**:
  * `Sobel` và `Prewitt` (đạo hàm bậc 1): Làm nổi bật rõ đường viền cầu thủ, vạch sân và khán đài trên nền đen; Sobel mượt và ít nhiễu hạt hơn Prewitt một chút.
  * `Laplacian` (đạo hàm bậc 2): Rất nhạy với nhiễu cao tần, cho hình ảnh lấm tấm ở vùng khán đài và đường biên mảnh hơn nhưng dễ nhiễu.

### Cell 32 (Markdown) & Cell 33 (Code) — Trực quan hóa Kernel Sobel & Prewitt
* **Input**: `SOBEL_X`, `SOBEL_Y`, `PREWITT_X`.
* **Output**: 3 biểu đồ Heatmap kernel.
* **Biểu đồ thể hiện điều gì**: Thấy ngay bằng mắt sự khác biệt cốt lõi: cột bên trái màu xanh (`-1, -2, -1`), cột phải màu đỏ (`+1, +2, +1`), tổng trọng số bằng `0` (nên vùng phẳng cho kết quả `0` — màu đen). Trọng số `2` ở hàng giữa của Sobel đóng vai trò làm mịn nhẹ theo phương vuông góc với đạo hàm.

### Cell 34 (Markdown) & Cell 35 (Code) — Tự thiết kế Kernel (Custom Kernels)
* **Input**: `gray` và 4 kernel $3\times 3$: `Emboss`, `Cạnh ngang`, `Cạnh dọc`, `Outline (8-neighbor)`.
* **Output**: 4 ảnh kết quả, lưu tại [`outputs/figures/7_custom_kernels.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/7_custom_kernels.png).
* **Biểu đồ thể hiện điều gì**:
  * `Emboss` (cộng thêm offset `128`): Tạo hiệu ứng chạm nổi 3D trên nền xám trung tính.
  * `Cạnh ngang`: Chỉ bắt các đường nằm ngang (vạch biên sân, vai áo).
  * `Cạnh dọc`: Chỉ bắt các đường thẳng đứng (cơ thể cầu thủ, cột dọc).
  * `Outline`: Bắt mọi hướng viền với cường độ rất mạnh (tâm `+8`, 8 láng giềng `-1`).

### Cell 36 (Markdown) & Cell 37 (Code) — So sánh lọc tuyến tính vs phi tuyến trên nhiễu muối tiêu
* **Input**: Ảnh `noisy` tạo bằng `add_salt_pepper(gray, amount=0.05)` (5% pixel dính nhiễu 0/255). Áp dụng 4 bộ lọc: Mean 5×5, Gaussian 5×5, Median 5×5, Bilateral (9, 75, 75).
* **Output**:
  * Console in bảng PSNR: Baseline `18.04 dB`, Mean `27.28 dB`, Gaussian `27.52 dB`, **Median `30.38 dB`**, Bilateral `22.42 dB`.
  * Lưới 5 ảnh kèm PSNR, lưu tại [`outputs/figures/8_compare_filters.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/8_compare_filters.png).
* **Biểu đồ thể hiện điều gì**:
  * `Mean` và `Gaussian`: Các chấm trắng/đen bị nhòe loang ra, ảnh mờ đục.
  * `Bilateral`: Vẫn còn lấm tấm hạt muối tiêu rõ rệt (PSNR chỉ `22.42 dB`).
  * `Median 5x5`: Sạch bong nhiễu muối tiêu, giữ nét rõ ràng nhất (`30.38 dB`).

### Cell 38 (Markdown) & Cell 39 (Code) — Diff Map & Zoom Profile cho khử nhiễu
* **Input**: `noisy` đối chiếu với `Median 5x5`, `Gaussian 5x5`, `Bilateral`, `gray`.
* **Output**: 2 bản đồ `diff_map` và 1 lưới `zoom_and_profile` 4 cột.
* **Biểu đồ thể hiện điều gì**:
  * **Diff Map của Median**: Nền tối đen, chỉ sáng rực đúng tại các chấm li ti nơi có nhiễu muối tiêu $\implies$ Median chỉ "chữa đúng chỗ bị bệnh", không làm hỏng pixel sạch.
  * **Diff Map của Gaussian**: Sáng loang lổ khắp toàn bộ ảnh $\implies$ làm mờ cả những vùng không bị nhiễu.
  * **Zoom & Profile**: Đường tín hiệu của ảnh `Nhiễu` có các gai nhọn dựng đứng chạm trần `255` và chạm đáy `0`. `Median` chặt đứt hoàn toàn các gai này và khôi phục đường cong sát với ảnh `Gốc`, trong khi `Bilateral` vẫn để sót nhiều gai nhọn.

### Cell 40 (Markdown) — Tiểu kết & Câu hỏi vấn đáp Phần III
* **Lời dẫn**: Chốt bản chất phi tuyến của Median (sắp xếp lấy trung vị, không viết được dưới dạng tổng tuyến tính) và chuyển sang thuật toán trọng tâm nhất: Canny.

---

## Phần IV: Canny Edge Detector (Cell 41 – Cell 55)

### Cell 41 (Markdown) — Lý thuyết Canny & Bảng so sánh
* **Nội dung trình bày**: Trình bày trôi chảy 5 bước (Gaussian $\to$ Gradient $\to$ NMS $\to$ Double Threshold $\to$ Hysteresis), bảng so sánh Sobel vs Laplacian vs Canny, vai trò của $\sigma, T_{\text{low}}, T_{\text{high}}$ (tỉ lệ vàng $2:1$ đến $3:1$).

### Cell 42 (Markdown) & Cell 43 (Code) — Canny bằng OpenCV vs scikit-image
* **Input**: `gray`, `cv2.Canny(100, 200)`, `skimage.feature.canny(sigma=1.0, low=100, high=200)`.
* **Output**: 4 ảnh (Gốc, Sobel, `cv2.Canny`, `skimage canny`), lưu tại [`outputs/figures/9_canny_libs.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/9_canny_libs.png).
* **Biểu đồ thể hiện điều gì**: So với `Sobel` có đường biên dày, nhòe và mang thang độ xám, `Canny` cho ảnh nhị phân với đường biên **mỏng đúng 1 pixel và sắc nét**. `cv2.Canny` bắt nhiều cạnh hơn (`4.49%`) so với `skimage` (`0.73%`) ở cùng cặp số `100/200` do khác biệt chuẩn hóa thang đo gradient giữa hai thư viện.

### Cell 44 (Markdown) & Cell 45 (Code) — Trực quan hóa Canny từng bước (`canny_steps`)
* **Input**: `gray`, `sigma=1.4`, `low=30`, `high=80`.
* **Output**: Lưới $2 \times 3$ minh họa đầy đủ 6 trạng thái trung gian.
* **Biểu đồ thể hiện điều gì**:
  1. `Gaussian blur`: Ảnh được làm mịn để triệt nhiễu.
  2. `Gradient magnitude`: Bản đồ cường độ cạnh (vẫn dày giống Sobel).
  3. `Hướng gradient (HSV)`: Màu sắc mã hóa góc $\theta \in [0^\circ, 180^\circ)$ vuông góc với biên.
  4. `Non-maximum suppression`: Các đường biên lập tức mảnh xuống còn đúng 1 pixel.
  5. `Double threshold`: Hiển thị **trắng = strong edge** ($\ge 80$), **đỏ = weak edge** ($30 \le \cdot < 80$).
  6. `Hysteresis -> kết quả`: Các đoạn đỏ nối liền với đoạn trắng được giữ lại thành cạnh hoàn chỉnh; các chấm đỏ đứng cô lập bị xóa sổ hoàn toàn.

### Cell 46 (Markdown) & Cell 47 (Code) — Khảo sát tham số $\sigma$ và cặp ngưỡng `(low, high)`
* **Input**:
  * Thí nghiệm 1: `sigmas = [0.5, 1.0, 2.0, 3.0]` với `canny_skimage(low=50, high=150)`.
  * Thí nghiệm 2: `pairs = [(30, 90), (50, 150), (100, 200), (150, 250)]` với `canny_cv2`.
* **Output**:
  * 2 lưới 4 ảnh kèm số liệu `density`, lưu tại [`outputs/figures/10_sigma.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/10_sigma.png) và [`outputs/figures/11_thresholds.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/11_thresholds.png).
* **Biểu đồ thể hiện điều gì**:
  * **Ảnh 10 (`sigma`)**: Khi $\sigma$ tăng từ `0.5` $\to$ `3.0`, mật độ cạnh giảm liên tục từ `5.37%` $\to$ `1.62%` $\to$ `0.47%` $\to$ `0.19%` (giảm ~28 lần). $\sigma$ lớn lọc sạch khán đài nhưng làm mất chi tiết nhỏ và có thể làm lệch vị trí cạnh.
  * **Ảnh 11 (`thresholds`)**: Khi ngưỡng tăng từ `(30, 90)` $\to$ `(150, 250)`, mật độ cạnh giảm từ `19.91%` $\to$ `9.94%` $\to$ `4.49%` $\to$ `2.34%`. Ngưỡng thấp quá tạo "rác" ở nền; ngưỡng cao quá làm đứt các cạnh mờ.

### Cell 48 (Markdown), Cell 49 (Code) & Cell 50 (Markdown) — Canny trên 3 tình huống ảnh khó
* **Input**: 3 ảnh thử thách: (1) Ảnh nhiễu muối tiêu 5%; (2) Ảnh tương phản thấp ($\times 0.3 + 90$); (3) Ảnh nhiều chi tiết (`coins`). Mỗi ảnh chạy qua `Canny mặc định (100, 200)` và `Auto-Canny + Gaussian`.
* **Output**: Lưới $3 \times 3$, lưu tại [`outputs/figures/12_canny_cases.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/12_canny_cases.png).
* **Biểu đồ thể hiện điều gì**:
  * **Hàng 1 (Nhiễu nhiều)**: Canny mặc định biến toàn bộ hạt nhiễu thành mạng nhện cạnh giả; làm mờ Gaussian trước giúp giảm mạnh cạnh giả (tốt hơn nữa nếu dùng Median trước).
  * **Hàng 2 (Tương phản thấp)**: Canny mặc định `(100, 200)` gần như **đen kịt** (bỏ sót hầu hết biên do gradient nhỏ); `Auto-Canny` tự tính ngưỡng theo median nên khôi phục lại được hình dáng chủ thể!
  * **Hàng 3 (Nhiều chi tiết — coins)**: `Auto-Canny + Gaussian` giữ trọn viền tròn của các đồng xu trong khi lược bỏ bớt hoa văn nhiễu bên trong.

### Cell 51 (Markdown) & Cell 52 (Code) — Ứng dụng 1: Canny + Morphology + Contours
* **Input**: Ảnh `skimage.data.coins()`, làm mờ Gaussian `(5, 5), 1.4`, Canny `(60, 140)`, phép đóng hình thái `MORPH_CLOSE` kernel $5\times 5$, lọc diện tích `area > 500`.
* **Output**:
  * Console: `Số đối tượng tìm được: 24`.
  * Lưới 3 ảnh (Gốc, Canny + closing, Contours vẽ viền xanh lá), lưu tại [`outputs/figures/13_canny_contours.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/13_canny_contours.png).
* **Biểu đồ thể hiện điều gì**: Cho thấy vai trò thiết yếu của hậu xử lý: `MORPH_CLOSE` nối kín các khe hở nhỏ trên viền Canny thành đường khép kín, giúp `cv2.findContours` đếm chính xác **24/24 đồng xu** không sót, không thừa.

### Cell 53 (Code) — Ứng dụng 2: Nhận dạng hình dạng với Hough Circle Transform
* **Input**: Ảnh `coins` đã làm mờ Gaussian `(9, 9), 2`; `cv2.HoughCircles` với `param1=150` (chính là `high_threshold` của Canny chạy bên trong Hough), `param2=30`, `minRadius=15, maxRadius=50`.
* **Output**:
  * Console: `Số đường tròn phát hiện: 24`.
  * Ảnh hiển thị 24 vòng tròn đỏ ôm sát từng đồng xu.
* **Biểu đồ thể hiện điều gì**: Chứng minh Canny là bước nền tảng trực tiếp bên trong các thuật toán nhận dạng hình học cổ điển, đạt độ chính xác **24/24** đồng bộ với phương pháp Contours ở Cell 52.

### Cell 54 (Markdown) & Cell 55 (Code) — Mở rộng: Canny cho ảnh màu (`canny_color`)
* **Input**: Ảnh màu BGR `img` (`bruno.jpg`), ngưỡng `(100, 200)`.
* **Output**: 4 ảnh (Ảnh màu, Grayscale, Canny từng kênh gộp OR, Canny trên grayscale), lưu tại [`outputs/figures/14_canny_color.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/14_canny_color.png).
* **Biểu đồ thể hiện điều gì**: Canny trên từng kênh màu rồi gộp (`np.maximum.reduce`) đạt mật độ cạnh **`6.42%`** so với **`4.49%`** của Grayscale Canny (**nhiều hơn +43% thông tin biên**). Các đường biên giữa áo đấu đỏ, mặt cỏ xanh và chi tiết logo/quảng cáo hiện lên đầy đủ hơn hẳn vì không bị mất thông tin tương phản màu khi chuyển xám.

---

## Phần V: Kết luận (Cell 56)

### Cell 56 (Markdown) — Tổng kết & Hướng phát triển
* **Lời dẫn kết thúc**: Tóm gọn lại 4 thông điệp cốt lõi (Point $\to$ Linear $\to$ Non-linear $\to$ Canny), thừa nhận thẳng thắn 3 hạn chế (ngưỡng thủ công, thiếu ground-truth định lượng F1-score, giới hạn ở đặc trưng mức thấp) và đề xuất hướng phát triển (CLAHE, thích nghi tham số, Deep Learning edge detection như HED/DexiNed).

---

# PHẦN C: BỘ CÂU HỎI VẤN ĐÁP NHANH (CHỐNG BỊ HỎI VẶN)

| Câu hỏi giảng viên hay hỏi | Cách trả lời ngắn gọn, trúng bản chất |
| :--- | :--- |
| **1. Vì sao Cell 24 sai khác giữa `convolve` tự cài và OpenCV là 89?** | Do khác biệt **padding ở 2 pixel viền ngoài** (`convolve` dùng Zero padding, OpenCV dùng `BORDER_REFLECT_101`). Phần lõi ảnh `[2:-2, 2:-2]` sai khác tối đa chỉ là **1** (do làm tròn `uint8`). |
| **2. Vì sao Bilateral có PSNR (`22.42 dB`) thấp hơn cả Mean (`27.28 dB`) ở Cell 37?** | Vì hạt nhiễu muối tiêu có độ chênh cường độ rất lớn (0 hoặc 255) nên hàm Gauss miền cường độ của Bilateral gán trọng số $\approx 0$ — **nhầm hạt nhiễu là cạnh** và giữ nguyên nó. Bilateral chỉ hợp nhiễu Gaussian nhẹ; nhiễu muối tiêu phải dùng **Median** (`30.38 dB`). |
| **3. Tại sao tổng kernel làm mờ phải bằng 1, còn kernel phát hiện cạnh bằng 0?** | Tổng = 1 để bảo toàn độ sáng trung bình ở vùng phẳng. Tổng = 0 để tại vùng đồng màu (không có cạnh), kết quả tích chập triệt tiêu về `0` (nền đen). |
| **4. Trong `canny_steps` (Cell 45), vì sao không dùng 1 ngưỡng mà phải dùng 2 ngưỡng?** | 1 ngưỡng cao sẽ làm đứt cạnh mờ; 1 ngưỡng thấp sẽ dính nhiều nhiễu. Dùng 2 ngưỡng (Hysteresis) giúp lấy **strong edge** làm neo và chỉ nối thêm **weak edge** liên thông với nó $\implies$ cạnh vừa liền mạch vừa sạch nhiễu. |
| **5. Tại sao Cell 52 phải có bước `MORPH_CLOSE` sau Canny trước khi `findContours`?** | Canny có thể bị hở 1–2 pixel trên viền đồng xu do vùng ánh sáng yếu. `MORPH_CLOSE` (giãn rồi co) giúp hàn kín khe hở đó để tạo thành đường bao khép kín, từ đó đếm chuẩn **24/24** đồng xu. |
| **6. Vì sao `canny_color` (Cell 55) bắt được nhiều cạnh hơn (+43%) so với Grayscale?** | Công thức chuyển xám $Y = 0.299R + 0.587G + 0.114B$ có thể biến hai màu hoàn toàn khác nhau (vd: đỏ và xanh lá) thành cùng một mức xám $Y$, làm biến mất đường biên. Chạy Canny trên từng kênh rồi gộp OR bảo toàn được các biên chuyển màu này. |
