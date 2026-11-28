# Bài thực hành Chương 2: Xử lý ảnh số (Image Processing Lab)

Dự án thực hành chuyên sâu về các kỹ thuật xử lý ảnh trong miền không gian (Spatial Domain) và thuật toán phát hiện biên cạnh Canny (Canny Edge Detector), phục vụ báo cáo và vấn đáp học phần **Thị giác máy tính / Xử lý ảnh số (Computer Vision / Digital Image Processing)**.

Toàn bộ kết quả thực nghiệm và trực quan hóa tương tác được tích hợp trong notebook:  
👉 [**`notebooks/final_presentation.ipynb`**](file:///d:/computerevisionincholl/lap2/notebooks/final_presentation.ipynb)

---

## 📑 Mục lục
1. [Cấu trúc dự án](#-cấu-trúc-dự-án)
2. [Phạm vi nội dung & Kỹ thuật triển khai](#-phạm-vi-nội-dung--kỹ-thuật-triển-khai)
3. [Hướng dẫn cài đặt & Chạy thực nghiệm](#-hướng-dẫn-cài-đặt--chạy-thực-nghiệm)
4. [Hệ thống tài liệu chi tiết (Docs)](#-hệ-thống-tài-liệu-chi-tiết-docs)
5. [Quy ước kỹ thuật & Lưu ý quan trọng](#-quy-ước-kỹ-thuật--lưu-ý-quan-trọng)
6. [Tóm tắt câu hỏi vấn đáp trọng tâm](#-tóm-tắt-câu-hỏi-vấn-đáp-trọng-tâm)

---

## 📁 Cấu trúc dự án

```text
lap2/
├── README.md                      # Giới thiệu tổng quan dự án & hướng dẫn chạy
├── CLAUDE.md                      # Bộ quy chuẩn thiết kế, coding conventions & mục tiêu vấn đáp
├── requirements.txt               # Các thư viện phụ thuộc (numpy, opencv, skimage, matplotlib...)
├── data/
│   └── images/                    # Thư mục ảnh đầu vào (bruno.jpg, ảnh chụp kiểm thử...)
├── docs/                          # Hệ thống tài liệu kỹ thuật chi tiết từng module
│   ├── README.md                  # Mục lục và kiến trúc luồng dữ liệu của docs
│   ├── point_operations.md        # Tài liệu toán tử điểm ảnh
│   ├── linear_filters.md          # Tài liệu lọc tuyến tính và tích chập
│   ├── advanced.md                # Tài liệu phát hiện biên đạo hàm & lọc phi tuyến
│   ├── canny_experiments.md       # Tài liệu nghiên cứu chuyên sâu Canny
│   └── utils.md                   # Tài liệu các công cụ tiện ích trực quan hóa
├── notebooks/
│   └── final_presentation.ipynb   # NOTEBOOK BÁO CÁO CHÍNH — dùng để thuyết trình & vấn đáp
├── outputs/
│   └── figures/                   # Hình ảnh kết quả trích xuất tự động từ thực nghiệm
└── src/                           # Mã nguồn tái sử dụng của các module
    ├── __init__.py
    ├── point_operations.py        # Brightness, contrast, negative, threshold
    ├── linear_filters.py          # Convolve 2D, mean filter, gaussian filter, unsharp mask
    ├── advanced.py                # Sobel, Prewitt, Laplacian, median, bilateral, PSNR
    ├── canny_experiments.py       # Canny OpenCV/skimage, auto-canny, color canny, video
    └── utils.py                   # Load ảnh UTF-8 Windows, hiển thị lưới, histogram, canny steps...
```

---

## 🔬 Phạm vi nội dung & Kỹ thuật triển khai

Dự án bao gồm 4 phần chính, ưu tiên **tự cài đặt bằng thuật toán nền tảng (NumPy)** để hiểu bản chất trước khi đối chiếu với các thư viện chuẩn (`OpenCV`, `scikit-image`):

### 1. Toán tử điểm ảnh (Point Operations)
* **Brightness**: $g(x, y) = f(x, y) + \beta$ (dịch chuyển phân bố Histogram, chống tràn số với `int16` $\to$ `clip` $\to$ `uint8`).
* **Contrast**: $g(x, y) = \alpha \cdot f(x, y)$ (co giãn dải động của Histogram).
* **Negative (Âm bản)**: $g(x, y) = 255 - f(x, y)$ (nghịch đảo mức xám).
* **Global Thresholding**: Phân đoạn nhị phân với ngưỡng cố định $t$.

### 2. Lọc tuyến tính không gian (Linear Filtering)
* **Tự cài đặt tích chập 2D (`convolve`)**: Lật kernel 180 độ, đệm biên Zero-padding, quét trượt và cộng dồn vector hóa qua NumPy.
* **Bộ lọc làm mờ**: Mean filter (Box blur) và Gaussian filter chuẩn hóa 2D.
* **Kernel làm nét & Unsharp Masking**: Tăng cường thành phần tần số cao $g = f + \text{amount} \cdot (f - f_{\text{blur}})$.

### 3. Nâng cao & Lọc phi tuyến (Advanced & Non-linear Filters)
* **Toán tử phát hiện biên Gradient**: Sobel (có làm mịn Gauss tích hợp), Prewitt, và đạo hàm bậc hai vô hướng Laplacian.
* **Lọc phi tuyến khử nhiễu**:
  * **Median filter (Bộ lọc trung vị)**: Khử triệt để nhiễu muối tiêu (Salt-and-Pepper) mà không làm nhòe cạnh.
  * **Bilateral filter (Bộ lọc song phương)**: Kết hợp trọng số không gian và trọng số tương đồng mức xám để làm mịn nhưng bảo tồn biên cạnh.
* **Đo lường định lượng**: Giả lập nhiễu ngẫu nhiên và đo chỉ số **PSNR (Peak Signal-to-Noise Ratio)**.

### 4. Chuyên sâu Canny Edge Detector
* **Mổ xẻ 4 bước cốt lõi**:
  1. Gaussian Smoothing (Làm mịn khử nhiễu).
  2. Gradient & Hướng biến thiên (Sobel $G_x, G_y$).
  3. Non-Maximum Suppression (Làm mảnh biên về đúng 1 pixel).
  4. Hysteresis Thresholding (Ngưỡng kép kết hợp theo dõi thành phần liên thông 8 điểm).
* **Mở rộng**:
  * **Auto Canny**: Tự động ước lượng ngưỡng tối ưu dựa trên giá trị trung vị (`median`).
  * **Color Canny**: Xử lý độc lập trên 3 kênh RGB rồi hợp nhất (OR logic), tránh mất cạnh khi chuyển sang grayscale.
  * **Canny Video**: Phát hiện biên theo thời gian thực trên luồng video.

---

## 🚀 Hướng dẫn cài đặt & Chạy thực nghiệm

### 1. Yêu cầu hệ thống
* Hệ điều hành: Windows, macOS hoặc Linux.
* Phiên bản Python: **Python 3.10+** (đã kiểm thử ổn định trên Python 3.11/3.13).

### 2. Thiết lập môi trường ảo & Cài đặt gói

#### Trên Windows (PowerShell / Command Prompt):
```powershell
# Tạo môi trường ảo
python -m venv .venv

# Kích hoạt môi trường ảo
.venv\Scripts\activate

# Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

#### Trên Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Chuẩn bị ảnh thử nghiệm
* Đặt các ảnh cần kiểm thử vào thư mục [`data/images/`](file:///d:/computerevisionincholl/lap2/data/images).
* Thư viện [`src/utils.py`](file:///d:/computerevisionincholl/lap2/src/utils.py) sẽ tự động nạp ảnh đầu tiên tìm thấy. Nếu thư mục rỗng, hệ thống sẽ tự động fallback sang ảnh mẫu chuẩn `astronaut` từ thư viện `skikit-image`.

### 4. Chạy Notebook thuyết trình vấn đáp
Khởi động Jupyter Notebook:
```bash
jupyter notebook notebooks/final_presentation.ipynb
```
> [!TIP]
> Trước khi vấn đáp hoặc nộp bài, hãy chọn trên thanh menu của Jupyter:  
> **Kernel $\to$ Restart & Run All**  
> để đảm bảo toàn bộ mã nguồn, biểu đồ và kết luận chạy thông suốt từ đầu đến cuối không xảy ra lỗi.

---

## 📚 Hệ thống tài liệu chi tiết (Docs)

Để hiểu sâu thuật toán và cơ chế cài đặt, hãy tham khảo tài liệu chi tiết của từng module trong thư mục [`docs/`](file:///d:/computerevisionincholl/lap2/docs):

* [📘 **`docs/README.md`**](file:///d:/computerevisionincholl/lap2/docs/README.md): Tổng quan kiến trúc hệ thống tài liệu và biểu đồ luồng dữ liệu.
* [📗 **`docs/point_operations.md`**](file:///d:/computerevisionincholl/lap2/docs/point_operations.md): Tài liệu về toán tử điểm ảnh, công thức, histogram và hiện tượng tràn số.
* [📙 **`docs/linear_filters.md`**](file:///d:/computerevisionincholl/lap2/docs/linear_filters.md): Tích chập 2D, các bộ lọc không gian tuyến tính và kỹ thuật làm nét ảnh.
* [📕 **`docs/advanced.md`**](file:///d:/computerevisionincholl/lap2/docs/advanced.md): Toán tử Sobel, Prewitt, Laplacian, bộ lọc Median, Bilateral và công thức PSNR.
* [📓 **`docs/canny_experiments.md`**](file:///d:/computerevisionincholl/lap2/docs/canny_experiments.md): Lý thuyết 4 bước Canny, Auto Canny, Canny ảnh màu và Canny video.
* [📔 **`docs/utils.md`**](file:///d:/computerevisionincholl/lap2/docs/utils.md): Tiện ích đọc ảnh Unicode Windows, heatmap kernel, hiển thị ảnh và phân rã 6 bước Canny.

---

## ⚙️ Quy ước kỹ thuật & Lưu ý quan trọng

1. **Chuẩn hóa kiểu dữ liệu ảnh**:
   * Tất cả các hàm nhận và trả về ảnh dưới dạng `np.ndarray` với kiểu dữ liệu `np.uint8` trong phạm vi $[0, 255]$.
   * Khi thực hiện phép cộng, trừ hoặc nhân mức xám, **luôn luôn ép kiểu trung gian sang `int16` hoặc `float32`** rồi mới áp dụng `np.clip(..., 0, 255).astype(np.uint8)` để triệt tiêu lỗi tràn số (overflow/underflow).
2. **Không gian màu (Color Space)**:
   * Thư viện OpenCV mặc định đọc ảnh theo thứ tự kênh màu **BGR**.
   * Khi hiển thị bằng Matplotlib, hàm [`utils.show()`](file:///d:/computerevisionincholl/lap2/src/utils.py#L41) sẽ tự động hoán đổi về kênh chuẩn **RGB** để màu sắc không bị đảo lộn.
3. **Độ tương thích Windows & Unicode**:
   * Sử dụng `np.fromfile()` kết hợp `cv2.imdecode()` trong [`load_image()`](file:///d:/computerevisionincholl/lap2/src/utils.py#L11) để khắc phục lỗi không đọc được ảnh khi đường dẫn chứa khoảng trắng hoặc ký tự tiếng Việt có dấu.
   * Tất cả đường dẫn file được quản lý thống nhất qua thư viện `pathlib.Path`.

---

## 💡 Tóm tắt câu hỏi vấn đáp trọng tâm

> [!NOTE]
> Dưới đây là các câu hỏi giảng viên thường đặt ra khi chấm vấn đáp bài thực hành:

<details>
<summary><b>1. Tại sao phải lật kernel 180 độ trong phép tích chập (Convolution)?</b></summary>
<br>
Trong toán học, phép tích chập yêu cầu lật đối xứng kernel qua cả trục hoành và trục tung để bảo toàn tính chất kết hợp: \((f * g) * h = f * (g * h)\). Nếu không lật kernel, phép toán thực chất là tương quan chéo (Cross-Correlation). Với các kernel đối xứng tâm (như Gaussian, Mean), tích chập và tương quan chéo cho ra kết quả trùng nhau.
</details>

<details>
<summary><b>2. Tại sao Median Filter khử nhiễu muối tiêu tốt hơn hẳn Mean/Gaussian Filter?</b></summary>
<br>
Nhiễu muối tiêu là các điểm ảnh ngoại lai cực đoan (0 hoặc 255). Bộ lọc tuyến tính (Mean/Gauss) tính trung bình cộng, khiến giá trị 0 hoặc 255 kéo lệch kết quả của các pixel bình thường lân cận, làm vết nhiễu bị loang rộng. Trong khi đó, Median Filter sắp xếp các giá trị và chọn phần tử đứng giữa, do đó giá trị cực đoan 0 và 255 luôn bị đẩy ra hai rìa phân vị và bị loại bỏ hoàn toàn.
</details>

<details>
<summary><b>3. Vai trò của 2 ngưỡng (Hysteresis Thresholding) trong Canny là gì?</b></summary>
<br>
Nếu chỉ dùng 1 ngưỡng: đặt cao thì biên bị đứt khúc, đặt thấp thì dính nhiều nhiễu. Hysteresis giải quyết bằng cách dùng 2 ngưỡng: ngưỡng cao lọc lấy các cạnh mạnh chắc chắn là biên (hạt giống), ngưỡng thấp dùng để theo dõi và kết nối các đoạn biên yếu có liên thông với cạnh mạnh. Nhờ đó, đường biên vừa liên tục vừa sạch nhiễu.
</details>

<details>
<summary><b>4. Tại sao cần chạy Canny trên từng kênh của ảnh màu thay vì chỉ chuyển xám?</b></summary>
<br>
Khi chuyển ảnh màu RGB sang Grayscale (\(Y = 0.299R + 0.587G + 0.114B\)), hai vùng có màu sắc tương phản cao (ví dụ: đỏ tươi và xanh lá cây) có thể có cùng mức độ sáng \(Y\). Nếu chỉ áp dụng Canny trên ảnh xám, đường biên ranh giới giữa hai màu này sẽ bị biến mất. Canny trên từng kênh màu rồi gộp (OR logic) sẽ bảo toàn toàn bộ các đường biên này.
</details>

---

## 👥 Tác giả
* Bài thực hành môn học **Xử lý ảnh / Thị giác máy tính (Computer Vision)**.
* Ngôn ngữ: Python 3.10+ | Môi trường: VS Code, Jupyter Notebook.
