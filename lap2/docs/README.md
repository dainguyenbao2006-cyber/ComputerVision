# Hệ thống Tài liệu Kỹ thuật — Thư viện Mã nguồn `src/`

---

## 1. Purpose (Mục đích)
Tài liệu này đóng vai trò là **cẩm nang định hướng và mục lục tổng thể** cho toàn bộ hệ thống tài liệu trong thư mục [`docs/`](file:///d:/computerevisionincholl/lap2/docs), hỗ trợ sinh viên và kỹ sư nghiên cứu học phần **Thị giác máy tính / Xử lý ảnh số (Computer Vision / Digital Image Processing)**.

Hệ thống tài liệu được thiết kế đồng nhất theo cấu trúc 5 phần chuẩn:
1. **Purpose**: Nêu rõ bài toán và mục tiêu kỹ thuật cần giải quyết.
2. **Input**: Chi tiết các tham số, định dạng mảng dữ liệu ảnh và kiểu dữ liệu.
3. **Output**: Định nghĩa giá trị trả về trong bộ nhớ và đường dẫn lưu trữ các tệp đồ thị/hình ảnh trên đĩa.
4. **Success_valuable**: Đưa ra tiêu chuẩn đánh giá định tính và định lượng (không tràn số, PSNR cao, mật độ cạnh, độ sắc nét).
5. **How to do**: Hướng dẫn chi tiết cơ chế toán học, thuật toán cài đặt và mã nguồn Python mẫu sẵn sàng thực thi.

---

## 2. Input (Đầu vào)

Toàn bộ các module trong hệ thống tiếp nhận các dạng đầu vào chuẩn hóa sau:

1. **Dữ liệu hình ảnh**:
   * Định dạng tệp: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.
   * Vị trí lưu trữ: Thư mục [`data/images/`](file:///d:/computerevisionincholl/lap2/data/images) (được nạp tự động qua [`utils.load_image()`](file:///d:/computerevisionincholl/lap2/src/utils.py#L11)).
   * Định dạng mảng: `numpy.ndarray` kiểu dữ liệu `uint8` nằm trong khoảng $[0, 255]$:
     * Ảnh mức xám 2 chiều $(H, W)$.
     * Ảnh màu 3 chiều $(H, W, 3)$ chuẩn kênh màu BGR của OpenCV.
2. **Các ma trận Kernel lọc không gian**:
   * Ma trận 2D số thực `np.float32` kích thước lẻ $(3 \times 3, 5 \times 5)$.
3. **Hệ số tham số thực nghiệm**:
   * $\beta \in [-255, 255]$ (độ sáng), $\alpha > 0$ (độ tương phản), $t \in [0, 255]$ (ngưỡng nhị phân).
   * $\sigma$ (độ lệch chuẩn Gauss), `low`, `high` (cặp ngưỡng Hysteresis của Canny).

---

## 3. Output

### 3.1. Danh mục các tài liệu thành phần trong `docs/`
Mỗi module mã nguồn trong `src/` có một file tài liệu tương ứng:

| Module | File Tài liệu | Nội dung chính |
| :--- | :--- | :--- |
| **`point_operations.py`** | [📖 `point_operations.md`](file:///d:/computerevisionincholl/lap2/docs/point_operations.md) | Toán tử điểm ảnh: Brightness, Contrast, Negative, Thresholding và phân tích Histogram. |
| **`linear_filters.py`** | [📖 `linear_filters.md`](file:///d:/computerevisionincholl/lap2/docs/linear_filters.md) | Tích chập 2D tự cài đặt (`convolve`), Mean filter, Gaussian filter, Sharpening và Unsharp Masking. |
| **`advanced.py`** | [📖 `advanced.md`](file:///d:/computerevisionincholl/lap2/docs/advanced.md) | Phát hiện biên Gradient (Sobel, Prewitt, Laplacian), lọc phi tuyến (Median, Bilateral), đo lường PSNR. |
| **`canny_experiments.py`** | [📖 `canny_experiments.md`](file:///d:/computerevisionincholl/lap2/docs/canny_experiments.md) | Nghiên cứu 4 bước Canny, Auto Canny theo median, Canny ảnh màu đa kênh, mật độ cạnh và Canny video. |
| **`utils.py`** | [📖 `utils.md`](file:///d:/computerevisionincholl/lap2/docs/utils.md) | Đọc ảnh Unicode Windows, hiển thị lưới ảnh BGR $\to$ RGB, bản đồ sai khác nhiệt, phóng to pixel, heatmap kernel. |
| **`final_presentation.ipynb`** | [🎤 `presentation_guide.md`](file:///d:/computerevisionincholl/lap2/docs/presentation_guide.md) | Kịch bản thuyết trình chuẩn logic 6 bước, bảng số liệu thực tế và phân tích Input/Output/Biểu đồ cho từng cell (Cell 0 $\to$ 56). |

### 3.2. Vị trí lưu trữ các tệp kết quả thực nghiệm
Tất cả các hình ảnh kết xuất từ thực nghiệm được lưu tự động tại thư mục:  
📁 [**`outputs/figures/`**](file:///d:/computerevisionincholl/lap2/outputs/figures)

* `1_brightness.png`: Đối sánh tăng/giảm độ sáng.
* `2_contrast.png`: Đối sánh tăng/giảm tương phản.
* `3_negative.png`: Ảnh âm bản.
* `4_threshold.png`: Nhị phân hóa đa ngưỡng và Otsu.
* `5_linear.png`: Tổng hợp các bộ lọc tuyến tính và làm nét.
* `6_edges.png`: Tổng hợp các toán tử phát hiện biên đạo hàm.
* `7_custom_kernels.png`: Các kernel hiệu ứng dập nổi và tùy biến.
* `8_compare_filters.png`: Bảng so sánh khử nhiễu muối tiêu và chỉ số PSNR.
* `9_canny_libs.png`: So sánh thư viện OpenCV vs skimage.
* `10_sigma.png`: Khảo sát ảnh hưởng của tham số $\sigma$.
* `11_thresholds.png`: Khảo sát các cặp ngưỡng Hysteresis.
* `12_canny_cases.png`: Thử nghiệm Canny trên các tình huống khó.
* `13_canny_contours.png`: Kết hợp Canny với trích xuất đường bao (Contours).
* `14_canny_color.png`: Canny đa kênh ảnh màu.
* `outputs/canny_video.mp4`: Kết quả phát hiện biên video.

---

## 4. Success_valuable

Toàn bộ hệ thống bài tập thực hành đạt kết quả tối ưu khi thỏa mãn các tiêu chuẩn:

1. **Về mặt kỹ thuật lập trình**:
   * Mã nguồn chạy mượt mà từ đầu đến cuối không phát sinh lỗi ngoại lệ (exception) hay cảnh báo kiểu dữ liệu.
   * Không xảy ra hiện tượng tràn số ở mức pixel (nhờ ép kiểu trung gian và dùng `np.clip`).
   * Tương thích tuyệt đối trên Windows khi đường dẫn chứa ký tự tiếng Việt có dấu.
2. **Về mặt chất lượng xử lý ảnh**:
   * Lọc làm mịn bảo toàn độ sáng trung bình (tổng trọng số kernel $= 1.0$).
   * Lọc trung vị (Median Filter) khử sạch 100% hạt nhiễu muối tiêu với chỉ số $\text{PSNR} > 30\text{ dB}$.
   * Thuật toán Canny tạo ra các đường biên mảnh đúng 1 pixel, liền mạch và không bị nhiễu hạt.
3. **Về mặt trình bày báo cáo / vấn đáp**:
   * Notebook [`notebooks/final_presentation.ipynb`](file:///d:/computerevisionincholl/lap2/notebooks/final_presentation.ipynb) chạy hoàn tất ở trạng thái *Kernel $\to$ Restart & Run All*.
   * Toàn bộ 14 hình ảnh kết quả trong `outputs/figures/` được sinh ra đầy đủ với độ nét cao.

---

## 5. How to do (Cách thực hiện & Hướng dẫn sử dụng)

```mermaid
graph TD
    Data["data/images/"] --> Utils["src/utils.py"]
    Utils --> Point["src/point_operations.py"]
    Utils --> Linear["src/linear_filters.py"]
    Linear --> Adv["src/advanced.py"]
    Linear --> Canny["src/canny_experiments.py"]
    
    Point --> Notebook["notebooks/final_presentation.ipynb"]
    Linear --> Notebook
    Adv --> Notebook
    Canny --> Notebook
    Utils --> Notebook
    
    Notebook --> Outputs["outputs/figures/"]
```

### Kịch bản thực thi toàn diện:
1. **Bước 1**: Đọc tài liệu tương ứng trong thư mục `docs/` để nắm chắc công thức lý thuyết và câu hỏi vấn đáp trọng tâm.
2. **Bước 2**: Kích hoạt môi trường ảo Python và cài đặt các gói phụ thuộc:
   ```bash
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **Bước 3**: Khởi chạy notebook để thực thi và quan sát kết quả:
   ```bash
   jupyter notebook notebooks/final_presentation.ipynb
   ```
4. **Bước 4**: Kiểm tra các tệp hình ảnh xuất ra tại `outputs/figures/` để sử dụng cho việc thuyết trình và kẹp vào báo cáo cuối kỳ.
