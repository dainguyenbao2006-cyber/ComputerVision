# Tài liệu Module: `canny_experiments.py`

---

## 1. Purpose Mục đích)
Module [`src/canny_experiments.py`](file:///d:/computerevisionincholl/lap2/src/canny_experiments.py) tập trung nghiên cứu chuyên sâu, thực nghiệm và mở rộng thuật toán **Canny Edge Detector** (do John F. Canny đề xuất năm 1986) — thuật toán phát hiện cạnh tối ưu kinh điển trong thị giác máy tính.

Module đáp ứng các mục tiêu nghiên cứu cụ thể:
1. **Khảo sát độ nhạy tham số**: Đánh giá sự ảnh hưởng của độ làm mờ Gauss $\sigma$, ngưỡng dưới (`low_threshold`) và ngưỡng trên (`high_threshold`) tới chất lượng và số lượng đường biên.
2. **So sánh hai thư viện chuẩn**: Đối chiếu tính năng và hành vi giữa `cv2.Canny` (OpenCV) và `skimage.feature.canny` (scikit-image).
3. **Tự động hóa chọn ngưỡng (`auto_canny`)**: Xác định tự động cặp ngưỡng kép tối ưu dựa trên phân vị trung vị (`median`) của ảnh.
4. **Mở rộng cho ảnh màu đa kênh (`canny_color`)**: Xử lý độc lập trên từng kênh màu và hợp nhất nhằm giữ lại các đường biên chuyển màu có cùng độ sáng (loại biên mà Grayscale Canny bỏ sót).
5. **Đo lường định lượng mật độ cạnh (`edge_density`)**: Tính tỷ lệ pixel biên để đánh giá mức độ nhiễu hạt hoặc thất thoát chi tiết.
6. **Ứng dụng thời gian thực (`canny_video`)**: Trích xuất biên liên tục trên từng khung hình của video stream.

---

## 2. Input (Đầu vào)

Để gọi các hàm trong module, cần chuẩn bị các tham số đầu vào:

| Tên hàm | Tham số | Kiểu dữ liệu | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `canny_cv2(gray, low=100, high=200, sigma=None)` | `gray`<br>`low`<br>`high`<br>`sigma` | `np.ndarray` (`uint8`)<br>`int`<br>`int`<br>`float` / `None` | Ảnh mức xám 2D.<br>Ngưỡng dưới Hysteresis (mặc định: `100`).<br>Ngưỡng trên Hysteresis (mặc định: `200`).<br>Độ lệch chuẩn Gauss làm mờ trước (tùy chọn). |
| `canny_skimage(gray, sigma=1.0, low=None, high=None)` | `gray`<br>`sigma`<br>`low`, `high` | `np.ndarray` (`uint8`)<br>`float`<br>`float` / `None` | Ảnh mức xám 2D.<br>Độ làm mờ Gauss trực tiếp của thuật toán (mặc định: `1.0`).<br>Cặp ngưỡng kép thang đo $[0, 255]$. |
| `auto_canny(gray, sigma=0.33)` | `gray`<br>`sigma` | `np.ndarray` (`uint8`)<br>`float` | Ảnh mức xám 2D.<br>Hệ số dung sai mở rộng quanh trung vị (mặc định: `0.33` = 33%). |
| `canny_color(img_bgr, low=100, high=200)` | `img_bgr`<br>`low`, `high` | `np.ndarray` (`uint8`)<br>`int`, `int` | Ảnh màu 3 kênh chuẩn BGR kích thước $(H, W, 3)$.<br>Ngưỡng dưới và ngưỡng trên. |
| `edge_density(edges)` | `edges` | `np.ndarray` (`uint8`) | Ảnh nhị phân kết quả Canny (chứa giá trị 0 và 255). |
| `canny_video(path, out_path, low, high)` | `path`<br>`out_path`<br>`low`, `high` | `str`<br>`str`<br>`int`, `int` | Đường dẫn tệp video đầu vào.<br>Đường dẫn tệp video kết quả (mặc định: `outputs/canny_video.mp4`).<br>Ngưỡng Hysteresis cho các frame. |

---

## 3. Output 

### 3.1. Giá trị trả về trong chương trình (Memory Output)
* **Các hàm phát hiện cạnh** (`canny_cv2`, `canny_skimage`, `auto_canny`, `canny_color`): Trả về mảng nhị phân `np.ndarray` kiểu `uint8` gồm hai mức duy nhất: `0` (nền đen) và `255` (pixel cạnh trắng có độ dày đúng 1 pixel).
* **Hàm `edge_density`**: Trả về một số thực (`float`) thuộc đoạn $[0.0, 1.0]$ biểu thị tỉ lệ phần trăm pixel là biên cạnh.
* **Hàm `canny_video`**: Ghi luồng khung hình trực tiếp thành file video mà không trả về mảng bộ nhớ.

### 3.2. Tệp kết quả lưu trữ (Disk Output)
Thực thi các thí nghiệm Canny trong notebook [`notebooks/final_presentation.ipynb`](file:///d:/computerevisionincholl/lap2/notebooks/final_presentation.ipynb) sẽ xuất các tệp ra thư mục:  
📁 [**`outputs/figures/`**](file:///d:/computerevisionincholl/lap2/outputs/figures)

* [`9_canny_libs.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/9_canny_libs.png): Đối chiếu ảnh gốc, Sobel, OpenCV Canny và scikit-image Canny.
* [`10_sigma.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/10_sigma.png): So sánh ảnh hưởng của $\sigma \in \{0.5, 1.0, 2.0, 3.0\}$ đi kèm chỉ số mật độ cạnh (`edge_density`).
* [`11_thresholds.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/11_thresholds.png): So sánh các cặp ngưỡng `(low, high)` khác nhau (chặt chẽ vs nhạy cảm).
* [`12_canny_cases.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/12_canny_cases.png): Đánh giá Canny trên các ca thử nghiệm khó: ảnh nhiễu mạnh, ảnh tương phản thấp, ảnh nhiều vân chi tiết.
* [`13_canny_contours.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/13_canny_contours.png): Kết hợp Canny với biến đổi hình thái học (Morphological Closing) và thuật toán phân đoạn trích xuất đường bao (Contours).
* [`14_canny_color.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/14_canny_color.png): So sánh phát hiện cạnh Canny trên từng kênh màu gộp (OR logic) với Canny trên Grayscale thông thường.
* [`outputs/canny_video.mp4`](file:///d:/computerevisionincholl/lap2/outputs/canny_video.mp4): Tệp video kết quả phát hiện biên chuyển động.

---

## 4. Success_valuable

Một kết quả thực nghiệm Canny đạt chuẩn tối ưu khi thỏa mãn đầy đủ các tiêu chí:

1. **Đạt chuẩn 3 tiêu chí tối ưu Canny**:
   * **Low error rate**: Không nhận nhầm nhiễu hạt là cạnh, đồng thời không bỏ sót các đường biên thực của vật thể.
   * **Localization**: Vị trí đường biên phát hiện phải trùng khít với ranh giới đổi màu thực tế trên ảnh gốc.
   * **Single response**: Mỗi đường biên chỉ có độ dày đúng **1 pixel** (không bị viền kép hay nhòe dày như Sobel/Prewitt nhờ cơ chế Non-Maximum Suppression).
2. **Cơ chế Hysteresis Thresholding hoạt động hoàn hảo**:
   * Đường biên vật thể giữ được tính liên tục, không bị đứt đoạn lởm chởm.
   * Các nhánh cạnh yếu (`weak edge`) nằm độc lập (do nhiễu) bị loại bỏ hoàn toàn; chỉ những nhánh liên thông với cạnh mạnh (`strong edge`) mới được giữ lại.
3. **Ưu thế của Canny ảnh màu (`canny_color`)**:
   * Trên các mẫu thử có hai mảng màu khác biệt nhưng có cùng cường độ sáng xám (ví dụ: đỏ và lục cùng độ sáng):
     * Canny Grayscale: **Thất bại** (đường biên bị biến mất hoàn toàn).
     * Color Canny: **Thành công** (bắt được trọn vẹn đường ranh giới nhờ kiểm tra độc lập trên từng kênh màu).
4. **Khả năng kết hợp với bài toán Segmentation (Contours)**:
   * Đường biên Canny sau khi đóng nét (closing) tạo thành các chu trình khép kín, cho phép `cv2.findContours` nhận diện và khoanh vùng chính xác từng đối tượng độc lập.

---

## 5. How to do (Cách thực hiện & Triển khai)

### 5.1. Cơ chế toán học & Thuật toán cài đặt

```mermaid
flowchart TD
    A["Ảnh đầu vào"] --> B["1. Gaussian Blur (Khử nhiễu)"]
    B --> C["2. Gradient Sobel (Tính Gx, Gy, |G|, hướng θ)"]
    C --> D["3. Non-Maximum Suppression (Làm mảnh biên dọc hướng θ)"]
    D --> E["4. Double Thresholding (Strong >= high, Weak >= low)"]
    E --> F["5. Hysteresis Tracking (Giữ Weak nếu nối với Strong)"]
    F --> G["Ảnh nhị phân biên cạnh (1 pixel width)"]
```

#### a. 4 bước của thuật toán Canny:
1. **Làm mờ Gauss**: Triệt tiêu nhiễu cao tần để tránh gây ra đạo hàm giả.
2. **Tính toán Gradient**:
   $$|G| = \sqrt{G_x^2 + G_y^2}, \quad \theta = \arctan\left(\frac{G_y}{G_x}\right)$$
3. **Non-Maximum Suppression (NMS)**:
   * Quy đổi góc $\theta$ về 4 hướng chính: $0^\circ, 45^\circ, 90^\circ, 135^\circ$.
   * Pixel hiện tại chỉ được giữ lại nếu $|G|$ lớn hơn hoặc bằng cả hai láng giềng nằm trên hướng gradient $\theta$.
4. **Hysteresis Thresholding**:
   * $\text{Pixel} \ge \text{high}$: Cạnh mạnh (chắc chắn giữ lại).
   * $\text{low} \le \text{Pixel} < \text{high}$: Cạnh yếu (chỉ giữ lại nếu có đường đi liên thông 8 điểm đến một pixel cạnh mạnh).
   * $\text{Pixel} < \text{low}$: Loại bỏ.

#### b. Thuật toán Auto Canny dựa trên Median: `auto_canny`
```python
v = np.median(gray)
low = int(max(0, (1.0 - sigma) * v))
high = int(min(255, (1.0 + sigma) * v))
return cv2.Canny(gray, low, high)
```

#### c. Thuật toán Canny ảnh màu: `canny_color`
```python
edges = [cv2.Canny(img_bgr[:, :, c], low, high) for c in range(3)]
return np.maximum.reduce(edges)  # Phép toán tuyển logic OR giữa 3 kênh
```
