# Tài liệu Module: `point_operations.py`

---

## 1. Purpose (Mục đích)
Module [`src/point_operations.py`](file:///d:/computerevisionincholl/lap2/src/point_operations.py) được xây dựng nhằm triển khai các **toán tử điểm ảnh (Point Operations / Pixel-wise operations)** cơ bản trong xử lý ảnh số.

Trong toán tử điểm ảnh, giá trị mức xám của từng pixel ở ảnh đầu ra chỉ phụ thuộc duy nhất vào giá trị mức xám của chính pixel đó ở ảnh đầu vào:
$$g(x, y) = T[f(x, y)]$$

Module này phục vụ các mục tiêu chính:
1. **Điều chỉnh độ sáng (Brightness)**: Tăng hoặc giảm cường độ sáng tổng thể của bức ảnh.
2. **Điều chỉnh độ tương phản (Contrast)**: Mở rộng hoặc thu hẹp dải động mức xám để làm nổi bật hoặc làm dịu các chi tiết.
3. **Nghịch đảo mức xám (Negative / Âm bản)**: Đảo ngược thang sắc thái sáng/tối để quan sát cấu trúc ẩn (thường dùng trong ảnh y tế X-quang).
4. **Phân đoạn nhị phân (Thresholding)**: Chuyển đổi ảnh mức xám thành ảnh nhị phân đen-trắng để tách tiền cảnh (foreground) khỏi nền (background).
5. **Đảm bảo tính toàn vẹn số học**: Xử lý triệt để hiện tượng tràn số (overflow/underflow) của kiểu dữ liệu 8-bit không dấu (`uint8`).

---

## 2. Input (Đầu vào)

Để sử dụng các hàm trong module, cần chuẩn bị các tham số đầu vào sau:

| Tên hàm | Tham số | Kiểu dữ liệu | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `adjust_brightness(img, beta)` | `img`<br>`beta` | `np.ndarray` (`uint8`)<br>`int` hoặc `float` | Ảnh đầu vào 2D (grayscale) hoặc 3D (BGR/RGB).<br>Độ lệch độ sáng. Giá trị dương (vd: `+60`) làm sáng ảnh, giá trị âm (vd: `-60`) làm tối ảnh. |
| `adjust_contrast(img, alpha)` | `img`<br>`alpha` | `np.ndarray` (`uint8`)<br>`float` | Ảnh đầu vào 2D hoặc 3D.<br>Hệ số tương phản. $\alpha > 1.0$ (vd: `1.5`) tăng độ tương phản; $0 < \alpha < 1.0$ (vd: `0.5`) giảm độ tương phản. |
| `negative(img)` | `img` | `np.ndarray` (`uint8`) | Ảnh đầu vào 2D hoặc 3D với dải giá trị $[0, 255]$. |
| `threshold(gray, t=127)` | `gray`<br>`t` | `np.ndarray` (`uint8`)<br>`int` | Ảnh đơn kênh thang độ xám (Grayscale, 2 chiều).<br>Ngưỡng cắt mức xám (từ $0$ đến $255$, mặc định: $127$). |

---

## 3. Output 

### 3.1. Giá trị trả về trong chương trình (Memory Output)
* Mọi hàm đều trả về một mảng `numpy.ndarray` có:
  * Kiểu dữ liệu: chuẩn `np.uint8` (giá trị nguyên trong đoạn $[0, 255]$).
  * Kích thước (Shape): nguyên vẹn kích thước ban đầu của ảnh truyền vào ($(H, W)$ đối với ảnh xám, $(H, W, 3)$ đối với ảnh màu).
  * Riêng hàm `threshold()` trả về ma trận chỉ chứa 2 mức giá trị: `0` (pixel nền) và `255` (pixel tiền cảnh).

### 3.2. Tệp kết quả lưu trữ (Disk Output)
Khi được thực thi và kết hợp với [`src/utils.py`](file:///d:/computerevisionincholl/lap2/src/utils.py) trong notebook [`notebooks/final_presentation.ipynb`](file:///d:/computerevisionincholl/lap2/notebooks/final_presentation.ipynb), các hình ảnh kết quả được tự động kết xuất và lưu trữ tại thư mục:  
📁 [**`outputs/figures/`**](file:///d:/computerevisionincholl/lap2/outputs/figures)

* [`1_brightness.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/1_brightness.png): So sánh ảnh gốc, ảnh tăng sáng ($\beta=+60$) và ảnh giảm sáng ($\beta=-60$).
* [`2_contrast.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/2_contrast.png): So sánh ảnh gốc, ảnh tăng tương phản ($\alpha=1.5$) và ảnh giảm tương phản ($\alpha=0.5$).
* [`3_negative.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/3_negative.png): So sánh ảnh gốc và ảnh âm bản.
* [`4_threshold.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/4_threshold.png): So sánh ảnh phân đoạn nhị phân với các ngưỡng $T=100$, $T=160$ và ngưỡng tối ưu Otsu.

---

## 4. Success_valuable

Một kết quả thực nghiệm được đánh giá là thành công và chính xác khi thỏa mãn toàn bộ các tiêu chí sau:

1. **Không bị hiện tượng tràn số / đổi màu bất thường**:
   * Khi tăng sáng mạnh: Các vùng có mức xám cao không bị quấn vòng về 0 (ví dụ pixel $220 + 60 = 280$ phải được ghim chặt về $255$, không được để thành $24$ màu đen).
   * Khi giảm sáng mạnh: Các pixel tối không bị quấn vòng thành điểm sáng trắng ($10 - 60$ phải được ghim về $0$, không bị thành $206$).
2. **Quy luật biến đổi Histogram được phản ánh chính xác**:
   * **Brightness**: Đồ thị Histogram dịch chuyển tịnh tiến sang phải khi $\beta > 0$ và dịch sang trái khi $\beta < 0$; cấu trúc hình dáng phân bố giữ nguyên (chỉ tích lũy ở 2 đầu biên 0 và 255).
   * **Contrast**: Đồ thị Histogram bị kéo giãn (stretch) đều về 2 phía khi $\alpha > 1$ (tăng độ lệch chuẩn $\sigma$), hoặc bị nén (shrink) co cụm lại gần giá trị trung bình khi $\alpha < 1$.
   * **Negative**: Đồ thị Histogram đối xứng lật ngược hoàn toàn qua tâm $127.5$.
3. **Độ sắc nét của phân đoạn nhị phân (Threshold)**:
   * Ảnh đầu ra chỉ chứa đúng 2 mức giá trị $\{0, 255\}$.
   * Vật thể chính được tách rõ, không bị rỗ thủng lỗ chỗ hoặc đứt gãy cấu trúc viền quá mức khi chọn ngưỡng phù hợp.
4. **Không phát sinh lỗi kiểu dữ liệu**:
   * Mảng đầu ra luôn là `uint8`. Các phép tính trung gian không gây lỗi tràn bộ nhớ hoặc ném ngoại lệ khi đưa vào hàm hiển thị Matplotlib hoặc OpenCV.

---

## 5. How to do (Cách thực hiện & Triển khai)

### 5.1. Cơ chế toán học & Thuật toán cài đặt

```mermaid
flowchart TD
    A["Ảnh đầu vào uint8 [0, 255]"] --> B{"Phép biến đổi"}
    B -->|"Brightness"| C["Ép kiểu int16: f + beta"]
    B -->|"Contrast"| D["Ép kiểu float32: alpha * f"]
    B -->|"Negative"| E["Trừ mức xám: 255 - f"]
    B -->|"Threshold"| F["Điều kiện logic: f > t ? 255 : 0"]
    C --> G["np.clip(..., 0, 255)"]
    D --> G
    E --> H["np.uint8"]
    F --> H
    G --> H
    H --> I["Ảnh kết quả uint8"]
```

#### a. Điều chỉnh độ sáng: `adjust_brightness`
* **Công thức**: $g(x, y) = f(x, y) + \beta$
* **Cách thực hiện an toàn**: Ép kiểu `img.astype(np.int16)` trước khi cộng $\beta$, sau đó dùng `np.clip(..., 0, 255)` rồi chuyển về `np.uint8`.

#### b. Điều chỉnh độ tương phản: `adjust_contrast`
* **Công thức**: $g(x, y) = \alpha \cdot f(x, y)$
* **Cách thực hiện an toàn**: Ép kiểu `img.astype(np.float32)` trước khi nhân $\alpha$, sử dụng `np.clip(..., 0, 255)` và đưa về `np.uint8`.

#### c. Tạo ảnh âm bản: `negative`
* **Công thức**: $g(x, y) = 255 - f(x, y)$
* **Cách thực hiện**: Thực hiện trực tiếp `(255 - img).astype(np.uint8)`.

#### d. Cắt ngưỡng nhị phân: `threshold`
* **Công thức**: 
  $$g(x, y) = \begin{cases} 255 & \text{nếu } f(x, y) > t \\ 0 & \text{nếu } f(x, y) \le t \end{cases}$$
* **Cách thực hiện**: Sử dụng câu lệnh vector hóa của NumPy: `np.where(gray > t, 255, 0).astype(np.uint8)`.

