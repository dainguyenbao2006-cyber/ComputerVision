# Tài liệu Module: `linear_filters.py`

---

## 1. Purpose (Mục đích)
Module [`src/linear_filters.py`](file:///d:/computerevisionincholl/lap2/src/linear_filters.py) cung cấp các thuật toán **lọc tuyến tính trong miền không gian (Spatial Linear Filtering)** trên cơ sở phép tích chập (Convolution).

Mục tiêu chính của module bao gồm:
1. **Làm rõ bản chất toán học của tích chập 2D**: Tự xây dựng hàm `convolve` bằng NumPy với cơ chế đệm biên (Zero padding) và lật kernel 180 độ, giúp người học hiểu rõ nguyên lý hoạt động thay vì phụ thuộc vào thư viện đóng `cv2.filter2D`.
2. **Làm mịn và khử nhiễu (Smoothing / Blurring)**:
   * Tạo kernel lọc trung bình (Mean Filter / Box Filter) để làm phẳng đều các giá trị pixel.
   * Tạo kernel lọc Gauss 2 chiều (Gaussian Filter) với trọng số phân phối hình chuông nhằm làm mờ tự nhiên và bảo tồn cấu trúc viền tốt hơn.
3. **Làm sắc nét ảnh (Sharpening)**:
   * Tăng cường độ tương phản tại các vùng biên cạnh bằng `SHARPEN_KERNEL` ma trận $3 \times 3$.
   * Triển khai kỹ thuật làm nét nâng cao **Unsharp Masking**, cho phép kiểm soát linh hoạt mức độ khuếch đại chi tiết biên thông qua ảnh làm mờ nền.

---

## 2. Input (Đầu vào)

Để thực thi các hàm trong module, cần cung cấp các dữ liệu đầu vào sau:

| Tên hàm / Hằng số | Tham số | Kiểu dữ liệu | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `convolve(gray, kernel)` | `gray`<br>`kernel` | `np.ndarray` (`uint8`)<br>`np.ndarray` (`float32`) | Ảnh mức xám 2D kích thước $(H, W)$.<br>Ma trận lọc 2D kích thước $(k_h, k_w)$ (thường là số lẻ: $3\times 3, 5\times 5$). |
| `mean_kernel(size=5)` | `size` | `int` | Kích thước cạnh của ma trận vuông (mặc định: `5`). |
| `gaussian_kernel(size=5, sigma=1.0)` | `size`<br>`sigma` | `int`<br>`float` | Kích thước cạnh của ma trận vuông (mặc định: `5`).<br>Độ lệch chuẩn của hàm phân phối Gauss 2D (mặc định: `1.0`). |
| `SHARPEN_KERNEL` | Không có | `np.ndarray` | Hằng số ma trận làm sắc nét $3 \times 3$: $\begin{bmatrix} 0 & -1 & 0 \\ -1 & 5 & -1 \\ 0 & -1 & 0 \end{bmatrix}$. |
| `unsharp_mask(img, sigma=2.0, amount=1.5)` | `img`<br>`sigma`<br>`amount` | `np.ndarray`<br>`float`<br>`float` | Ảnh đầu vào (ảnh xám 2D hoặc ảnh màu 3D).<br>Độ lệch chuẩn Gauss khi làm mờ ảnh nền (mặc định: `2.0`).<br>Hệ số khuếch đại chi tiết tần số cao (mặc định: `1.5`). |

---

## 3. Output 

### 3.1. Giá trị trả về trong chương trình (Memory Output)
* **Các hàm tạo kernel** (`mean_kernel`, `gaussian_kernel`): Trả về ma trận 2D kiểu `np.float32` kích thước $(\text{size}, \text{size})$ với tổng toàn bộ các phần tử được chuẩn hóa chính xác bằng $1.0$.
* **Hàm xử lý ảnh** (`convolve`, `unsharp_mask`): Trả về mảng `np.ndarray` kiểu `uint8` nằm trong khoảng $[0, 255]$, giữ nguyên kích thước hình học $(H, W)$ hoặc $(H, W, 3)$ của ảnh ban đầu.

### 3.2. Tệp kết quả lưu trữ (Disk Output)
Khi được thực thi trong notebook [`notebooks/final_presentation.ipynb`](file:///d:/computerevisionincholl/lap2/notebooks/final_presentation.ipynb), kết quả so sánh các bộ lọc được lưu tại thư mục:  
📁 [**`outputs/figures/`**](file:///d:/computerevisionincholl/lap2/outputs/figures)

* [`5_linear.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/5_linear.png): Bảng hiển thị đối sánh trực tiếp gồm 5 khung hình:
  1. Ảnh gốc.
  2. Kết quả lọc trung bình (Mean filter $5 \times 5$).
  3. Kết quả lọc Gauss (Gaussian filter $5 \times 5, \sigma=1.2$).
  4. Kết quả làm nét trực tiếp với ma trận `SHARPEN_KERNEL`.
  5. Kết quả làm nét với kỹ thuật Unsharp Masking ($\sigma=2.0, \text{amount}=1.5$).

---

## 4. Success_valuable

Một kết quả thực nghiệm đạt chuẩn yêu cầu khi thỏa mãn các điều kiện định tính và định lượng sau:

1. **Bảo toàn năng lượng ánh sáng (Độ sáng trung bình)**:
   * Do tổng các phần tử của `mean_kernel`, `gaussian_kernel` và `SHARPEN_KERNEL` đều bằng $1.0$, ảnh sau khi lọc tại các vùng bề mặt phẳng đồng màu phải giữ nguyên độ sáng, không bị tối sầm hoặc lóa trắng.
2. **Phân biệt rõ ràng hiệu ứng làm mịn giữa Mean và Gaussian**:
   * **Mean filter**: Loại bỏ nhiễu ngẫu nhiên nhưng làm nhòe mạnh viền cạnh, tạo hiệu ứng viền vuông thô (box blur artifacts).
   * **Gaussian filter**: Các đường biên được làm mờ mềm mại hơn, giữ được độ cong tự nhiên của vật thể do trọng số phân rã theo khoảng cách từ tâm.
3. **Hiệu quả làm sắc nét cạnh rõ rệt**:
   * Tại các vị trí tiếp giáp sáng/tối (biên cạnh), độ dốc mức xám chuyển tiếp dốc hơn, các sợi tóc, đường kẻ hoặc vân chi tiết của vật thể nổi bật hẳn lên so với ảnh gốc.
   * Kỹ thuật Unsharp Masking không làm biến dạng màu sắc nền trơn, cho phép kiểm soát độ gắt của nét thông qua tham số `amount`.
4. **Tính chính xác của phép tích chập tự cài (`convolve`)**:
   * Kết quả của hàm `convolve` phải tương đương với tích chập toán học chuẩn; khi so sánh sai khác tuyệt đối với ảnh gốc bằng `utils.diff_map`, bản đồ sai khác chỉ sáng rực tại các vị trí biên chi tiết và hoàn toàn màu đen tại các vùng không thay đổi.

---

## 5. How to do (Cách thực hiện & Triển khai)

### 5.1. Cơ chế toán học & Thuật toán cài đặt

```mermaid
flowchart TD
    K["Kernel W (kh, kw)"] --> Flip["Lật 180 độ: k = flipud(fliplr(W))"]
    Img["Ảnh mức xám gray (H, W)"] --> Pad["Zero padding: pad_h, pad_w"]
    Flip --> Conv["Vòng lặp trượt kernel: cộng dồn k[i,j] * padded[...]"]
    Pad --> Conv
    Conv --> Clip["np.clip(out, 0, 255).astype(uint8)"]
    Clip --> Res["Ảnh sau tích chập"]
```

#### a. Tự cài đặt tích chập 2D: `convolve`
* **Công thức toán học**:
  $$g(x, y) = (f * w)(x, y) = \sum_{s=-a}^a \sum_{t=-b}^b w(s, t) \cdot f(x - s, y - t)$$
* **Thuật toán triển khai**:
  1. Lật kernel qua hai chiều: `k = np.flipud(np.fliplr(kernel))`.
  2. Tính độ dày đệm: $p_h = k_h // 2$, $p_w = k_w // 2$.
  3. Đệm số 0 quanh viền ảnh: `padded = np.pad(gray, ((ph, ph), (pw, pw)), mode="constant")`.
  4. Quét trượt từng vị trí kernel và cộng dồn theo mảng con (vectorized slice):
     ```python
     for i in range(kh):
         for j in range(kw):
             out += k[i, j] * padded[i:i + H, j:j + W]
     ```
  5. Ghim giá trị và chuyển kiểu: `np.clip(out, 0, 255).astype(np.uint8)`.

#### b. Lọc trung bình: `mean_kernel`
* **Công thức**: $W(i, j) = \frac{1}{\text{size}^2}$ cho mọi phần tử trong cửa sổ.

#### c. Lọc Gauss 2D: `gaussian_kernel`
* **Công thức**:
  $$G(x, y) = \frac{1}{2\pi \sigma^2} e^{-\frac{x^2 + y^2}{2\sigma^2}}$$
* **Thuật toán**: Tạo lưới tọa độ tâm đối xứng qua `np.meshgrid`, tính ma trận số mũ, sau đó chuẩn hóa `k = k / k.sum()`.

#### d. Kỹ thuật Unsharp Masking: `unsharp_mask`
* **Công thức**:
  $$g(x, y) = f(x, y) + \text{amount} \cdot \left[ f(x, y) - f_{\text{blur}}(x, y) \right] = (1 + \text{amount}) \cdot f - \text{amount} \cdot f_{\text{blur}}$$
* **Triển khai**: Sử dụng `cv2.GaussianBlur` tạo ảnh mờ nền và tổ hợp bằng `cv2.addWeighted`.

