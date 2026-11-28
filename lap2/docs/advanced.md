# Tài liệu Module: `advanced.py`

---

## 1. Purpose (Mục đích)
Module [`src/advanced.py`](file:///d:/computerevisionincholl/lap2/src/advanced.py) cung cấp các thuật toán **xử lý ảnh nâng cao**, tập trung vào hai mảng trọng tâm:
1. **Phát hiện biên cạnh dựa trên đạo hàm (Gradient-based Edge Detection)**:
   * Triển khai các toán tử đạo hàm bậc nhất: **Sobel** (tích hợp làm mịn Gauss) và **Prewitt**.
   * Triển khai toán tử đạo hàm bậc hai đẳng hướng: **Laplacian**.
   * Tính toán độ lớn vector Gradient tổng hợp $|G| = \sqrt{G_x^2 + G_y^2}$ và chuẩn hóa dải hiển thị.
2. **Bộ lọc phi tuyến khử nhiễu (Non-linear Filtering)**:
   * **Lọc trung vị (Median Filter)**: Giải pháp chuyên biệt để triệt tiêu hoàn toàn nhiễu xung / nhiễu muối tiêu (Salt-and-Pepper Noise) mà các bộ lọc tuyến tính bất lực.
   * **Lọc song phương (Bilateral Filter)**: Kỹ thuật làm mịn bề mặt cao cấp nhưng giữ nguyên vẹn độ sắc nét của các đường biên cạnh (Edge-preserving smoothing).
3. **Môi trường đánh giá thực nghiệm định lượng**:
   * Giả lập nhiễu muối tiêu nhân tạo có kiểm soát thông qua `add_salt_pepper`.
   * Đo lường sai số phục hồi định lượng giữa ảnh gốc và ảnh sau xử lý bằng chỉ số tỷ lệ tín hiệu trên nhiễu đỉnh **PSNR (Peak Signal-to-Noise Ratio)**.

---

## 2. Input (Đầu vào)

Để sử dụng các hàm và toán tử trong module, cần chuẩn bị các tham số sau:

| Tên hàm / Hằng số | Tham số | Kiểu dữ liệu | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `SOBEL_X`, `SOBEL_Y` | Không có | `np.ndarray` | Kernel Sobel $3 \times 3$ theo hướng ngang (đạo hàm $x$) và hướng dọc (đạo hàm $y$). |
| `PREWITT_X`, `PREWITT_Y` | Không có | `np.ndarray` | Kernel Prewitt $3 \times 3$ theo hướng ngang và dọc. |
| `LAPLACIAN` | Không có | `np.ndarray` | Kernel đạo hàm bậc hai 4-lân cận: $\begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}$. |
| `gradient_magnitude(gray, kx, ky)` | `gray`<br>`kx`, `ky` | `np.ndarray` (`uint8`)<br>`np.ndarray` (`float32`) | Ảnh mức xám 2D.<br>Cặp ma trận kernel đạo hàm theo trục $x$ và trục $y$. |
| `sobel(gray)` | `gray` | `np.ndarray` (`uint8`) | Ảnh mức xám 2D. |
| `prewitt(gray)` | `gray` | `np.ndarray` (`uint8`) | Ảnh mức xám 2D. |
| `laplacian(gray)` | `gray` | `np.ndarray` (`uint8`) | Ảnh mức xám 2D. |
| `median_filter(img, k=5)` | `img`<br>`k` | `np.ndarray`<br>`int` | Ảnh đầu vào (xám hoặc màu).<br>Kích thước cửa sổ trượt (số nguyên lẻ, vd: `3, 5, 7`). |
| `bilateral_filter(img, d, sigma_color, sigma_space)` | `img`<br>`d`<br>`sigma_color`<br>`sigma_space` | `np.ndarray`<br>`int`<br>`float`<br>`float` | Ảnh đầu vào (xám hoặc màu).<br>Đường kính lân cận pixel (mặc định: `9`).<br>Độ nhạy chênh lệch mức xám (mặc định: `75`).<br>Độ nhạy khoảng cách không gian (mặc định: `75`). |
| `add_salt_pepper(img, amount=0.03, seed=0)` | `img`<br>`amount`<br>`seed` | `np.ndarray`<br>`float`<br>`int` | Ảnh gốc cần thêm nhiễu.<br>Tỉ lệ phần trăm pixel dính nhiễu (vd `0.03` = 3%).<br>Seed ngẫu nhiên để tái lập thí nghiệm. |
| `psnr(a, b)` | `a`, `b` | `np.ndarray` | Hai ảnh cùng kích thước cần đo độ tương đồng chất lượng (ảnh gốc và ảnh phục hồi). |

---

## 3. Output 

### 3.1. Giá trị trả về trong chương trình (Memory Output)
* **Các hàm phát hiện cạnh** (`gradient_magnitude`, `sobel`, `prewitt`, `laplacian`): Trả về mảng `np.ndarray` kiểu `uint8` hiển thị các đường biên màu trắng sáng trên nền đen.
* **Các hàm lọc phi tuyến** (`median_filter`, `bilateral_filter`): Trả về mảng `np.ndarray` kiểu `uint8` chứa ảnh đã làm sạch nhiễu hoặc làm mịn.
* **Hàm `add_salt_pepper`**: Trả về mảng `uint8` chứa các đốm nhiễu cực đoan có giá trị 0 hoặc 255.
* **Hàm `psnr`**: Trả về một số thực (`float`) tính theo đơn vị **Decibel (dB)**. Nếu hai bức ảnh trùng khớp tuyệt đối, trả về `float("inf")`.

### 3.2. Tệp kết quả lưu trữ (Disk Output)
Các đồ thị và ảnh kết quả được tự động lưu vào thư mục:  
📁 [**`outputs/figures/`**](file:///d:/computerevisionincholl/lap2/outputs/figures)

* [`6_edges.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/6_edges.png): So sánh 4 khung hình cạnh nhau: Ảnh gốc, Biên Sobel, Biên Prewitt, Biên Laplacian.
* [`7_custom_kernels.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/7_custom_kernels.png): Minh họa các kernel phát hiện biên tùy biến và hiệu ứng dập nổi (Emboss/Ridge).
* [`8_compare_filters.png`](file:///d:/computerevisionincholl/lap2/outputs/figures/8_compare_filters.png): Bảng tổng hợp đối chiếu hiệu quả khử nhiễu muối tiêu giữa các bộ lọc (Ảnh nhiễu, Mean, Gaussian, Median, Bilateral) kèm theo chỉ số PSNR cụ thể trên từng tiêu đề ảnh.

---

## 4. Success_valuable

Một kết quả thực nghiệm được đánh giá là thành công khi đạt được các tiêu chuẩn sau:

1. **Phát hiện cạnh chính xác và ít nhiễu**:
   * **Sobel**: Do tích hợp trọng số Gauss ở hàng/cột trung tâm ($[-1, 0, 1] \times [1, 2, 1]^T$), đường biên sắc nét, liên tục và sạch nhiễu hơn đáng kể so với Prewitt.
   * **Prewitt**: Nhận diện rõ các ranh giới đối tượng nhưng dễ bị nhiễu hạt lấm tấm ở các vùng gồ ghề.
   * **Laplacian**: Bắt được toàn bộ các cạnh đa hướng (vô hướng) nhưng xuất hiện đường biên kép (zero-crossing), rất nhạy với các biến thiên nhỏ.
2. **Khử triệt để nhiễu muối tiêu bằng Median Filter**:
   * Trên ảnh dính nhiễu muối tiêu (giá trị 0 và 255 rải rác):
     * Các bộ lọc tuyến tính (Mean, Gaussian) **thất bại**: các đốm nhiễu bị làm nhòe thành các quầng xám loang lổ, PSNR chỉ đạt khoảng $20 - 24\text{ dB}$.
     * Bộ lọc **Median Filter thành công xuất sắc**: 100% các đốm muối tiêu biến mất, bề mặt phẳng mịn màng, biên cạnh giữ nguyên, chỉ số PSNR vượt trội (thường đạt trên $30 - 35\text{ dB}$).
3. **Hiệu ứng bảo toàn biên của Bilateral Filter**:
   * Các vùng mặt hoặc nền phẳng được làm mờ làm mịn đồng đều, trong khi ranh giới mắt, mũi, sợi tóc hoặc viền đồ vật vẫn sắc nét như ảnh gốc (không bị nhòe như Gaussian Blur).
4. **Tính nhất quán của chỉ số PSNR**:
   * Chỉ số phản ánh trung thực mức độ phục hồi: $\text{PSNR}_{\text{Median}} \gg \text{PSNR}_{\text{Gaussian}} > \text{PSNR}_{\text{Nhiễu}}$.

---

## 5. How to do (Cách thực hiện & Triển khai)

### 5.1. Cơ chế toán học & Thuật toán cài đặt

```mermaid
flowchart TD
    Img["Ảnh mức xám gray"] --> Gx["cv2.filter2D(gray, -1, kx)"]
    Img --> Gy["cv2.filter2D(gray, -1, ky)"]
    Gx --> Mag["mag = sqrt(Gx^2 + Gy^2)"]
    Gy --> Mag
    Mag --> Norm["Chuẩn hóa: clip(mag / mag.max() * 255)"]
    Norm --> Edge["Bản đồ biên cạnh uint8"]

    Noisy["Ảnh nhiễu muối tiêu"] --> Med["cv2.medianBlur(img, k)"]
    Noisy --> Bil["cv2.bilateralFilter(img, d, sigma_c, sigma_s)"]
    Med --> PSNR["Tính PSNR = 10 * log10(255^2 / MSE)"]
    Bil --> PSNR
```

#### a. Tính độ lớn Gradient tổng hợp: `gradient_magnitude`
* **Công thức toán học**:
  $$G_x = f * k_x, \quad G_y = f * k_y$$
  $$|G| = \sqrt{G_x^2 + G_y^2}$$
* **Triển khai**: Ép kiểu `float32`, tính tích chập với kernel $k_x, k_y$, tính độ dài vector bằng `np.sqrt()`, sau đó chuẩn hóa về $[0, 255]$ bằng `mag / mag.max() * 255`.

#### b. Lọc trung vị: `median_filter`
* **Nguyên lý**: Với mỗi cửa sổ $k \times k$, sắp xếp tất cả các mức xám theo thứ tự tăng dần và gán giá trị phần tử chính giữa (median) cho pixel trung tâm:
  $$g(x, y) = \text{median}\{f(x+i, y+j) \mid (i, j) \in W\}$$
* **Triển khai**: Gọi thư viện tối ưu `cv2.medianBlur(img, k)`.

#### c. Lọc song phương: `bilateral_filter`
* **Công thức**:
  $$I^{\text{filtered}}(p) = \frac{1}{W_p} \sum_{q \in S} I(q) \cdot G_{\sigma_s}(\|p - q\|) \cdot G_{\sigma_c}(\|I(p) - I(q)\|)$$
  * $G_{\sigma_s}$: Trọng số Gauss theo khoảng cách không gian (không gian hình học).
  * $G_{\sigma_c}$: Trọng số Gauss theo hiệu số cường độ mức xám (quang trắc).

#### d. Đo lường chất lượng phục hồi: `psnr`
* **Công thức**:
  $$\text{MSE} = \frac{1}{MN} \sum_{x=0}^{M-1} \sum_{y=0}^{N-1} [a(x, y) - b(x, y)]^2$$
  $$\text{PSNR} = 10 \cdot \log_{10}\left(\frac{255^2}{\text{MSE}}\right) \quad (\text{dB})$$

