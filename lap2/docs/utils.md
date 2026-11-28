# Tài liệu Module: `utils.py`

---

## 1. Purpose (Mục đích)
Module [`src/utils.py`](file:///d:/computerevisionincholl/lap2/src/utils.py) đóng vai trò là **hệ thống tiện ích nền tảng và trực quan hóa sư phạm** phục vụ toàn bộ các thực nghiệm trong dự án.

Module giải quyết các bài toán thiết thực sau:
1. **Xử lý tính tương thích đa nền tảng**:
   * Khắc phục triệt để lỗi của OpenCV trên hệ điều hành Windows khi đọc đường dẫn tệp chứa dấu tiếng Việt hoặc khoảng trắng.
   * Tự động quét và nạp ảnh trong thư mục dữ liệu, tự động kích hoạt cơ chế dự phòng (fallback) sang ảnh chuẩn `astronaut` từ thư viện `skimage.data` nếu chưa có ảnh đầu vào.
2. **Hệ thống hiển thị và kết xuất tự động**:
   * Chuẩn hóa hiển thị lưới ảnh linh hoạt (`show`), tự động chuyển đổi không gian màu BGR của OpenCV sang RGB của Matplotlib.
   * Tự động khởi tạo thư mục lưu trữ và xuất hình ảnh độ phân giải cao (`dpi=150`) vào `outputs/figures/`.
3. **Công cụ phân tích và trực quan hóa chuyên sâu**:
   * Đối chiếu phân bố mức xám trước và sau biến đổi thông qua biểu đồ Histogram (`compare_hist`).
   * Đo lường tác động của các bộ lọc bằng bản đồ nhiệt sai khác tuyệt đối (`diff_map`).
   * Khảo sát vi mô ở cấp độ từng pixel và đồ thị lát cắt tín hiệu 1D (`zoom_and_profile`).
4. **Mổ xẻ thuật toán phục vụ giảng dạy & vấn đáp**:
   * Vẽ bản đồ nhiệt hiển thị ma trận trọng số kernel (`show_kernel`).
   * Tách chi tiết từng phép nhân cộng số học của phép tích chập tại một tọa độ pixel cụ thể (`explain_pixel`).
   * Phân rã trực quan 6 giai đoạn hoạt động bên trong thuật toán Canny (`canny_steps`).

---

## 2. Input (Đầu vào)

Để sử dụng các tiện ích trong module, cần cung cấp các tham số tương ứng:

| Tên hàm | Tham số | Kiểu dữ liệu | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `load_image(name=None)` | `name` | `str` / `None` | Tên tệp ảnh trong `data/images/`. Nếu `None`, tự động lấy ảnh hợp lệ đầu tiên. |
| `to_gray(img)` | `img` | `np.ndarray` | Ảnh đầu vào 2D (xám) hoặc 3D (BGR). |
| `show(images, titles, cols, figsize, save_as)` | `images`<br>`titles`<br>`cols`<br>`figsize`<br>`save_as` | `list[np.ndarray]`<br>`list[str]` / `None`<br>`int`<br>`tuple`<br>`str` / `None` | Danh sách các ảnh cần vẽ.<br>Danh sách tiêu đề tương ứng.<br>Số cột hiển thị (mặc định: `3`).<br>Kích thước khung vẽ (mặc định: `(14, 4)`).<br>Tên tệp để lưu vào `outputs/figures/` (tùy chọn). |
| `compare_hist(before, after, ...)` | `before`, `after`<br>`title_b`, `title_a` | `np.ndarray`<br>`str` | Hai ảnh trước và sau biến đổi cần so sánh.<br>Tiêu đề cho hai trạng thái ảnh. |
| `diff_map(before, after, title)` | `before`, `after`<br>`title` | `np.ndarray`<br>`str` | Hai ảnh cần đo mức độ biến đổi.<br>Tiêu đề bản đồ nhiệt. |
| `zoom_and_profile(images, titles, y, box)` | `images`<br>`titles`<br>`y`<br>`box` | `list[np.ndarray]`<br>`list[str]`<br>`int` / `None`<br>`tuple` | Danh sách các ảnh so sánh.<br>Danh sách tiêu đề.<br>Tọa độ dòng quét ngang (mặc định: chính giữa ảnh).<br>Tọa độ và kích thước ô cắt: `(x0, y0, size)`. |
| `show_kernel(kernel, title)` | `kernel`<br>`title` | `np.ndarray`<br>`str` | Ma trận trọng số 2D cần trực quan hóa.<br>Tiêu đề hiển thị. |
| `explain_pixel(gray, kernel, r, c)` | `gray`<br>`kernel`<br>`r`, `c` | `np.ndarray`<br>`np.ndarray`<br>`int`, `int` | Ảnh mức xám 2D.<br>Ma trận kernel lọc.<br>Tọa độ dòng `r` và cột `c` của pixel cần mổ xẻ. |
| `canny_steps(gray, sigma, low, high)` | `gray`<br>`sigma`<br>`low`, `high` | `np.ndarray`<br>`float`<br>`int`, `int` | Ảnh mức xám 2D.<br>Độ làm mờ Gauss (mặc định: `1.4`).<br>Ngưỡng dưới và ngưỡng trên (mặc định: `30, 80`). |

---

## 3. Output 

### 3.1. Giá trị trả về trong chương trình (Memory Output)
* `load_image()`: Trả về mảng `np.ndarray` 3 kênh BGR kiểu `uint8`.
* `to_gray()`: Trả về mảng `np.ndarray` 2 chiều (Grayscale) kiểu `uint8`.
* Các hàm trực quan hóa (`show`, `compare_hist`, `diff_map`, `zoom_and_profile`, `show_kernel`, `canny_steps`): Không trả về giá trị (trả về `None`), trực tiếp vẽ các figure trên giao diện Matplotlib / Jupyter Notebook.
* `explain_pixel()`: In thông tin tính toán ma trận trực tiếp ra console màn hình.

### 3.2. Tệp kết quả lưu trữ (Disk Output)
Khi tham số `save_as` được cung cấp trong hàm `show()`, tệp ảnh được tự động lưu với định dạng PNG độ phân giải `dpi=150` tại thư mục:  
📁 [**`outputs/figures/`**](file:///d:/computerevisionincholl/lap2/outputs/figures)

Bao gồm toàn bộ 14 hình ảnh thực nghiệm của đồ án:
* `1_brightness.png` đến `4_threshold.png` (Toán tử điểm ảnh).
* `5_linear.png` (Lọc tuyến tính & Unsharp Masking).
* `6_edges.png` đến `8_compare_filters.png` (Phát hiện biên & Lọc phi tuyến).
* `9_canny_libs.png` đến `14_canny_color.png` (Nghiên cứu Canny toàn diện).

---

## 4. Success_valuable

Một kết quả thực thi các hàm tiện ích được coi là hoàn hảo khi đáp ứng các tiêu chuẩn:

1. **Khả năng đọc ảnh an toàn 100%**:
   * Khi đường dẫn ảnh chứa dấu tiếng Việt (ví dụ: `data/images/ảnh_chân_dung.jpg`), hàm `load_image()` vẫn đọc thành công và trả về mảng dữ liệu ảnh hợp lệ, không trả về `None` như `cv2.imread()`.
   * Khi thư mục rỗng, chương trình không bị crash mà tự động thông báo và chuyển sang nạp ảnh mẫu `astronaut`.
2. **Hiển thị màu sắc trung thực**:
   * Khi hiển thị qua `show()`, ảnh màu có sắc tố da và màu nền tự nhiên, không bị biến đổi sang sắc xanh lam (do thứ tự kênh BGR của OpenCV đã được chuyển đổi chuẩn xác sang RGB).
3. **Hiệu quả phân tích trực quan**:
   * **Bản đồ nhiệt `diff_map`**: Làm nổi bật chính xác các vị trí bị tác động bởi bộ lọc bằng dải màu nóng (`hot` colormap), vùng không thay đổi có màu đen tuyệt đối.
   * **Phóng đại pixel `zoom_and_profile`**: Hiển thị rõ nét từng khối vuông pixel (nội suy `nearest`), lát cắt tín hiệu 1D minh họa rõ rệt độ dốc biên cạnh và mức độ dao động nhiễu.
   * **Heatmap ma trận `show_kernel`**: Hiển thị sắc nét các trọng số âm (xanh), dương (đỏ), và số thập phân in tại tâm mỗi ô.
4. **Phân rã chuẩn xác 6 bước Canny (`canny_steps`)**:
   * Bảng hiển thị thể hiện đầy đủ 6 bước tuần tự, đặc biệt bước phân loại ngưỡng kép phân biệt trực quan cạnh mạnh (màu trắng) và cạnh yếu (màu đỏ).

---

## 5. How to do (Cách thực hiện & Triển khai)

### 5.1. Cơ chế kỹ thuật & Thuật toán cài đặt

```mermaid
flowchart TD
    Path["Đường dẫn ảnh (kể cả có dấu tiếng Việt)"] --> Raw["Đọc mảng byte thô: np.fromfile(path, uint8)"]
    Raw --> Dec["Giải mã ảnh BGR: cv2.imdecode(..., IMREAD_COLOR)"]
    Dec --> Check{"img is not None?"}
    Check -->|"Yes"| Ok["Trả về ảnh BGR"]
    Check -->|"No"| FB["Fallback: skimage.data.astronaut()"]
    
    Disp["Danh sách ảnh"] --> Grid["Tự động tính số hàng, số cột Matplotlib"]
    Grid --> ConvRGB["Chuyển BGR -> RGB nếu ndim == 3"]
    ConvRGB --> Save{"Có tham số save_as?"}
    Save -->|"Yes"| Disk["fig.savefig(FIG_DIR / save_as, dpi=150)"]
    Save -->|"No"| Show["plt.show()"]
```

#### a. Đọc ảnh an toàn không lỗi font tiếng Việt: `load_image`
```python
# Đọc file nhị phân qua numpy rồi giải mã qua bộ nhớ OpenCV
img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
```

#### b. Chuyển đổi màu và hiển thị linh hoạt: `show`
```python
if im.ndim == 3:
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
else:
    ax.imshow(im, cmap="gray", vmin=0, vmax=255)
```

#### c. Phân rã 6 giai đoạn bên trong Canny: `canny_steps`
1. Làm mờ ảnh: `blur = cv2.GaussianBlur(gray, (0, 0), sigma)`.
2. Đạo hàm Sobel: `gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, 3)`, `gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, 3)`.
3. Tính độ lớn và góc: `mag = np.hypot(gx, gy)`, `ang = np.rad2deg(np.arctan2(gy, gx)) % 180`.
4. Triệt tiêu không cực đại (NMS) theo 4 hướng góc chính ($0^\circ, 45^\circ, 90^\circ, 135^\circ$).
5. Lọc ngưỡng kép: Cạnh mạnh (`nms >= high`), Cạnh yếu (`nms >= low & ~strong`).
6. Nối vết Hysteresis bằng phân tích thành phần liên thông: `cv2.connectedComponents`.
