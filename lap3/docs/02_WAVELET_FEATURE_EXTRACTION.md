# 02_WAVELET_FEATURE_EXTRACTION: Phân Rã & Trích Xuất Đặc Trưng Wavelet 2D

**Mã nguồn liên quan:** `src/wavelet_features.py`, `src/config.py`

---

## 1. Purpose (Mục tiêu)
- Sử dụng biến đổi Wavelet rời rạc 2 chiều đa mức (2D Discrete Wavelet Transform - 2D DWT) để phân tách hình ảnh thành các miền tần số không gian khác nhau:
  - **Băng tần xấp xỉ $cA$ (LL - Low-Low):** Đại diện cho thành phần tần số thấp, lưu giữ thông tin cấu trúc vĩ mô, hình dạng và bố cục chủ đạo của bức ảnh. Băng tần này **rất ít nhạy với nhiễu cao tần**.
  - **Các băng tần chi tiết $cH, cV, cD$:** Đại diện cho thành phần tần số cao tương ứng theo phương ngang (LH), phương dọc (HL) và đường chéo (HH).
- Làm quen với thư viện `PyWavelets` (`pywt`), hiểu cơ chế phân rã `pywt.wavedec2` và cách gộp ma trận hệ số `pywt.coeffs_to_array`.
- Khảo sát sự khác biệt về kích thước ma trận hệ số giữa các họ Wavelet khác nhau (Haar, Daubechies, Symlet, Biorthogonal).

---

## 2. Input (Đầu vào)
- **Hình ảnh đầu vào:** Mảng 2D ảnh xám kiểu số thực `np.float32` hoặc `np.float64` chuẩn hóa về $[0, 1]$, kích thước `IMG_SIZE x IMG_SIZE` ($256\times 256$).
- **Tham số cấu hình từ `src/config.py`:**
  - `IMG_SIZE = 256`
  - `WAVELET = "haar"` (hỗ trợ khảo sát thêm: `"db2"`, `"db4"`, `"sym4"`, `"bior1.3"`)
  - `LEVEL = 5`: Số mức phân rã đa mức ($256 / 2^5 = 8$, giúp băng tần $cA$ có kích thước mục tiêu $8\times 8$)
  - `MODE = "symmetric"`: Chế độ xử lý biên mở rộng tín hiệu đối xứng

---

## 3. Output (Đầu ra)
- **Danh sách hệ số phân rã:**
  - Cấu trúc: `[cA_n, (cH_n, cV_n, cD_n), ..., (cH_1, cV_1, cD_1)]`
- **Ma trận xấp xỉ mức sâu nhất ($cA$):**
  - Kích thước $8\times 8$ đối với wavelet `haar` ở mức phân rã $L=5$.
- **Ma trận wavelet tổng hợp:**
  - Thu được qua `pywt.coeffs_to_array(coeffs)` ghép các dải băng tần thành một mảng 2D trực quan.
- **Biểu đồ trực quan hóa:**
  - File hình ảnh `results/wavelet_decomposition_sample.png` gồm 5 khung hình: Ảnh gốc, Băng tần xấp xỉ LL, và các băng tần chi tiết LH, HL, HH ở mức phân rã cuối.
- **Bảng khảo sát kích thước $cA$:**
  - Thống kê shape của $cA$ ứng với từng họ wavelet và mức phân rã tối đa cho phép (`dwt_max_level`).

---

## 4. Success Valuable (Tiêu chí thành công & Giá trị đạt được)
- **Bảo toàn thông tin cốt lõi:** Chứng minh bằng thực nghiệm rằng băng tần $LL$ lưu giữ hơn $90\%$ năng lượng cấu trúc của ảnh, đóng vai trò then chốt cho tính bất biến của mã băm tri giác.
- **Kiểm soát tính hợp lệ của tham số:** Đảm bảo mức phân rã thỏa mãn điều kiện toán học:  
  $\text{LEVEL} \le \text{pywt.dwt\_max\_level}(\min(\text{shape}), \text{wavelet})$.
- **Nhận diện hiệu ứng biên giữa các họ Wavelet:**
  - Wavelet Haar cho kích thước $cA$ đúng chuẩn $8\times 8$.
  - Wavelet có bộ lọc dài hơn (db2: $10\times 10$, db4: $14\times 14$) sinh kích thước lớn hơn, đặt tiền đề cho bước lượng tử hóa cần resize về kích thước chuẩn.
- **Module độc lập & trực quan:** Hàm chạy ổn định với mọi ảnh trong tập dữ liệu và xuất đồ thị mẫu đẹp mắt.

---

## 5. How To Do (Hướng dẫn thực hiện)

### Các hàm cốt lõi trong `src/wavelet_features.py`:
```python
def wavelet_decompose(img: np.ndarray, wavelet=WAVELET, level=LEVEL, mode=MODE) -> list:
    """Chuẩn hóa ảnh về [0, 1], kiểm tra max_level, thực hiện pywt.wavedec2."""

def get_approx(coeffs: list) -> np.ndarray:
    """Trích xuất thành phần cA (LL) ở mức phân rã cao nhất (coeffs[0])."""

def get_wavelet_matrix(coeffs: list) -> Tuple[np.ndarray, list]:
    """Gộp các hệ số wavelet đa mức thành 1 ma trận 2D tổng hợp bằng pywt.coeffs_to_array."""

def visualize_decomposition(img: np.ndarray, wavelet=WAVELET, level=LEVEL, save_path=None) -> None:
    """Vẽ ảnh gốc và 4 băng tần (LL, LH, HL, HH) bằng Matplotlib, lưu vào results/."""

def print_wavelet_shapes(img: np.ndarray, wavelets=None, level=LEVEL) -> dict:
    """In bảng so sánh kích thước cA và max_level của các họ wavelet."""
```

### Câu lệnh thực thi và kiểm tra:
```bash
python -m src.wavelet_features
```
Kết quả hiển thị kích thước $cA$ của 5 họ wavelet và lưu file biểu đồ tại `results/wavelet_decomposition_sample.png`.
