# 03_HASH_GENERATION: Tạo Mã Băm Tri Giác (Wavelet Perceptual Hashing)

**Mã nguồn liên quan:** `src/hashing.py`, `src/config.py`

---

## 1. Purpose (Mục tiêu)
- Thiết kế thuật toán băm tri giác (Perceptual Hashing) dựa trên ma trận hệ số Wavelet 2D đã được lượng tử hoá (Quantization).
- Rút gọn nội dung ảnh phức tạp thành một chuỗi nhị phân ngắn gọn (64 bit hoặc 192/256 bit) mà vẫn giữ được đặc trưng nhận diện ngữ nghĩa của ảnh.
- Triệt tiêu thành phần một chiều (DC Suppression: gán $cA[0, 0] = 0$) để loại bỏ độ sáng trung bình toàn cục, tăng cường khả năng miễn nhiễm trước sự thay đổi chiếu sáng và tương phản.
- Cung cấp các biến thể lượng tử hóa đa dạng (Median, Mean, Multiband, Sign) và bộ mã hóa/giải mã Hexadecimal phục vụ lưu trữ và truyền tải.

---

## 2. Input (Đầu vào)
- **Hình ảnh đầu vào:** Ảnh xám 2D (hoặc đường dẫn tới file ảnh cần băm).
- **Tham số cấu hình từ `src/config.py`:**
  - `WAVELET = "haar"`
  - `LEVEL = 5`
  - `HASH_SIDE = 8`: Kích thước cạnh ma trận băm chuẩn hóa ($8\times 8 = 64$ bits).
  - `DEFAULT_METHOD = "median"`: Chiến lược lượng tử hóa mặc định.
  - `REMOVE_DC = True`: Cờ bật triệt tiêu thành phần DC.
- **Tập các phương pháp lượng tử hóa hỗ trợ:**

| Tên phương pháp | Băng tần sử dụng | Cơ chế tạo bit nhị phân |
|---|---|---|
| `median` (Mặc định) | Băng tần xấp xỉ $cA$ (LL) | $\text{bit} = 1$ nếu $cA > \text{median}(cA)$, ngược lại $0$ |
| `mean` | Băng tần xấp xỉ $cA$ (LL) | $\text{bit} = 1$ nếu $cA > \text{mean}(cA)$, ngược lại $0$ |
| `multiband` | Ghép 3 băng tần LL + LH + HL | Lượng tử hóa từng băng tần theo median rồi nối chuỗi (192 bits) |
| `sign` | Các băng chi tiết $(cH + cV + cD)/3$ | $\text{bit} = 1$ nếu hệ số $> 0$, ngược lại $0$ |

---

## 3. Output (Đầu ra)
- **Vector mã băm nhị phân:**
  - Mảng 1D kiểu boolean/uint8 (`np.ndarray`) có độ dài $64$ bits (với $8\times 8$) hoặc $192$ bits (với multiband).
- **Chuỗi Hexadecimal:**
  - Chuỗi Hex 16 ký tự (với 64 bits) đại diện cho mã băm (ví dụ: `000004d8cfffffa7`).
- **Bảng bộ nhớ đệm (Hash Cache):**
  - Dictionary `{image_path: hash_array}` lưu trữ mã băm của từng ảnh duy nhất trong tập dữ liệu để tránh tính toán trùng lặp.

---

## 4. Success Valuable (Tiêu chí thành công & Giá trị đạt được)
- **Tính đối xứng & Tự thân:** Khoảng cách Hamming giữa ảnh gốc và chính nó bắt buộc phải bằng $0$ ($d(h, h) = 0$).
- **Kháng nhiễu xuất sắc:** Ảnh gốc và ảnh biến đổi nhẹ (nhiễu, làm mờ, nén JPEG, thay đổi độ sáng) có mã băm gần nhau (khoảng cách Hamming từ $0$ đến $2$ bits).
- **Cân bằng Entropy thông tin:** Phương pháp Median đảm bảo số lượng bit $0$ và bit $1$ luôn xấp xỉ $50\% - 50\%$ ($\approx 32$ bit $1$ và $32$ bit $0$), tránh hiện tượng mã băm bị suy biến (toàn 0 hoặc toàn 1).
- **Linh hoạt & Tái sử dụng:** Hỗ trợ tùy biến `wavelet`, `hash_side`, `method` thông qua tham số gọi hàm mà không hard-code.

---

## 5. How To Do (Hướng dẫn thực hiện)

### Thuật toán chính tạo Wavelet Hash (LL-based):
1. **Tiền xử lý:** Nạp ảnh xám, đưa về kích thước $256\times 256$, chuẩn hóa $[0, 1]$.
2. **Biến đổi DWT:** Thực hiện `wavedec2` với $LEVEL=5$ mức $\rightarrow$ trích xuất $cA$ (LL).
3. **Triệt tiêu DC:** Gán $cA[0, 0] = 0.0$ nếu `remove_dc=True`.
4. **Chuẩn hóa kích thước:** Resize $cA$ về đúng kích thước `(HASH_SIDE, HASH_SIDE)` (mặc định $8\times 8$) bằng `cv2.INTER_AREA`.
5. **Lượng tử hóa:** So sánh với ngưỡng trung vị:
   $$\text{bit}_{i,j} = \begin{cases} 1 & \text{nếu } cA_{i,j} > \text{median}(cA) \\ 0 & \text{ngược lại} \end{cases}$$
6. **Đóng gói:** Duỗi phẳng (flatten) thành vector nhị phân 64 bit, có thể mã hóa sang chuỗi Hex bằng `np.packbits`.

### Các hàm cốt lõi trong `src/hashing.py`:
```python
def wavelet_hash(img, wavelet=WAVELET, level=LEVEL, hash_side=HASH_SIDE, method=DEFAULT_METHOD, remove_dc=REMOVE_DC) -> np.ndarray:
    """Tạo mã băm nhị phân 1D dựa trên wavelet đa mức và lượng tử hoá."""

def hash_to_hex(h: np.ndarray) -> str:
    """Chuyển đổi vector bit nhị phân thành chuỗi Hexadecimal 16 ký tự."""

def hex_to_hash(hex_str: str, n_bits: int) -> np.ndarray:
    """Tái tạo vector bit nhị phân từ chuỗi Hexadecimal."""

def compute_hashes(df_pairs: pd.DataFrame, **hash_kwargs) -> Dict[str, np.ndarray]:
    """Tính toán hash duy nhất 1 lần cho mỗi ảnh trong df_pairs và cache vào dict."""
```

### Câu lệnh thực thi và kiểm tra:
```bash
python -m src.hashing
```
Kết quả hiển thị chuỗi bit nhị phân, mã Hex, xác nhận kiểm tra $d(h, h) = 0$ và độ chênh lệch rất nhỏ giữa ảnh gốc và ảnh bị làm mờ/nhiễu.
