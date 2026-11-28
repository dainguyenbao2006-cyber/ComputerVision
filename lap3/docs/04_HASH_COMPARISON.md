# 04_HASH_COMPARISON: So Sánh Mã Băm Bằng Khoảng Cách Hamming

**Mã nguồn liên quan:** `src/compare.py`, `src/config.py`

---

## 1. Purpose (Mục tiêu)
- Đo lường và đánh giá mức độ tương đồng giữa các cặp hình ảnh thông qua **khoảng cách Hamming** giữa các mã băm nhị phân tương ứng.
- Phân tích sự phân bố khoảng cách của nhóm cặp ảnh tương đồng cùng chủ đề ($Label = 1$) so với nhóm cặp ảnh khác chủ đề ($Label = 0$).
- Khảo sát định lượng khoảng cách Hamming trung bình nội bộ của từng nhóm chủ đề thực tế (`sports_balls`, `landscape`, `food`, `household_objects`, `animals`).
- Thiết lập quy tắc quyết định phân loại nhị phân dựa trên ngưỡng khoảng cách $T$.

---

## 2. Input (Đầu vào)
- **Tập cặp ảnh:** File `data/pairs.csv` chứa danh sách các cặp ảnh (`img1`, `img2`, `label`, `transform`).
- **Từ điển mã băm (Hash Cache):** Dictionary ánh xạ đường dẫn ảnh sang vector mã băm nhị phân đã tính toán từ Bước 3 (`compute_hashes`).
- **Các công thức toán học đo lường:**
  - **Khoảng cách Hamming:**
    $$d(h_1, h_2) = \sum_{i=1}^{N} (h_1[i] \oplus h_2[i]) = \text{np.count\_nonzero}(h_1 \neq h_2)$$
  - **Khoảng cách chuẩn hóa:**
    $$d_{\text{norm}} = \frac{d(h_1, h_2)}{N} \in [0.0, 1.0]$$
  - **Điểm tương đồng (Similarity Score):**
    $$\text{Score} = 1.0 - d_{\text{norm}} \in [0.0, 1.0]$$

---

## 3. Output (Đầu ra)
- **Bảng dữ liệu khoảng cách:**
  - File `results/pairs_with_distance.csv` bổ sung thêm các cột:
    - `hamming`: Khoảng cách Hamming nguyên ($0 \le d \le N$).
    - `hamming_norm`: Khoảng cách chuẩn hóa $[0, 1]$.
    - `score`: Điểm tương đồng $[0, 1]$.
- **Biểu đồ phân phối khoảng cách:**
  - File hình ảnh `results/distance_distribution.png`: Biểu đồ Histogram so sánh phân bố khoảng cách giữa nhóm $Label=1$ và nhóm $Label=0$.
- **Bảng thống kê theo từng loại biến đổi:**
  - Bảng tổng hợp số lượng, khoảng cách trung bình (`mean_hamming`), độ lệch chuẩn (`std_hamming`), khoảng cách min/max và điểm tương đồng trung bình của từng nhóm biến đổi.

---

## 4. Success Valuable (Tiêu chí thành công & Giá trị đạt được)
- **Kiểm định thuộc tính khoảng cách:**
  - Tính phản xạ: $d(h, h) = 0$.
  - Tính đối xứng: $d(h_1, h_2) = d(h_2, h_1)$.
- **Độ phân tách phân bố trên dữ liệu thực tế:**
  - Nhóm cặp cùng chủ đề ($Label=1$) có khoảng cách dịch chuyển rõ rệt về phía nhỏ hơn: `sports_balls` trung bình **$25.9$ bits** (thấp nhất **$8$ bits**), `landscape` trung bình **$28.9$ bits** (thấp nhất **$10$ bits**).
  - Nhóm cặp khác chủ đề ($Label=0$) có khoảng cách tập trung quanh giá trị ngẫu nhiên lý thuyết ($32$ bits).
  - Tại khoảng cách $\le 20$ bits, mô hình đạt độ đặc hiệu lên tới **$94.94\%$** và độ chuẩn xác **$75.00\%$**.
- **Đặc trưng theo từng nhóm chủ đề:**
  - Nhóm bóng thể thao (`sports_balls`) có khoảng cách nhỏ nhất nhờ tính đồng nhất hình học của khối cầu và bố cục trung tâm.
  - Nhóm phong cảnh (`landscape`) có khoảng cách thấp tiếp theo nhờ chia sẻ đường chân trời và dải màu đồi núi tự nhiên.

---

## 5. How To Do (Hướng dẫn thực hiện)

### Quy tắc phân loại dự đoán:
- Với một ngưỡng khoảng cách $T$:
  $$\hat{y} = \begin{cases} 1 & \text{nếu } d \le T \\ 0 & \text{ngược lại} \end{cases}$$

### Các hàm cốt lõi trong `src/compare.py`:
```python
def hamming_distance(h1: np.ndarray, h2: np.ndarray) -> int:
    """Tính số lượng vị trí bit khác nhau giữa hai vector boolean cùng độ dài."""

def normalized_hamming(h1: np.ndarray, h2: np.ndarray) -> float:
    """Khoảng cách Hamming chia cho tổng số bits."""

def compute_pair_distances(df_pairs: pd.DataFrame, hashes: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Tính toán d, d_norm, score cho toàn bộ các hàng trong df_pairs."""

def predict(df_dist: pd.DataFrame, threshold: float, use_normalized: bool = False) -> np.ndarray:
    """Dự đoán nhãn (1 nếu distance <= threshold, ngược lại 0)."""

def plot_distance_histogram(df_dist: pd.DataFrame, save_path=None) -> None:
    """Vẽ biểu đồ histogram phân phối khoảng cách của hai nhóm nhãn 1 và nhãn 0."""

def get_transform_statistics(df_dist: pd.DataFrame) -> pd.DataFrame:
    """Nhóm các cặp tương tự theo transform và tính thống kê mean/std/min/max."""
```

### Câu lệnh thực thi và kiểm tra:
```bash
python -m src.compare
```
Kết quả in ra xác nhận pass các kiểm tra assert, xuất file `results/pairs_with_distance.csv`, biểu đồ `results/distance_distribution.png` và bảng phân tích độ bền theo từng loại biến đổi.
