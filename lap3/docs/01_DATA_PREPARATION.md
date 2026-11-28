# 01_DATA_PREPARATION: Chuẩn Bị Dữ Liệu & Ghép Cặp Ảnh Theo Nhóm Thực Tế

**Mã nguồn liên quan:** `src/dataset.py`, `src/config.py`

---

## 1. Purpose (Mục tiêu)
- Xây dựng tập dữ liệu thực nghiệm chân thực, hoàn toàn dựa trên các ảnh thực tế người dùng thu thập trong `data/images/`, loại bỏ hoàn toàn việc dùng 1 ảnh rồi biến đổi nhân tạo thành nhiều ảnh để ghép cặp.
- Phân nhóm 51 ảnh thực tế thành **5 chủ đề tự nhiên** (Semantic Categories):
  1. `landscape`: Phong cảnh thiên nhiên Việt Nam (Hà Giang, Na Hang, vịnh Hạ Long, ruộng bậc thang).
  2. `sports_balls`: Các loại bóng thể thao (bóng đá, bóng chuyền, bóng bàn, bóng bầu dục, bóng chày,...).
  3. `animals`: Động vật hoang dã & thú cưng (báo, hổ, vẹt, thỏ, mèo, voi, gấu trúc,...).
  4. `food`: Ẩm thực & món ăn (hotdog, bắp ngô, dưa chuột, lẩu, pizza, sốt bơ,...).
  5. `household_objects`: Vật dụng & công cụ gia đình (khay đựng, đèn, ốc vít, giá sách, khăn tắm,...).
- Tạo tập cặp ảnh đánh giá nhị phân cân bằng hoàn hảo ($50\% - 50\%$):
  - **Cặp tương tự ($Label = 1$):** Hai bức ảnh thực tế khác nhau ($A \neq B$) cùng thuộc một nhóm chủ đề.
  - **Cặp không tương tự ($Label = 0$):** Hai bức ảnh thực tế thuộc hai nhóm chủ đề khác nhau.

---

## 2. Input (Đầu vào)
- **Tập ảnh thực tế:**
  - Đặt trong thư mục `data/images/` (hoặc `data/raw/`): 51 tệp ảnh với các định dạng `.jfif`, `.webp`, `.jpg`, `.png`.
- **Phân nhóm nhãn chủ đề theo danh sách:**
  - `landscape` (10 ảnh): `phong-canh-viet-nam-ha-*`, `na-hang-terraced-fields-*`.
  - `sports_balls` (12 ảnh): `images.jfif`, `images (1).jfif` đến `images (9).jfif`, `images (28).jfif`, `source_bruno_10.jpg`.
  - `animals` (10 ảnh): `images (10).jfif` đến `images (19).jfif`.
  - `household_objects` (9 ảnh): `images (20).jfif` đến `images (27).jfif`, `images (29).jfif`.
  - `food` (10 ảnh): `images (30).jfif` đến `images (39).jfif`.
- **Cấu hình siêu tham số (`src/config.py`):**
  - `IMG_SIZE = 256`: Resize ảnh xám về kích thước chuẩn hóa $256 \times 256$.
  - `PAIRS_PATH = data/pairs.csv`: Đường dẫn lưu trữ tập cặp dữ liệu.
  - `SEED = 42`: Cố định bộ sinh số ngẫu nhiên để đảm bảo tính tái lập.

---

## 3. Output (Đầu ra)
- **Tệp dữ liệu cặp ảnh (`data/pairs.csv`):**
  - Gồm tổng cộng **474 cặp ảnh** được phân bố cân bằng tuyệt đối:
    - **237 cặp tương tự ($Label = 1$):**
      - `sports_balls`: $12 \times 11 / 2 = 66$ cặp.
      - `animals`: $10 \times 9 / 2 = 45$ cặp.
      - `food`: $10 \times 9 / 2 = 45$ cặp.
      - `landscape`: $10 \times 9 / 2 = 45$ cặp.
      - `household_objects`: $9 \times 8 / 2 = 36$ cặp.
    - **237 cặp không tương tự ($Label = 0$):** Lấy mẫu ngẫu nhiên không hoàn lại giữa các ảnh thuộc hai nhóm chủ đề khác nhau.
  - Các cột dữ liệu trong `pairs.csv`:
    - `img1`: Đường dẫn tuyệt đối đến ảnh thứ nhất.
    - `img2`: Đường dẫn tuyệt đối đến ảnh thứ hai.
    - `label`: Nhãn nhị phân ($1$ nếu cùng nhóm, $0$ nếu khác nhóm).
    - `transform`: Tên quan hệ (ví dụ: `same_sports_balls`, `diff_landscape_food`).
    - `category1`, `category2`: Tên danh mục của `img1` và `img2`.

---

## 4. Success Valuable (Tiêu chí thành công & Giá trị đạt được)
- **100% Ảnh thực tế, không sinh ảnh nhân tạo:** Khắc phục hoàn toàn lỗi sinh ảnh biến đổi từ 1 ảnh đơn lẻ; mỗi cặp ảnh gồm hai thực thể độc lập từ đời thực.
- **Tính cân bằng mẫu hoàn hảo:** 237 cặp nhãn 1 và 237 cặp nhãn 0 giúp loại trừ thiên lệch (bias) trong tính toán Accuracy, ROC AUC và F1-score.
- **Không có cặp trùng lặp sai lệch:** Loại bỏ tuyệt đối các cặp tự thân $(A, A)$ trong tập đánh giá.
- **Tính tái lập (Reproducibility):** Khởi tạo bộ sinh ngẫu nhiên với `SEED = 42` đảm bảo kết quả sinh dữ liệu đồng nhất ở mọi môi trường kiểm thử.

---

## 5. How To Do (Hướng dẫn thực hiện)

### Các hàm cốt lõi trong `src/dataset.py`:
```python
def load_image(path: Union[str, Path], size: int = IMG_SIZE) -> np.ndarray:
    """Đọc ảnh hỗ trợ Unicode an toàn, chuyển ảnh xám, resize về 256x256, trả về mảng float32 [0, 255]."""

def get_image_category(image_path: Union[str, Path]) -> str:
    """Ánh xạ tên file ảnh vào đúng 1 trong 5 nhóm chủ đề: landscape, sports_balls, animals, food, household_objects."""

def get_raw_images(raw_dir: Union[str, Path] = RAW_DIR) -> List[Path]:
    """Quét và tải danh sách toàn bộ 51 tệp ảnh thực tế trong data/images/."""

def build_pairs(raw_dir=RAW_DIR, aug_dir=AUG_DIR, pairs_path=PAIRS_PATH, seed=SEED) -> pd.DataFrame:
    """
    1. Nhóm các ảnh thực tế theo 5 danh mục chủ đề.
    2. Tạo toàn bộ các cặp ảnh cùng danh mục (Label = 1, tổng cộng 237 cặp).
    3. Lấy mẫu ngẫu nhiên các cặp ảnh khác danh mục (Label = 0, đúng 237 cặp).
    4. Trộn ngẫu nhiên (shuffle) và lưu vào data/pairs.csv.
    """
```

### Câu lệnh thực thi và kiểm tra:
```bash
python -m src.dataset
```
Kết quả in ra bảng tổng kết:
```
Total raw user images:  51
Total pairs generated:  474
Similar pairs (1):      237
Dissimilar pairs (0):   237
Saved pairs to: data/pairs.csv
```
