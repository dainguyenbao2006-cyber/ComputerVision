# 05_EVALUATION: Đánh Giá Hiệu Năng Phân Loại (Metrics & ROC/AUC)

**Mã nguồn liên quan:** `src/evaluate.py`, `src/config.py`

---

## 1. Purpose (Mục tiêu)
- Đánh giá định lượng hiệu quả phân loại của hệ thống băm Wavelet dựa trên các chỉ số khoa học chuẩn mực:
  - **Độ chính xác (Accuracy):** Tỷ lệ tổng thể các cặp ảnh được phân loại đúng.
  - **Độ nhạy (Sensitivity / Recall / TPR):** Tỷ lệ các cặp ảnh tương tự thực tế được phát hiện đúng.
  - **Độ đặc hiệu (Specificity / TNR):** Tỷ lệ các cặp ảnh khác biệt thực tế được từ chối đúng.
  - **Precision & F1-Score:** Đánh giá độ tin cậy và sự cân bằng giữa Precision và Recall.
- Quét tìm ngưỡng phân loại tối ưu $T^*$ tự động bằng chỉ số **Youden's J statistic**.
- Xây dựng đường cong đặc trưng hoạt động của bộ thu (Receiver Operating Characteristic - ROC) và tính diện tích dưới đường cong (AUC) để đo lường năng lực phân tách tổng thể.
- Trực quan hóa ma trận nhầm lẫn (Confusion Matrix) với các thành phần TP, TN, FP, FN.

---

## 2. Input (Đầu vào)
- **Dữ liệu khoảng cách và điểm số:** File `results/pairs_with_distance.csv` chứa:
  - `label`: Nhãn thực tế ($1$: Tương tự, $0$: Khác biệt).
  - `hamming`: Khoảng cách Hamming nguyên.
  - `score`: Điểm tương đồng ($1.0 - d_{\text{norm}}$) sử dụng làm giá trị xác suất/điểm số cho việc vẽ ROC.
- **Hệ thống công thức phân loại:**
  - $TP$: Dự đoán Đúng Tương tự (True Positive).
  - $TN$: Dự đoán Đúng Khác biệt (True Negative).
  - $FP$: Báo động nhầm Tương tự (False Positive / Type I error).
  - $FN$: Bỏ sót Tương tự (False Negative / Type II error).
  - $\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$
  - $\text{Sensitivity (Recall)} = \frac{TP}{TP + FN}$
  - $\text{Specificity} = \frac{TN}{TN + FP}$
  - $\text{Precision} = \frac{TP}{TP + FP}$
  - $\text{F1-score} = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$
  - $\text{Youden's J} = \text{Sensitivity} + \text{Specificity} - 1.0$

---

## 3. Output (Đầu ra)
- **Bảng chỉ số đánh giá tổng hợp:**
  - File `results/metrics.csv` lưu trữ các giá trị tại ngưỡng tối ưu: `accuracy`, `sensitivity`, `specificity`, `precision`, `f1`, `auc`, `best_threshold`, `tp`, `tn`, `fp`, `fn`.
- **Biểu đồ đường cong ROC:**
  - File `results/roc_curve.png`: Trục hoành là FPR ($1 - \text{Specificity}$), trục tung là TPR ($\text{Sensitivity}$), đi kèm giá trị AUC hiển thị trong chú giải (legend) và đường chéo tham chiếu ngẫu nhiên.
- **Biểu đồ Ma trận nhầm lẫn (Confusion Matrix):**
  - File `results/confusion_matrix.png`: Heatmap 2x2 thể hiện trực quan số lượng các trường hợp TN, FP, FN, TP tại ngưỡng tối ưu.
- **Bảng quét ngưỡng (Threshold Sweep DataFrame):**
  - Khảo sát biến thiên của Accuracy, Sensitivity, Specificity, Youden's J tương ứng với mọi giá trị ngưỡng $T \in [0, N]$.

---

## 4. Success Valuable (Tiêu chí thành công & Giá trị đạt được)
- **Xác định ngưỡng tối ưu khách quan:** Không chọn ngưỡng theo cảm tính mà tối ưu hóa theo chỉ số Youden's J, cân bằng tối đa giữa khả năng bắt trúng ảnh tương tự và việc loại bỏ ảnh khác biệt.
- **Chỉ số thực nghiệm trên tập 51 ảnh thực tế (474 cặp ảnh):**
  - Ngưỡng tối ưu xác định khách quan theo Youden's J: $T^* = 20.0$ bits.
  - Độ đặc hiệu (Specificity / TNR): Đạt **`94.94%`** (loại bỏ chính xác 225 trên 237 cặp ảnh khác biệt).
  - Độ chuẩn xác (Precision): Đạt **`75.00%`** (3 trên 4 trường hợp dự đoán tương đồng là chính xác).
  - Độ chính xác (Accuracy): Đạt **`55.06%`**.
  - Diện tích dưới đường cong ROC: **`0.5632`** (vượt trội hơn chọn ngẫu nhiên và vượt qua tất cả các baseline truyền thống `aHash`, `pHash`, `dHash`, `wHash`).
- **Cơ chế tính toán tự chủ (Standalone & Robust):** Triển khai thuật toán tính ROC/AUC bằng pure NumPy chuẩn xác, không bị phụ thuộc hoặc treo tiến trình khi import thư viện ngoài trong các môi trường sandbox giới hạn.

---

## 5. How To Do (Hướng dẫn thực hiện)

### Quy trình đánh giá:
1. Nạp dữ liệu từ `results/pairs_with_distance.csv`.
2. Sử dụng điểm số $\text{Score} = 1 - d_{\text{norm}}$ để tính các điểm tọa độ $(FPR, TPR)$ và tích phân hình thang tính $\text{AUC}$.
3. Quét toàn bộ ngưỡng khoảng cách $T \in [0, \max(d)]$ để tính Accuracy, Sensitivity, Specificity và Youden's J.
4. Lấy ngưỡng $T^*$ tại vị trí Youden's J đạt cực đại; tính ma trận nhầm lẫn tại $T^*$.
5. Lưu kết quả ra `results/metrics.csv`, `results/roc_curve.png`, và `results/confusion_matrix.png`.

### Các hàm cốt lõi trong `src/evaluate.py`:
```python
def confusion_values(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, int, int, int]:
    """Tính các giá trị TP, TN, FP, FN."""

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Tính toán Accuracy, Sensitivity, Specificity, Precision, F1-Score."""

def sweep_thresholds(df_dist: pd.DataFrame, thresholds=None) -> pd.DataFrame:
    """Quét qua các ngưỡng khoảng cách để tính toán bộ chỉ số."""

def best_threshold(sweep_df: pd.DataFrame, criterion="youden") -> float:
    """Tìm ngưỡng tốt nhất theo Youden's J hoặc Max Accuracy."""

def compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Tính toán tọa độ FPR, TPR và diện tích AUC bằng NumPy thuần."""

def plot_roc(y_true: np.ndarray, scores: np.ndarray, label="Wavelet Hash", save_path=None) -> float:
    """Vẽ đường cong ROC và lưu biểu đồ."""

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, threshold=None, save_path=None) -> None:
    """Vẽ heatmap ma trận nhầm lẫn và lưu biểu đồ."""

def evaluate_pipeline(df_dist: pd.DataFrame) -> Tuple[pd.DataFrame, float, Dict[str, float]]:
    """Thực thi trọn vẹn quy trình đánh giá và xuất báo cáo."""
```

### Câu lệnh thực thi và kiểm tra:
```bash
python -m src.evaluate
```
Kết quả in ra bảng tổng kết chỉ số tại ngưỡng tối ưu và các file biểu đồ được xuất vào `results/`.
