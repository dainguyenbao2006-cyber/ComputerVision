# 07_NOTEBOOK_REPORT: Báo Cáo Tổng Hợp & Vấn Đáp Lý Thuyết

**Mã nguồn liên quan:** `notebooks/main.ipynb`, thư mục `results/`

---

## 1. Purpose (Mục tiêu)
- Xây dựng một Jupyter Notebook tổng hợp hoàn chỉnh (`notebooks/main.ipynb`) kết nối mạch lạc toàn bộ pipeline từ Bước 1 đến Bước 6 thành một báo cáo khoa học thị giác máy tính.
- Trực quan hóa toàn diện bằng hình ảnh và đồ thị cho từng bước thực nghiệm (mẫu cặp ảnh, phân rã wavelet, phân phối Hamming, đường cong ROC, ma trận nhầm lẫn, biểu đồ benchmark đa đường, demo tìm kiếm ảnh).
- Tổng hợp và trả lời chi tiết toàn bộ các câu hỏi vấn đáp lý thuyết trọng tâm phục vụ đánh giá và bảo vệ đồ án.

---

## 2. Input (Đầu vào)
- **Toàn bộ gói mã nguồn của dự án:** Các module trong `src/` (`config`, `dataset`, `wavelet_features`, `hashing`, `compare`, `evaluate`, `benchmark`, `search_app`).
- **Dữ liệu hình ảnh:** Các ảnh thực tế trong `data/images/` hoặc `data/raw/` và tập cặp ảnh `data/pairs.csv`.
- **Dữ liệu thực nghiệm đã xuất:** Các file trong `results/` (`pairs_with_distance.csv`, `metrics.csv`, `benchmark.csv`, `index.npz`,...).
- **Cấu hình môi trường:** Jupyter Notebook chạy trên kernel Python 3.10+ (đã cài đặt đầy đủ các thư viện trong `requirements.txt`).

---

## 3. Output (Đầu ra)
- **File Notebook hoàn chỉnh:**
  - `notebooks/main.ipynb` gồm các Markdown cell giải thích chi tiết bằng tiếng Việt và các Code cell đã được thực thi đầy đủ kết quả (outputs, tables, figures).
- **Bộ biểu đồ & bảng biểu phân tích:**
  - Hình ảnh trực quan hóa các cặp ảnh Similar vs Dissimilar.
  - Phân rã 4 băng tần Wavelet (LL, LH, HL, HH).
  - Biểu đồ Histogram khoảng cách Hamming của 2 nhóm nhãn.
  - Đường cong ROC với AUC hiển thị trong legend.
  - Ma trận nhầm lẫn Confusion Matrix tại ngưỡng tối ưu Youden's J.
  - Biểu đồ so sánh Multi-ROC benchmark.
  - Khung demo truy vấn ảnh trực quan Top-K.
- **Tài liệu trả lời 6 câu hỏi vấn đáp lý thuyết chuyên sâu:**
  - Cung cấp luận điểm khoa học vững chắc giải thích nguyên lý hoạt động của Wavelet và Perceptual Hashing.

---

## 4. Success Valuable (Tiêu chí thành công & Giá trị đạt được)
- **Khả năng thực thi hoàn hảo (Zero-Error Execution):**
  - Notebook hỗ trợ lệnh "Restart & Run All" chạy xuyên suốt từ cell đầu đến cell cuối mà không phát sinh bất kỳ ngoại lệ nào.
- **Tính khoa học & Trực quan cao:**
  - Mỗi đồ thị đều có tiêu đề (`title`), nhãn trục tọa độ rõ ràng (`xlabel`, `ylabel`), chú giải (`legend`) và thang màu (`colormap`) phù hợp.
  - Kết hợp hài hòa giữa giải thích lý thuyết bằng công thức toán học và kiểm chứng bằng code thực nghiệm.
- **Làm chủ kiến thức vấn đáp:**
  - Giúp người học tự tin trả lời bản chất các câu hỏi về: tại sao dùng LL, vai trò của median, ý nghĩa khoảng cách Hamming, bản chất độ nhạy/độ đặc hiệu, so sánh Haar vs Daubechies, và điểm yếu của hàm băm khi gặp biến đổi xoay/crop.

---

## 5. How To Do (Hướng dẫn thực hiện)

### Cấu trúc chuẩn 9 phần của `notebooks/main.ipynb`:
1. **Giới thiệu & Mục tiêu:** Tổng quan bài toán so sánh ảnh và sơ đồ pipeline.
2. **Cấu hình & Khởi tạo môi trường:** Import thư viện và load các hằng số từ `src.config`.
3. **Chuẩn bị dữ liệu (Dataset Preparation):** Hiển thị bảng dữ liệu `pairs.csv` và vẽ lưới ảnh so sánh các cặp Label 1 vs Label 0.
4. **Trích xuất đặc trưng Wavelet 2D:** Minh họa phân rã ảnh thành LL, LH, HL, HH và bảng kích thước $cA$ theo các họ wavelet.
5. **Tạo mã băm tri giác (Wavelet Hash):** In mã bit, chuỗi Hexadecimal và kiểm tra độ bền vững trước nhiễu.
6. **So sánh khoảng cách Hamming:** Vẽ histogram phân bố 2 nhóm và bảng thống kê khoảng cách nội bộ từng nhóm chủ đề.
7. **Đánh giá hiệu năng phân loại:** Quét ngưỡng tối ưu Youden's J, vẽ đường cong ROC, tính AUC, vẽ Confusion Matrix.
8. **Bài tập nâng cao:** Chạy bảng xếp hạng Benchmark đa cấu hình, vẽ biểu đồ Multi-ROC và demo tìm kiếm ảnh Top-K.
9. **Kết luận & Trả lời 6 câu hỏi vấn đáp lý thuyết.**

---

### Bộ câu hỏi & câu trả lời vấn đáp lý thuyết trọng tâm:

#### Câu 1: Vì sao dùng LL (low-frequency) để tạo hash? Vì sao bền với nhiễu?
- **Trả lời:** Băng tần LL ($cA$) là thành phần xấp xỉ tần số thấp, thu được sau khi đi qua bộ lọc thông thấp (low-pass filter) theo cả hai chiều ngang và dọc. Hầu hết năng lượng và thông tin cấu trúc ngữ nghĩa cốt lõi của bức ảnh (hình dáng, bố cục, phân bố khối) tập trung ở dải tần số thấp. Nhiễu ngẫu nhiên (Gaussian noise, Salt & pepper) và chi tiết hạt mịn là các tín hiệu có tần số cao, nằm chủ yếu ở các băng tần chi tiết LH, HL, HH. Khi lọc lấy LL, các nhiễu tần số cao này bị triệt tiêu tự nhiên, giúp mã băm sinh ra từ LL giữ nguyên sự ổn định.

#### Câu 2: Vì sao dùng Median làm ngưỡng lượng tử hoá?
- **Trả lời:** Trung vị (Median) chia tập hợp các hệ số $cA$ thành đúng hai nửa có số lượng phần tử bằng nhau ($50\%$ lớn hơn median và $50\%$ nhỏ hơn median). Điều này mang lại 2 lợi ích cốt lõi:
  1. *Tối đa hóa Entropy thông tin:* Mã băm có số lượng bit $0$ và bit $1$ cân bằng nhau ($\approx 32$ bit $0$ và $32$ bit $1$), tránh hiện tượng mã băm bị lệch toàn số 0 hoặc toàn số 1.
  2. *Bền vững trước Outliers (Giá trị ngoại lai):* Khác với giá trị trung bình (Mean) dễ bị kéo lệch bởi một vài điểm ảnh quá sáng hoặc quá tối (như đốm sáng cục bộ), Median là thống kê phi tham số có tính kháng nhiễu cực mạnh.

#### Câu 3: Khoảng cách Hamming đo gì? Vì sao chọn ngưỡng T như vậy?
- **Trả lời:** Khoảng cách Hamming đo số lượng vị trí bit mà tại đó hai vector nhị phân có giá trị khác nhau (tương đương với số bit 1 của phép toán XOR giữa 2 hash). Chọn ngưỡng $T$ thông qua chỉ số **Youden's J statistic** ($J = \text{Sensitivity} + \text{Specificity} - 1$) giúp cân bằng tối ưu giữa việc tránh bỏ sót ảnh tương tự (False Negative) và tránh nhận nhầm ảnh khác biệt (False Positive).

#### Câu 4: Sensitivity và Specificity khác nhau thế nào? Đường cong ROC cho biết điều gì?
- **Trả lời:**
  - *Sensitivity (Độ nhạy / Recall / TPR):* Khả năng thuật toán phát hiện đúng các cặp ảnh tương tự ($TP / (TP + FN)$).
  - *Specificity (Độ đặc hiệu / TNR):* Khả năng thuật toán từ chối đúng các cặp ảnh khác nhau ($TN / (TN + FP)$).
  - *Đường cong ROC:* Biểu diễn sự đánh đổi giữa True Positive Rate và False Positive Rate ($1 - \text{Specificity}$) trên mọi giá trị ngưỡng. Đường ROC càng uốn cong về góc trên bên trái và diện tích **AUC** càng tiệm cận $1.0$ chứng tỏ mô hình phân loại càng xuất sắc.

#### Câu 5: Wavelet Haar vs Daubechies (db2, db4): Khác nhau gì về kết quả?
- **Trả lời:**
  - Wavelet Haar sử dụng bộ lọc dạng xung chữ nhật bậc ngắn (độ dài 2), tính toán cực nhanh, bảo toàn tốt các biên cạnh sắc nét và kích thước $cA$ luôn khớp lũy thừa của 2.
  - Họ Daubechies (db2, db4) có hàm wavelet trơn hơn, có nhiều mô-men triệt tiêu (vanishing moments) hơn, giúp biểu diễn mượt mà các vùng chuyển tiếp gradient tự nhiên, mang lại độ chính xác phân loại cao nhưng thời gian tính toán nhỉnh hơn đôi chút.

#### Câu 6: Mã băm này yếu với biến đổi nào (xoay lớn, crop mạnh, lật ảnh)? Vì sao?
- **Trả lời:**
  - *Xoay góc lớn:* Biến đổi Wavelet 2D chuẩn sử dụng tích tensor của hai bộ lọc 1D theo trục tọa độ Decartes vuông góc (ngang và dọc). Khi ảnh bị xoay, năng lượng ở băng tần ngang (LH) sẽ chuyển dịch sang băng tần dọc (HL) hoặc chéo (HH), làm thay đổi đáng kể ma trận $cA$.
  - *Crop mạnh:* Cắt xén làm mất vùng biên và thay đổi vị trí tương đối của các đối tượng so với tâm ảnh, dẫn đến việc lượng tử hóa median của lưới ô bị lệch hoàn toàn.
  - *Lật ảnh (Flip):* Lật gương làm đảo ngược thứ tự các cột/hàng trong $cA$, dẫn đến khoảng cách Hamming tăng vọt lên gần $32$ bits.

---

### Câu lệnh mở Notebook:
```bash
jupyter notebook notebooks/main.ipynb
```
Chọn **Kernel $\rightarrow$ Restart & Run All** để kiểm tra tính toàn vẹn của toàn bộ báo cáo.
