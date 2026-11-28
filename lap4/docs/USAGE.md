# Hướng dẫn sử dụng (Usage Guide)

Tài liệu hướng dẫn chi tiết quy trình vận hành hệ thống nhận diện khuôn mặt: từ bước đăng ký mẫu khuôn mặt người dùng (Enrollment) đến bước thực thi nhận diện thời gian thực từ webcam (Real-time Recognition).

---

## 1. Purpose

- Hướng dẫn người dùng thao tác thực tế với hai chức năng chính của dự án:
  1. Đăng ký thông tin và mẫu khuôn mặt của một hoặc nhiều người vào cơ sở dữ liệu (`register.py`).
  2. Bật webcam để nhận diện khuôn mặt theo thời gian thực và phân loại `Matched` / `Unknown` theo ngưỡng tương đồng cosine (`recognize.py`).
- Cung cấp kịch bản kiểm thử mẫu (Test Cases) nhằm hỗ trợ việc đánh giá độ chính xác, phân tích hành vi mô hình khi làm báo cáo hoặc vấn đáp bài tập lớn.

---

## 2. Input

- **Quy trình Đăng ký khuôn mặt (`register.py`)**:
  - Tên hoặc mã định danh của người cần đăng ký: tham số bắt buộc `--name <Tên>`.
  - Số lượng ảnh mẫu cần thu thập: tham số tùy chọn `--num-samples <số_lượng>` (mặc định là `5`).
  - Chỉ số cổng webcam: tham số `--camera <index>` (mặc định là `0`).
  - Hình ảnh khuôn mặt của người đăng ký trước ống kính camera.
- **Quy trình Nhận diện thời gian thực (`recognize.py`)**:
  - Cơ sở dữ liệu đặc trưng đã đăng ký: tệp [`data/embeddings.npz`](file:///d:/computerevisionincholl/lap4/data/embeddings.npz).
  - Ngưỡng tương đồng Cosine: tham số `--threshold <giá_trị>` (mặc định là `0.7`).
  - Bước nhảy khung hình: tham số `--frame-skip <số_frame>` (mặc định là `1`).
  - Luồng video trực tiếp từ webcam chứa khuôn mặt người dùng hoặc người lạ.

---

## 3. Output

- **Kết quả Đăng ký**:
  - Tệp cơ sở dữ liệu `data/embeddings.npz` lưu trữ các vector đặc trưng $(K, 512)$ gắn liền với tên đối tượng.
  - Thông báo thành công và tổng số lượng mẫu đã lưu trên màn hình console.
- **Kết quả Nhận diện trực quan**:
  - Cửa sổ luồng video thời gian thực từ webcam được vẽ chú thích:
    | Trường hợp | Màu khung Bounding Box | Nội dung nhãn (Label) |
    |---|---|---|
    | Cosine Similarity $> 0.7$ | **Xanh lá** (`(0, 255, 0)`) | `Matched: [Tên] ([Điểm])` |
    | Cosine Similarity $\le 0.7$ | **Đỏ** (`(0, 0, 255)`) | `Unknown ([Điểm])` |
  - Thanh trạng thái HUD phía trên màn hình hiển thị: chỉ số FPS thực tế, ngưỡng Threshold đang dùng, tổng số người trong database và hướng dẫn phím bấm.

---

## 4. Success_valuable

- **Tiêu chí định lượng**:
  - Quá trình đăng ký thu thập đủ $100\%$ số lượng mẫu chỉ định mà không bị dừng đột ngột.
  - Phân loại chính xác tuyệt đối theo ngưỡng $0.7$:
    - Người đã đăng ký khi nhìn vào camera đạt similarity từ $0.75$ đến $0.95$ $\implies$ nhãn `Matched`.
    - Người lạ hoặc vật thể giả khuôn mặt đạt similarity $< 0.60$ $\implies$ nhãn `Unknown`.
  - Tốc độ tương tác mượt mà, phím `SPACE` chụp mẫu và phím `q` thoát cửa sổ phản hồi ngay lập tức.
- **Giá trị mang lại**:
  - Cung cấp trải nghiệm nhận diện thời gian thực trực quan, minh bạch với đầy đủ điểm số tương đồng.
  - Dữ liệu đăng ký được tổ chức gọn nhẹ trong một tệp `.npz`, thuận tiện cho việc sao lưu hoặc di chuyển giữa các máy.

---

## 5. How to do

Trước khi thực hiện các bước dưới đây, hãy đảm bảo bạn đã kích hoạt môi trường ảo:
```powershell
.\venv\Scripts\activate
```

### Bước 1: Đăng ký khuôn mặt người mới (Enrollment)
Chạy lệnh đăng ký với tên của bạn (ví dụ: `NguyenVanA`):
```powershell
python src/register.py --name "NguyenVanA" --num-samples 5
```

**Thao tác trong lúc đăng ký:**
- Đặt khuôn mặt vào giữa khung hình webcam sao cho xuất hiện khung màu xanh lá bao quanh mặt.
- Nhấn phím **`SPACE`** để chụp 1 mẫu. Lặp lại cho đến khi đủ 5 mẫu.
- Để embedding bao quát tốt các điều kiện thực tế, hãy thay đổi nhẹ:
  - Mẫu 1: Nhìn thẳng, nét mặt bình thường.
  - Mẫu 2: Hơi nghiêng sang trái 10–15°.
  - Mẫu 3: Hơi nghiêng sang phải 10–15°.
  - Mẫu 4: Cười hoặc thay đổi biểu cảm.
  - Mẫu 5: Nhìn hơi ngửa hoặc cúi nhẹ.
- Nhấn **`q`** nếu muốn hủy bỏ quá trình đăng ký.

### Bước 2: Khởi chạy nhận diện thời gian thực (Real-time Recognition)
Khởi chạy chương trình nhận diện với cấu hình mặc định:
```powershell
python src/recognize.py
```

**Các tùy chọn dòng lệnh nâng cao:**
```powershell
# Chạy với camera phụ (index 1) và ngưỡng 0.75
python src/recognize.py --camera 1 --threshold 0.75

# Chạy trên CPU với chế độ bỏ qua khung hình (frame-skip) để tăng FPS
python src/recognize.py --frame-skip 2
```
- Nhấn phím **`q`** khi đang focus vào cửa sổ video để dừng chương trình.

### Bước 3: Ma trận kịch bản kiểm thử mẫu (Test Cases)

| STT | Kịch bản kiểm thử | Hành động thực hiện | Kết quả kỳ vọng | Ý nghĩa đánh giá |
|---|---|---|---|---|
| 1 | **Chính chủ, nhìn thẳng** | Người đã đăng ký nhìn trực diện camera ở khoảng cách 50–70cm | Khung xanh lá `Matched`, similarity $\approx 0.80 - 0.95$ | Độ chính xác nhận diện chuẩn (True Positive) |
| 2 | **Chính chủ, nghiêng đầu** | Người đã đăng ký nghiêng đầu góc $20^\circ - 30^\circ$ | `Matched` hoặc `Unknown` (similarity giảm nhẹ) | Đánh giá độ chịu lỗi góc mặt của FaceNet |
| 3 | **Người lạ (chưa đăng ký)** | Người khác ngồi trước camera | Khung đỏ `Unknown`, similarity $< 0.60$ | Khả năng từ chối người lạ (True Negative) |
| 4 | **Ảnh trên điện thoại** | Mở ảnh chân dung của người đã đăng ký trên smartphone đưa trước camera | `Matched` (mô hình nhận ảnh 2D) | Xác nhận hành vi hệ thống chưa có Liveness Detection |
| 5 | **Môi trường ánh sáng yếu** | Tắt bớt đèn phòng hoặc che bớt sáng | Similarity giảm nhẹ so với bình thường | Kiểm tra độ nhạy cảm của MTCNN với ánh sáng |
| 6 | **Không có khuôn mặt** | Che kín camera hoặc không có ai trong khung hình | Không hiển thị bounding box, không báo lỗi | Kiểm tra khả năng xử lý frame rỗng |
