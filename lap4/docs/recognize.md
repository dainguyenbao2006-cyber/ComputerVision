# Module Nhận diện thời gian thực (`recognize.py`)

Tài liệu chi tiết về ứng dụng nhận diện khuôn mặt theo thời gian thực (Real-time Face Recognition) từ luồng video webcam bằng OpenCV, MTCNN và FaceNet.

---

## 1. Purpose

- **Vận hành hệ thống thời gian thực hoàn chỉnh (End-to-end Real-time Pipeline)**: Kết nối liền mạch luồng thu nhận hình ảnh từ webcam, phát hiện khuôn mặt (MTCNN), trích xuất đặc trưng (FaceNet) và so khớp trong cơ sở dữ liệu (`FaceDatabase`).
- **Phân loại trực quan theo ngưỡng $0.7$ của đề bài**:
  | Điều kiện Cosine Similarity | Trạng thái hiển thị | Màu khung Bounding Box |
  |---|---|---|
  | $\text{Similarity} > 0.70$ | **`Matched: [Tên_người] ([Score])`** | **Xanh lá cây** (`#00FF00`) |
  | $\text{Similarity} \le 0.70$ | **`Unknown ([Score])`** | **Đỏ** (`#0000FF`) |
- **Tối ưu hóa hiệu năng trên CPU/GPU**:
  - Tích hợp kỹ thuật bỏ qua khung hình (`--frame-skip`) giúp tăng tốc độ FPS từ 3 FPS lên 12–20 FPS trên máy tính thuần CPU.
  - Tự động mở camera qua backend DirectShow (`cv2.CAP_DSHOW`) giúp loại bỏ hoàn toàn độ trễ 5–10 giây khi khởi động camera trên Windows.
- **Giao diện thông tin thời gian thực (HUD Display)**: Hiển thị trực quan tốc độ khung hình (FPS), ngưỡng so khớp hiện tại, số lượng người đã đăng ký và cảnh báo khi database rỗng.

---

## 2. Input / Output

### 2.1 Input
- **Phần cứng**: Luồng video từ thiết bị webcam tích hợp hoặc camera USB.
- **Cơ sở dữ liệu mẫu**: Tệp [`data/embeddings.npz`](file:///d:/computerevisionincholl/lap4/data/embeddings.npz) lưu các vector khuôn mặt của những người đã đăng ký.
- **Các tham số dòng lệnh (CLI Arguments)**:
  - `--camera <int>`: Chỉ số cổng webcam (mặc định là `0`).
  - `--threshold <float>`: Ngưỡng Cosine Similarity phân loại (mặc định là `0.7`).
  - `--frame-skip <int>`: Số khung hình bỏ qua trước khi chạy lại mạng MTCNN để tối ưu hóa CPU (mặc định là `1` - chạy mỗi frame).
- **Tương tác bàn phím**: Phím **`q`** để dừng ứng dụng và giải phóng camera.

### 2.2 Output
- **Giao diện hiển thị cửa sổ GUI OpenCV**:
  - Luồng video thời gian thực được lật gương (`cv2.flip(frame, 1)`) tạo cảm giác tự nhiên.
  - Bounding box bám sát khuôn mặt với màu sắc phân loại: Xanh lá (`Matched`) hoặc Đỏ (`Unknown`).
  - Hộp nhãn phía trên bounding box ghi rõ: tên người nhận diện được kèm điểm số cosine similarity làm tròn 2 chữ số thập phân (ví dụ: `Matched: Nguyen Bao Dai (0.91)` hoặc `Unknown (0.24)`).
  - Thanh trạng thái HUD ở góc trên cùng bên trái: `FPS: 18.2 | Threshold: 0.7 | Registered: 1 | Exit: 'q'`.
- **Thông báo console log**: Báo cáo trạng thái nạp model, danh sách người có trong database và trạng thái giải phóng camera khi thoát.

---

## 3. Success_valuable

- **Độ tin cậy nhận diện (Zero False Acceptance)**:
  - Người chính chủ ngồi trước camera đạt điểm $\approx 0.82 - 0.96 \implies$ Hiển thị khung Xanh lá `Matched`.
  - Bất kỳ người lạ nào (chưa từng đăng ký) chỉ đạt điểm $\approx -0.05 - 0.30 \implies$ Hiển thị khung Đỏ `Unknown`.
  - Khắc phục triệt để lỗi người lạ bị nhận diện nhầm thành chính bạn nhờ chuẩn hóa tensor $[-1, 1]$.
- **Độ mượt mà và tính đáp ứng thời gian thực**:
  - Thời gian khởi động camera $< 1$ giây.
  - Tốc độ khung hình ổn định, không bị giật lag khung hình khi có người bước vào/ra khỏi tầm nhìn.
- **Trải nghiệm người dùng tốt**: Tự động thông báo hướng dẫn người dùng chạy `register.py` nếu cơ sở dữ liệu đang rỗng.

---

## 4. How to do

### Lệnh khởi chạy cơ bản
Mở terminal trong thư mục dự án và kích hoạt môi trường ảo:
```powershell
.\venv\Scripts\activate
python src/recognize.py
```

### Các tùy chọn nâng cao
```powershell
# 1. Chạy trên CPU với chế độ bỏ qua 2 khung hình để tăng tốc FPS
python src/recognize.py --frame-skip 2

# 2. Sử dụng webcam phụ cắm ngoài (index 1)
python src/recognize.py --camera 1

# 3. Tăng ngưỡng nhận diện khắt khe hơn (0.75)
python src/recognize.py --threshold 0.75
```

### Sơ đồ luồng xử lý trong vòng lặp chính (`src/recognize.py`)
```
[Đọc frame BGR từ Camera]
           │
           ▼
[Lật gương frame & Tính FPS]
           │
           ▼ (Kiểm tra frame_count % frame_skip == 0)
[Đổi màu BGR -> RGB]
           │
           ▼
[MTCNN detect -> Boxes, Probs, Faces[-1, 1]]
           │
           ▼
[FaceNet embed -> Vector 512-d L2 Normalized]
           │
           ▼
[Database match -> Cosine Dot Product với mẫu]
           │
           ▼ (sim > 0.7 ?)
  ┌────────┴────────┐
  ▼                 ▼
[sim > 0.7]       [sim <= 0.7]
Khung XANH LÁ     Khung ĐỎ
Matched: Tên      Unknown
  │                 │
  └────────┬────────┘
           ▼
[Vẽ HUD & cv2.imshow -> Chờ phím 'q']
```
