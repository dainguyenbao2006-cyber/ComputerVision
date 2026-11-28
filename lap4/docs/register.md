# Module Đăng ký khuôn mặt (`register.py`)

Tài liệu chi tiết về ứng dụng thu thập và đăng ký mẫu khuôn mặt người dùng (Face Enrollment) từ webcam để tạo cơ sở dữ liệu đặc trưng phục vụ nhận diện.

---

## 1. Purpose

- **Thu thập dữ liệu khuôn mặt chuẩn mực (Controlled Face Enrollment)**: Mở camera và hướng dẫn người dùng canh chỉnh khuôn mặt vào đúng vị trí trung tâm để chụp lại các góc nhìn đại diện.
- **Đảm bảo chất lượng mẫu ảnh (Quality Assurance)**:
  - Sử dụng MTCNN ở chế độ mặt đơn (`extract_single_face`) để tự động chọn ra khuôn mặt có độ tin cậy phát hiện cao nhất ($\ge 0.6$).
  - Chỉ cho phép chụp khi khuôn mặt được phát hiện rõ ràng trong khung hình (hiển thị khung xanh báo hiệu sẵn sàng).
- **Thu thập đa dạng góc nhìn (Multi-sample Diversity)**:
  - Cho phép người dùng chủ động nhấn phím **`SPACE`** để ghi lại từng mẫu (mặc định 5 mẫu) ở nhiều trạng thái: nhìn thẳng, nghiêng trái, nghiêng phải, thay đổi biểu cảm và góc nghiêng đầu.
- **Trích xuất và lưu trữ đặc trưng**: Trích xuất ngay lập tức các vector 512-d bằng FaceNet đã chuẩn hóa và lưu trữ an toàn vào `data/embeddings.npz`.
- **Hỗ trợ làm sạch dữ liệu cũ**: Bổ sung cờ `--clear` cho phép xóa sạch các vector lỗi cũ trước khi tiến hành đăng ký lại.

---

## 2. Input / Output

### 2.1 Input
- **Tham số dòng lệnh bắt buộc**:
  - `--name <str>`: Tên hoặc mã định danh của người cần đăng ký (ví dụ: `"Nguyen Bao Dai"`).
- **Tham số dòng lệnh tùy chọn**:
  - `--num-samples <int>`: Số lượng mẫu khuôn mặt cần thu thập (mặc định là `5`).
  - `--camera <int>`: Chỉ số cổng camera (mặc định là `0`).
  - `--clear`: Cờ xóa sạch toàn bộ cơ sở dữ liệu cũ trước khi đăng ký.
- **Luồng hình ảnh trực tiếp**: Khuôn mặt người đăng ký trước ống kính webcam.
- **Phím điều khiển tương tác**:
  - Phím **`SPACE`**: Chụp 1 mẫu khuôn mặt khi đang có khung xanh bao quanh mặt.
  - Phím **`q`**: Hủy bỏ và thoát chương trình mà không lưu mẫu chưa hoàn tất.

### 2.2 Output
- **Cập nhật cơ sở dữ liệu trên đĩa**:
  - Tệp `data/embeddings.npz` được cập nhật thêm mục `{ name: ndarray(num_samples, 512) }`.
  - Mẫu mới tự động ghi đè lên mẫu cũ của cùng tên đó (`overwrite=True`), ngăn ngừa việc lưu lẫn các vector cũ bị sai lệch.
- **Phản hồi giao diện & Console**:
  - Màn hình camera chớp viền trắng (flash effect) để phản hồi người dùng đã chụp thành công 1 mẫu.
  - Hiển thị tiến trình thu thập trực tiếp trên màn hình: `Samples: X / 5 | Press [SPACE] to capture, [q] to quit`.
  - Log xác nhận trên console:
    ```
    [SUCCESS] Successfully registered 'Nguyen Bao Dai' with 5 samples!
    [INFO] Database saved at: D:\computerevisionincholl\lap4\data\embeddings.npz
    ```

---

## 3. Success_valuable

- **Chất lượng vector đại diện đạt chuẩn tối ưu**:
  - 5 mẫu thu thập bao quát được các biến thiên nhẹ về góc quay mặt ($\pm 15^\circ$), giúp độ tương đồng của chính chủ khi nhận diện sau này luôn đạt mức rất cao: $0.85 - 0.98$.
- **Ngăn chặn dữ liệu rác (Garbage Data Prevention)**:
  - Nếu người dùng bấm phím `SPACE` khi chưa có khuôn mặt trong khung hoặc mặt bị che khuất, chương trình sẽ từ chối và cảnh báo `No clear face detected to capture`.
  - Không bao giờ lưu mẫu rỗng hoặc tensor không hợp lệ vào database.
- **Tính trọn vẹn của giao dịch (Atomic Enrollment)**: Chỉ khi người dùng thu thập đủ $100\%$ số lượng mẫu (`len == num_samples`), dữ liệu mới được ghi vào đĩa. Nếu người dùng bấm `q` giữa chừng, quá trình đăng ký sẽ bị hủy hoàn toàn.

---

## 4. How to do

### Lệnh đăng ký cơ bản
Mở PowerShell trong thư mục dự án:
```powershell
.\venv\Scripts\activate
python src/register.py --name "TenCuaBan" --num-samples 5
```

### Đăng ký làm sạch database cũ (Khuyến nghị sau khi sửa lỗi chuẩn hóa)
```powershell
python src/register.py --name "TenCuaBan" --num-samples 5 --clear
```

### Quy trình chụp 5 mẫu đạt chất lượng cao nhất
| Mẫu số | Góc mặt & Biểu cảm khuyến nghị | Mục đích tối ưu hóa |
|:---:|---|---|
| **Mẫu 1** | Nhìn trực diện vào camera, nét mặt tự nhiên | Tạo vector neo chuẩn (Anchor template) |
| **Mẫu 2** | Hơi nghiêng mặt sang trái $10^\circ - 15^\circ$ | Nhận diện tốt khi nhìn lệch góc trái |
| **Mẫu 3** | Hơi nghiêng mặt sang phải $10^\circ - 15^\circ$ | Nhận diện tốt khi nhìn lệch góc phải |
| **Mẫu 4** | Cười nhẹ hoặc mở mắt to | Bao quát sự thay đổi cơ mặt do biểu cảm |
| **Mẫu 5** | Hơi ngửa hoặc cúi đầu nhẹ $10^\circ$ | Bao quát biến thiên cự ly và góc nâng hạ |

### Mã nguồn xử lý chụp và lưu trữ trong `src/register.py`
```python
# Vòng lặp thu thập đủ số lượng mẫu
while len(captured_embeddings) < args.num_samples:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Phát hiện mặt chính diện rõ nhất
    box, prob, face_tensor = detector.extract_single_face(rgb_frame)
    ...
    key = cv2.waitKey(1) & 0xFF
    if key == 32:  # Phím SPACE
        if face_tensor is not None:
            emb = embedder.embed(face_tensor)
            captured_embeddings.append(emb[0])
            print(f"[INFO] Captured sample {len(captured_embeddings)}/{args.num_samples}")

# Lưu khi hoàn tất
if len(captured_embeddings) == args.num_samples:
    embeddings_array = np.array(captured_embeddings)
    db.add_person(name, embeddings_array, overwrite=True)
```
