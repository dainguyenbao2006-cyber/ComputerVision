# Kiến trúc & Thiết kế hệ thống (System Architecture)

Tài liệu mô tả chi tiết lý thuyết, nguyên lý toán học, kiến trúc mạng học sâu và thiết kế các module trong hệ thống nhận diện khuôn mặt thời gian thực bằng MTCNN và FaceNet.

---

## 1. Purpose

- Giải thích cơ sở lý thuyết và nguyên lý toán học của hai mô hình cốt lõi: **MTCNN** (phát hiện và căn chỉnh khuôn mặt) và **FaceNet** (trích xuất vector đặc trưng khuôn mặt).
- Trình bày công thức hàm mất mát Triplet Loss và độ đo tương đồng Cosine Similarity dùng cho việc so khớp khuôn mặt.
- Thiết kế kiến trúc phần mềm hướng module (Modular Architecture), phân định rõ trách nhiệm giữa các tầng (Detection, Embedding, Database, Real-time Processing) giúp mã nguồn dễ đọc, dễ mở rộng và kiểm thử độc lập.

---

## 2. Input

- **Dữ liệu Video thời gian thực**:
  - Luồng khung hình (frame stream) thu nhận từ webcam thông qua OpenCV `cv2.VideoCapture`.
  - Định dạng khung hình ban đầu: Mảng numpy BGR kích thước $(H \times W \times 3)$ với các khuôn mặt ở nhiều góc độ, khoảng cách và điều kiện chiếu sáng.
- **Dữ liệu Cơ sở dữ liệu mẫu (Enrollment Database)**:
  - Tệp lưu trữ đặc trưng khuôn mặt: [`data/embeddings.npz`](file:///d:/computerevisionincholl/lap4/data/embeddings.npz).
  - Chứa từ điển các mảng embedding đã được L2-normalize của những cá nhân đã đăng ký trước đó.
- **Tham số cấu hình hệ thống**:
  - Ngưỡng quyết định tương đồng: $\text{THRESHOLD} = 0.7$.
  - Kích thước chuẩn hóa đầu vào FaceNet: $\text{IMAGE\_SIZE} = 160 \times 160$.
  - Lề bao quanh khuôn mặt (margin): $20$ pixel.

---

## 3. Output

- **Dữ liệu phát hiện (Detection Outputs)**:
  - Danh sách tọa độ Bounding Boxes $[x_1, y_1, x_2, y_2]$ của các khuôn mặt xuất hiện trong khung hình.
  - Điểm xác suất tin cậy (Confidence Score) cho từng khuôn mặt phát hiện được.
  - 5 điểm mốc khuôn mặt (Facial Landmarks): 2 mắt, đỉnh mũi, 2 khóe miệng.
  - Tensor các khuôn mặt đã crop và căn chỉnh: kích thước $(N, 3, 160, 160)$, pixel chuẩn hóa về khoảng $[-1, 1]$.
- **Dữ liệu đặc trưng (Embedding Outputs)**:
  - Vector đặc trưng 512 chiều (512-dimensional embedding vector) cho mỗi khuôn mặt, được chuẩn hóa độ dài L2 bằng $1.0$ ($\lVert f(x) \rVert_2 = 1.0$).
- **Dữ liệu nhận diện & Giao diện (Recognition & Visual Outputs)**:
  - Điểm tương đồng Cosine Similarity với mẫu tốt nhất trong database: $\text{sim} \in [-1, 1]$.
  - Nhãn phân loại:
    - `"Matched"` kèm tên cá nhân nếu $\text{sim} > 0.7$.
    - `"Unknown"` nếu $\text{sim} \le 0.7$ hoặc database rỗng.
  - Khung hình hiển thị trực quan (Visual Frame): Hộp bounding box màu Xanh lá (Matched) hoặc Đỏ (Unknown), nhãn định danh, điểm similarity và chỉ số FPS.

---

## 4. Success_valuable

- **Tiêu chí định lượng**:
  - Tuân thủ chính xác điều kiện phân ngưỡng đề bài:
    | Cosine similarity | Kết quả hiển thị | Màu khung |
    |---|---|---|
    | $> 0.7$ | **Matched: [Tên người]** | Xanh lá (`#00FF00`) |
    | $\le 0.7$ | **Unknown** | Đỏ (`#0000FF`) |
  - Không gian đặc trưng phân tách rõ rệt: Hai ảnh cùng một người có similarity cao ($> 0.75 - 0.95$), hai người khác nhau có similarity thấp ($< 0.5$).
  - Khả năng nhận diện đồng thời nhiều người trong cùng một frame nhờ chế độ `keep_all=True`.
- **Giá trị hệ thống**:
  - **Open-set Recognition**: Cho phép thêm người mới vào hệ thống mà không cần tái huấn luyện (retrain) mô hình học sâu.
  - **Kháng nhiễu**: Căn chỉnh khuôn mặt bằng landmarks giúp tăng độ ổn định của FaceNet trước các thay đổi về góc quay đầu nhẹ.
  - **Hiệu năng cao**: Tối ưu hóa tính toán ma trận thông qua tích vô hướng (Dot Product) trên các vector đã chuẩn hóa L2, giảm thiểu độ trễ xử lý.

---

## 5. How to do

Hệ thống hoạt động theo pipeline 5 tầng xử lý tuần tự:

```
[Webcam Frame (BGR)] 
         │
         ▼ (Bước 1: Chuyển màu BGR -> RGB)
[RGB Frame]
         │
         ▼ (Bước 2: MTCNN phát hiện & crop)
[Face Crops (160x160)]
         │
         ▼ (Bước 3: FaceNet trích xuất đặc trưng)
[512-d L2-Normalized Embeddings]
         │
         ▼ (Bước 4: Tính Cosine Similarity với Database)
[Similarity Scores]
         │
         ▼ (Bước 5: Phân ngưỡng & Vẽ kết quả lên Frame)
[Hiển thị Matched/Unknown trên màn hình]
```

### Bước 1: Thu nhận và chuyển đổi khung hình
- Khung hình được đọc qua OpenCV ở không gian màu BGR:
  ```python
  ret, frame = cap.read()
  frame = cv2.flip(frame, 1)  # Lật gương cho trải nghiệm tự nhiên
  rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
  ```

### Bước 2: Phát hiện và căn chỉnh bằng MTCNN
MTCNN gồm 3 mạng Convolutional xếp tầng (Cascade):
1. **P-Net (Proposal Network)**: Quét pyramid ảnh ở nhiều kích thước, đề xuất các vùng ứng viên chứa mặt.
2. **R-Net (Refine Network)**: Lọc bớt các đề xuất sai, tinh chỉnh bounding box sơ bộ.
3. **O-Net (Output Network)**: Xác định vị trí bounding box chính xác cùng 5 điểm mốc (landmarks), áp dụng Non-Maximum Suppression (NMS).
- Vùng khuôn mặt được crop với margin 20px, resize về $160 \times 160$ và chuẩn hóa về tensor PyTorch:
  ```python
  boxes, probs, faces = detector.detect(rgb_frame)
  ```

### Bước 3: Trích xuất đặc trưng bằng FaceNet
- Sử dụng backbone `InceptionResnetV1` đã được huấn luyện bằng hàm mất mát **Triplet Loss**:
  $$L = \sum_{i} \max\Big(\lVert f(a_i) - f(p_i)\rVert_2^2 - \lVert f(a_i) - f(n_i)\rVert_2^2 + \alpha,\ 0\Big)$$
  *(Trong đó $a$ là anchor, $p$ là positive - cùng người, $n$ là negative - người khác, $\alpha$ là khoảng biên margin).*
- Đầu ra mạng được chuẩn hóa L2 norm:
  ```python
  embeddings = model(faces)
  embeddings = F.normalize(embeddings, p=2, dim=1)  # ||v|| = 1.0
  ```

### Bước 4: So khớp Cosine Similarity với Database
- Do các vector đã có $\lVert u \rVert_2 = 1.0$ và $\lVert v \rVert_2 = 1.0$, công thức Cosine Similarity quy về tích vô hướng:
  $$\text{sim}(u, v) = \frac{u \cdot v}{\lVert u \rVert_2 \, \lVert v \rVert_2} = u \cdot v$$
- So sánh query embedding với toàn bộ vector đã đăng ký của từng cá nhân trong database:
  ```python
  sims = np.dot(registered_samples, query_embedding)
  max_sim = float(np.max(sims))
  ```

### Bước 5: Quyết định nhãn và hiển thị giao diện
- Áp dụng điều kiện phân ngưỡng:
  ```python
  is_matched = best_similarity > 0.7
  label = f"Matched: {best_name} ({best_similarity:.2f})" if is_matched else f"Unknown ({best_similarity:.2f})"
  box_color = (0, 255, 0) if is_matched else (0, 0, 255)
  ```
- Vẽ bounding box, nhãn và thông số FPS lên khung hình trước khi hiển thị qua `cv2.imshow`.

### Thiết kế các Module trong dự án
- [`src/config.py`](file:///d:/computerevisionincholl/lap4/src/config.py): Lưu trữ tập trung các tham số cố định (ngưỡng 0.7, camera index, đường dẫn tệp).
- [`src/detector.py`](file:///d:/computerevisionincholl/lap4/src/detector.py): Class `FaceDetector` đóng gói toàn bộ logic MTCNN cho cả ảnh đơn và video đa khuôn mặt.
- [`src/embedder.py`](file:///d:/computerevisionincholl/lap4/src/embedder.py): Class `FaceEmbedder` quản lý mô hình FaceNet, chạy ở chế độ inference (`torch.no_grad()`).
- [`src/database.py`](file:///d:/computerevisionincholl/lap4/src/database.py): Class `FaceDatabase` lưu/đọc vector đặc trưng dạng `.npz` và thực hiện matching.
- [`src/register.py`](file:///d:/computerevisionincholl/lap4/src/register.py): Script thu thập 5 mẫu khuôn mặt từ camera để đăng ký người mới.
- [`src/recognize.py`](file:///d:/computerevisionincholl/lap4/src/recognize.py): Chương trình nhận diện thời gian thực từ webcam.
