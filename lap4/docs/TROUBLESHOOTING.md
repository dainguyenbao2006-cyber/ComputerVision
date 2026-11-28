# Cẩm nang xử lý sự cố (Troubleshooting Guide)

Tài liệu cung cấp hướng dẫn chẩn đoán, phân loại nguyên nhân và các bước xử lý triệt để các lỗi thường gặp trong quá trình cài đặt, truy cập phần cứng và vận hành hệ thống nhận diện khuôn mặt MTCNN & FaceNet.

---

## 1. Purpose

- Định danh nhanh chóng các lỗi thường gặp trong toàn bộ vòng đời vận hành hệ thống: từ lỗi cài đặt phụ thuộc, lỗi cấp quyền phần cứng webcam, lỗi thuật toán nhận diện đến các vấn đề nghẽn cổ chai hiệu năng.
- Cung cấp các giải pháp kỹ thuật cụ thể, có thể thực hiện ngay nhằm đảm bảo tính ổn định và liên tục của chương trình trong các buổi thực hành và demo báo cáo.

---

## 2. Input

- **Dấu hiệu sự cố quan sát được**:
  - Cửa sổ webcam không xuất hiện, bị treo hoặc hiển thị màn hình đen.
  - Tốc độ khung hình hiển thị (FPS) quá chậm ($< 5$ FPS).
  - Khuôn mặt người đã đăng ký liên tục bị gán nhãn `Unknown`, hoặc người lạ bị nhận nhầm thành `Matched`.
- **Thông tin kỹ thuật**:
  - Dòng thông báo lỗi (Traceback) hiển thị trên cửa sổ PowerShell / Terminal.
  - Mã trạng thái trả về từ hàm OpenCV (`cap.isOpened() == False`).
  - Thông số phần cứng: Loại camera, driver DirectShow, cấu hình CPU và dung lượng GPU VRAM.

---

## 3. Output

- Hệ thống được khôi phục về trạng thái hoạt động chính xác và trơn tru:
  - Webcam kết nối tức thì ($< 1$ giây), đọc frame ổn định không bị giật lag.
  - MTCNN phát hiện khuôn mặt chính xác ở nhiều cự ly và góc độ.
  - FaceNet tính toán embedding ổn định, phân ngưỡng `Matched` / `Unknown` chính xác theo mốc $0.7$.
  - Tốc độ xử lý FPS duy trì ở mức khả dụng cho thời gian thực trên cả thiết bị chạy thuần CPU.

---

## 4. Success_valuable

- **Tiêu chí định lượng**:
  - Thời gian khởi động camera trên Windows giảm đáng kể (từ 5–8 giây xuống $< 1$ giây) khi dùng backend DirectShow.
  - Tốc độ khung hình trên CPU tăng từ $2-3$ FPS lên $8-15$ FPS sau khi kích hoạt tính năng `--frame-skip`.
  - Khắc phục $100\%$ các lỗi thiếu module hoặc xung đột phiên bản `torch` / `facenet-pytorch`.
- **Giá trị mang lại**:
  - Giúp sinh viên và lập trình viên chủ động xử lý sự cố tại chỗ mà không cần hỗ trợ kỹ thuật từ bên ngoài.
  - Đảm bảo tính sẵn sàng cao, loại bỏ rủi ro treo ứng dụng khi trình diễn sản phẩm trực tiếp.

---

## 5. How to do

### Bảng phân loại sự cố và giải pháp khắc phục

#### Nhóm 1: Sự cố liên quan đến Webcam & OpenCV

| Hiện tượng | Nguyên nhân | Cách xử lý (How to do) |
|---|---|---|
| `cap.isOpened()` trả về `False` | Camera đang bị phần mềm khác (Zoom, Teams, Google Meet, Zalo) chiếm dụng, hoặc sai chỉ số index. | 1. Đóng toàn bộ các app đang sử dụng camera.<br>2. Thử thay đổi index camera bằng tham số `--camera 1` hoặc `--camera 2`. |
| Mở camera rất lâu trên Windows (5–10 giây) | OpenCV mặc định sử dụng backend MSMF chậm trên Windows. | Khởi tạo camera với backend DirectShow trong mã nguồn:<br>`cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)` |
| Cửa sổ video màu đen / không hiển thị hình | Hệ điều hành Windows chưa cấp quyền truy cập camera cho ứng dụng. | Vào `Settings` $\rightarrow$ `Privacy & security` $\rightarrow$ `Camera` $\rightarrow$ Bật `Let desktop apps access your camera`. |
| Lỗi khi chạy trên Google Colab | Colab không hỗ trợ mở cửa sổ GUI đồ họa qua `cv2.imshow`. | Chạy trên máy local với VS Code, hoặc dùng `from google.colab.patches import cv2_imshow` cho ảnh tĩnh. |

---

#### Nhóm 2: Sự cố về Phát hiện khuôn mặt (MTCNN) & So khớp

| Hiện tượng | Nguyên nhân | Cách xử lý (How to do) |
|---|---|---|
| MTCNN không phát hiện được mặt | Quên đổi thứ tự kênh màu từ BGR sang RGB, hoặc ánh sáng quá tối. | 1. Đảm bảo đã gọi: `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`.<br>2. Cải thiện độ sáng phòng, tiến lại gần camera hơn (khoảng cách 50–70cm). |
| Người đã đăng ký luôn bị `Unknown` | Điều kiện lúc nhận diện (góc mặt, ánh sáng) khác xa lúc đăng ký; số mẫu chụp quá ít. | 1. Chạy lại `register.py` và thu thập đủ 5–10 mẫu ở các góc nghiêng nhẹ khác nhau.<br>2. Quan sát điểm similarity thực tế hiển thị trên HUD để tinh chỉnh vị trí ngồi. |
| Người lạ bị nhận nhầm thành `Matched` | Ngưỡng tương đồng quá thấp, hoặc database chỉ có 1 mẫu bị nhiễu. | 1. Tăng nhẹ ngưỡng bằng cờ `--threshold 0.75` hoặc `0.80`.<br>2. Đăng ký lại mẫu khuôn mặt chính chủ rõ nét hơn. |
| Điểm tương đồng dao động mạnh giữa các frame | Bounding box thay đổi diện tích nhẹ khiến embedding bị biến thiên. | Sử dụng chiến lược tính trung bình embedding nhiều mẫu của người đó trong database thay vì chỉ so với 1 ảnh. |

---

#### Nhóm 3: Sự cố về Hiệu năng (Performance & Resource)

| Hiện tượng | Nguyên nhân | Cách xử lý (How to do) |
|---|---|---|
| FPS quá thấp ($< 5$ FPS) trên CPU | Chạy mạng MTCNN (3 tầng) và FaceNet liên tục trên từng khung hình gây quá tải CPU. | 1. Sử dụng cờ `--frame-skip 2` hoặc `--frame-skip 3` (chỉ chạy detect trên 1 frame sau mỗi $N$ frame).<br>2. Thu nhỏ kích thước frame (ví dụ resize $50\%$) trước khi đưa vào phát hiện. |
| Lỗi `CUDA out of memory` | Bộ nhớ VRAM của GPU bị đầy do có nhiều tiến trình chạy song song. | Buộc mô hình chạy trên CPU bằng cách đổi cấu hình `DEVICE = "cpu"` trong [`src/config.py`](file:///d:/computerevisionincholl/lap4/src/config.py). |

---

#### Nhóm 4: Sự cố về Cài đặt & Môi trường

| Hiện tượng | Nguyên nhân | Cách xử lý (How to do) |
|---|---|---|
| `ModuleNotFoundError: No module named 'facenet_pytorch'` | Chưa kích hoạt môi trường ảo `venv` hoặc VS Code đang chọn sai Python interpreter. | 1. Chạy lệnh: `.\venv\Scripts\activate`.<br>2. Nhấn `Ctrl + Shift + P` $\rightarrow$ `Python: Select Interpreter` $\rightarrow$ trỏ vào `.\venv\Scripts\python.exe`. |
| Xung đột phiên bản `torch` và `facenet-pytorch` | Bộ giải quyết của pip gặp xung đột khi cài cùng lúc. | Cài đặt `torch`, `torchvision` trước, sau đó chạy:<br>`pip install facenet-pytorch --no-deps` |
| `ModuleNotFoundError: No module named 'requests'` hoặc `'tqdm'` | Cài đặt với cờ `--no-deps` dẫn đến thiếu các thư viện phụ thuộc của FaceNet. | Chạy lệnh cài bổ sung:<br>`pip install requests tqdm` |
| Lỗi tải model weights do mất mạng | Không có kết nối Internet trong lần đầu tiên khởi tạo FaceNet. | Kiểm tra đường truyền Internet, hoặc tải file checkpoint thủ công và đặt vào thư mục cache `.cache/torch/checkpoints`. |
