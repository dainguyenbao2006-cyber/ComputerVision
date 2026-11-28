# Hướng dẫn cài đặt môi trường (Setup Guide)

Tài liệu hướng dẫn chuẩn bị môi trường, cài đặt các thư viện cần thiết và kiểm tra hệ thống trước khi vận hành hệ thống nhận diện khuôn mặt MTCNN & FaceNet.

---

## 1. Purpose

- Thiết lập môi trường thực thi độc lập và chuẩn hóa (Virtual Environment) trên hệ điều hành Windows với VS Code.
- Đảm bảo cài đặt đầy đủ các gói phụ thuộc tương thích cho Deep Learning và Computer Vision (`torch`, `torchvision`, `facenet-pytorch`, `opencv-python`, `numpy`, `Pillow`).
- Tải về và xác thực các mô hình học sâu pretrained (MTCNN và FaceNet VGGFace2) nhằm phục vụ phát hiện và trích xuất đặc trưng khuôn mặt.

---

## 2. Input

- **Hệ điều hành & Công cụ**:
  - Windows 10 / Windows 11.
  - Python 3.9 – 3.13 đã được cài vào PATH của hệ thống.
  - Trình biên soạn mã nguồn: Visual Studio Code.
- **Phần cứng**:
  - Webcam hoạt động ổn định (Webcam tích hợp trên laptop hoặc USB camera ngoài).
  - Tối thiểu 4 GB RAM (khuyến nghị 8 GB trở lên).
  - (Tùy chọn) GPU NVIDIA hỗ trợ CUDA để tăng tốc độ suy luận.
- **Tài nguyên dự án & Mạng**:
  - File danh sách phụ thuộc: [`requirements.txt`](file:///d:/computerevisionincholl/lap4/requirements.txt).
  - Kết nối Internet để cài đặt các package qua `pip` và tải pretrained model weights (~100 MB).

---

## 3. Output

- Thư mục môi trường ảo `venv/` chứa đầy đủ runtime Python cùng các thư viện đã được cài đặt đúng phiên bản:
  - `torch`, `torchvision`: Backend tính toán tensor và mô hình deep learning.
  - `facenet-pytorch`: Cung cấp kiến trúc `MTCNN` và `InceptionResnetV1`.
  - `opencv-python`: Đọc luồng video webcam, xử lý ma trận ảnh và hiển thị giao diện.
  - `numpy`, `Pillow`: Xử lý mảng số học và chuyển đổi định dạng ảnh.
  - `requests`, `tqdm`: Tải và hiển thị tiến trình tải model weights.
- Tệp trọng số mô hình đã được tải và lưu trong cache cục bộ của PyTorch (`.cache/torch/checkpoints`).
- Cấu hình VS Code nhận diện và sử dụng đúng Python Interpreter từ `venv`.

---

## 4. Success_valuable

- **Đo lường thành công**:
  - Chạy script kiểm tra môi trường in ra kết quả:
    ```
    OpenCV: <version>
    CUDA available: <True/False>
    OK
    ```
  - Không phát sinh lỗi `ModuleNotFoundError`, `ImportError`, hay xung đột phiên bản thư viện.
- **Giá trị mang lại**:
  - Cô lập hoàn toàn thư viện dự án, tránh xung đột với các ứng dụng Python khác trong hệ thống.
  - Tối ưu hóa hiệu năng thực thi (tự động nhận diện GPU nếu có, hoặc fallback về CPU tối ưu).
  - Đảm bảo mọi thành viên phát triển có thể tái lập (reproducible) môi trường chạy giống nhau.

---

## 5. How to do

### Bước 1: Mở thư mục dự án và kiểm tra Python
Khởi động PowerShell trong thư mục gốc của project:
```powershell
cd D:\computerevisionincholl\lap4
python --version
```

### Bước 2: Tạo môi trường ảo (Virtual Environment)
Khởi tạo môi trường ảo mang tên `venv`:
```powershell
python -m venv venv
```

Kích hoạt môi trường ảo:
```powershell
.\venv\Scripts\activate
```
*(Nếu gặp lỗi PowerShell chặn script, mở PowerShell quyền Administrator và chạy `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`).*

### Bước 3: Cài đặt các thư viện phụ thuộc
Cài đặt toàn bộ các thư viện được định nghĩa trong `requirements.txt`:
```powershell
pip install -r requirements.txt
```
> [!TIP]
> Nếu gặp thông báo xung đột phụ thuộc giữa `torch` và `facenet-pytorch`, thực hiện cài `torch`, `torchvision` trước, sau đó cài:
> ```powershell
> pip install facenet-pytorch --no-deps
> ```

### Bước 4: Chạy kiểm tra cài đặt & Tải trước mô hình
Chạy đoạn mã sau để kiểm tra import và tải trọng số FaceNet VGGFace2 (~100 MB):
```powershell
python -c "import cv2, torch; from facenet_pytorch import MTCNN, InceptionResnetV1; print('OpenCV:', cv2.__version__); print('CUDA available:', torch.cuda.is_available()); mtcnn = MTCNN(); model = InceptionResnetV1(pretrained='vggface2').eval(); print('OK')"
```

### Bước 5: Cấu hình VS Code
1. Nhấn tổ hợp phím `Ctrl + Shift + P`.
2. Gõ và chọn `Python: Select Interpreter`.
3. Chọn đường dẫn đến interpreter trong `venv`: `.\venv\Scripts\python.exe`.

### Bước 6: Lưu ý khi chạy trên Google Colab (nếu cần)
- Nếu huấn luyện hoặc thử nghiệm trên Colab: không sử dụng `cv2.VideoCapture(0)` trực tiếp mà dùng module `take_photo` bằng JavaScript để chụp ảnh từ trình duyệt, hoặc dùng `google.colab.patches.cv2_imshow` để hiển thị ảnh.
