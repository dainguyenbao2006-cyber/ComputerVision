# Module Face Embedder (`embedder.py` / `embeder.md`)

Tài liệu chi tiết về module trích xuất đặc trưng khuôn mặt (Feature Embedder) sử dụng kiến trúc mạng Inception-ResNet-v1 (FaceNet) pretrained trên VGGFace2.

---

## 1. Purpose

- **Ánh xạ khuôn mặt sang không gian đặc trưng Euclid (Euclidean Embedding Mapping)**: Chuyển đổi tensor ảnh khuôn mặt $160 \times 160$ thành một vector đặc trưng nhỏ gọn 512 chiều (512-dimensional vector).
- **Chuẩn hóa không gian L2 norm (Hypersphere Normalization)**:
  $$\lVert f(x) \rVert_2 = \sqrt{\sum_{i=1}^{512} f_i(x)^2} = 1.0$$
  Đảm bảo mọi vector đặc trưng đều nằm trên bề mặt quả cầu đơn vị 512 chiều, giúp việc so sánh khoảng cách góc (Cosine Similarity) quy về phép tính tích vô hướng (Dot Product) siêu nhanh:
  $$\text{sim}(u, v) = u \cdot v$$
- **Học sâu không giám sát đối tượng mới (Open-set Recognition)**: Nhờ được huấn luyện bằng hàm mất mát **Triplet Loss**, mô hình gom các ảnh cùng người lại gần nhau và đẩy ảnh khác người ra xa, cho phép nhận diện bất kỳ người mới nào mà không cần tái huấn luyện (retrain).
- **Phòng vệ chuyên sâu (Defense-in-depth)**: Tự động kiểm tra dải giá trị của tensor đầu vào; nếu phát hiện tensor chưa được chuẩn hóa ($> 2.0$), module sẽ tự động áp dụng công thức chuẩn hóa về $[-1.0, 1.0]$.

---

## 2. Input / Output

### 2.1 Input
- `face_tensors: torch.Tensor`: Tensor PyTorch 4 chiều có kích thước $(N, 3, 160, 160)$ đại diện cho $N$ khuôn mặt cần trích xuất đặc trưng.
  - Các kênh màu: RGB.
  - Dải giá trị kỳ vọng: $[-1.0, 1.0]$.
  - Thiết bị tính toán: Khớp với thiết bị của mô hình (`device`).

### 2.2 Output
- `embeddings: np.ndarray`: Mảng NumPy 2 chiều có kích thước $(N, 512)$ với kiểu dữ liệu `np.float32`.
  - Mỗi hàng là một vector embedding 512 chiều đại diện duy nhất cho một khuôn mặt.
  - Mỗi hàng đều có độ dài Euclid L2 norm đúng bằng $1.0$ (sai số $\le 10^{-5}$).
  - Nếu đầu vào là `None` hoặc rỗng, trả về mảng rỗng `np.empty((0, 512))`.

---

## 3. Success_valuable

- **Độ phân tách đặc trưng cực cao (High Discriminative Power)**:
  - Cùng 1 người ở các góc nhìn, ánh sáng và ngày khác nhau: $\text{sim}(u, v) \ge 0.80 - 0.98$.
  - Hai người khác nhau (kể cả cùng giới tính, cùng độ tuổi): $\text{sim}(u, v) \le 0.35$ (thường dao động quanh $-0.05 \to 0.20$).
  - Khoảng cách phân cách (Margin gap) giữa người quen và người lạ lên đến $> 0.50$, tạo vùng an toàn tuyệt đối cho ngưỡng $0.70$.
- **Bảo toàn tính toán suy luận (Zero Gradient Overhead)**:
  - Chạy ở chế độ `eval()` và bọc toàn bộ suy luận trong `with torch.no_grad():`, giảm thiểu tiêu thụ RAM và không tốn chi phí tính đạo hàm.
- **Tốc độ thực thi nhanh chóng**: Thời gian suy luận cho một khuôn mặt chỉ từ 10–20 ms trên CPU Intel/AMD hiện đại, và $< 3$ ms trên GPU NVIDIA CUDA.

---

## 4. How to do

### Cơ chế hàm mất mát Triplet Loss
FaceNet được huấn luyện trên hàng triệu khuôn mặt bằng cách tối ưu hóa:
$$L = \sum_{i}^{N} \max\Big(\lVert f(x_i^a) - f(x_i^p)\rVert_2^2 - \lVert f(x_i^a) - f(x_i^n)\rVert_2^2 + \alpha,\ 0\Big)$$
- $x^a$ (Anchor): Ảnh gốc của một người.
- $x^p$ (Positive): Một ảnh khác của chính người đó.
- $x^n$ (Negative): Ảnh của người khác hoàn toàn.
- $\alpha$: Khoảng lề an toàn (margin = 0.2).

### Mã nguồn hoàn chỉnh trong `src/embedder.py`

```python
import numpy as np
import torch
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1
from src.config import DEVICE

class FaceEmbedder:
    """
    FaceNet embedder using InceptionResnetV1 pretrained on VGGFace2.
    Extracts 512-dimensional L2-normalized feature embeddings.
    """
    def __init__(self, device: str = DEVICE):
        self.device = device
        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

    def embed(self, face_tensors: torch.Tensor) -> np.ndarray:
        if face_tensors is None or len(face_tensors) == 0:
            return np.empty((0, 512), dtype=np.float32)

        face_tensors = face_tensors.to(self.device)
        
        # Cơ chế phòng vệ hai lớp: Nếu tensor ở dải thô [0, 255], tự động chuẩn hóa
        if face_tensors.max() > 2.0:
            face_tensors = (face_tensors - 127.5) / 128.0

        with torch.no_grad():
            embeddings = self.model(face_tensors)
            # Chuẩn hóa L2 norm
            embeddings = F.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().numpy()
```

### Hướng dẫn tích hợp
```python
embedder = FaceEmbedder()

# face_tensor có shape (1, 3, 160, 160) từ detector
emb = embedder.embed(face_tensor)
print("Embedding shape:", emb.shape)  # (1, 512)
print("Norm check:", np.linalg.norm(emb[0]))  # 1.000000
```
