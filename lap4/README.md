# Nhận diện khuôn mặt thời gian thực với FaceNet & MTCNN trên Webcam

Bài tập thực hành: truy cập webcam bằng **OpenCV**, phát hiện khuôn mặt bằng **MTCNN**, trích xuất đặc trưng (embedding) bằng **FaceNet** và so sánh khuôn mặt theo thời gian thực.

**Điều kiện so sánh:**

| Cosine similarity | Kết quả hiển thị |
|---|---|
| `> 0.7` | **Matched** |
| `< 0.7` | **Unknown** |

> Trường hợp đúng bằng `0.7` đề bài không nêu rõ, project này xếp vào **Unknown** (dùng `similarity > threshold`).

---

## 1. Pipeline tổng quan

```
Webcam (OpenCV)
     │  frame BGR
     ▼
Chuyển BGR → RGB
     ▼
MTCNN: face detection + landmarks → crop & align (160x160)
     ▼
FaceNet (InceptionResnetV1): embedding vector 512-d
     ▼
Cosine similarity với embedding đã đăng ký
     ▼
sim > 0.7 ? "Matched" : "Unknown"  →  vẽ bounding box + label lên frame
```

## 2. Cấu trúc thư mục

```
face-recognition-facenet-mtcnn/
├── README.md
├── requirements.txt
├── docs/
│   ├── SETUP.md              # cài đặt môi trường (Windows, VS Code)
│   ├── ARCHITECTURE.md       # lý thuyết + thiết kế các module
│   ├── USAGE.md              # hướng dẫn chạy: đăng ký & nhận diện
│   └── TROUBLESHOOTING.md    # lỗi thường gặp
├── src/
│   ├── config.py
│   ├── detector.py           # MTCNN
│   ├── embedder.py           # FaceNet
│   ├── database.py           # lưu/đọc embedding
│   ├── register.py           # đăng ký khuôn mặt từ webcam
│   └── recognize.py          # nhận diện real-time
├── data/
│   └── embeddings.npz        # tự sinh sau khi đăng ký
└── notebooks/
    └── demo.ipynb
```

## 3. Công nghệ sử dụng

- **Python 3.9+**
- **OpenCV** (`opencv-python`): đọc webcam, hiển thị, vẽ lên frame
- **facenet-pytorch**: cung cấp `MTCNN` và `InceptionResnetV1` (pretrained trên VGGFace2)
- **PyTorch**: backend, hỗ trợ GPU (CUDA) nếu có
- **NumPy**: tính cosine similarity

## 4. Chạy nhanh

```bash
pip install -r requirements.txt
python src/register.py --name "TenCuaBan"   # đăng ký khuôn mặt
python src/recognize.py                     # nhận diện real-time (nhấn q để thoát)
```

Chi tiết xem [docs/SETUP.md](docs/SETUP.md) và [docs/USAGE.md](docs/USAGE.md).

## 5. Checklist yêu cầu đề bài

- [x] Truy cập và thu thập hình ảnh từ webcam bằng OpenCV
- [x] Tích hợp MTCNN để phát hiện khuôn mặt
- [x] Dùng FaceNet để trích xuất đặc trưng
- [x] So sánh khuôn mặt real-time, hiển thị `Matched` / `Unknown` theo ngưỡng 0.7

## 6. Tài liệu tham khảo

- Schroff et al., *FaceNet: A Unified Embedding for Face Recognition and Clustering*, CVPR 2015
- Zhang et al., *Joint Face Detection and Alignment using Multi-task Cascaded Convolutional Networks* (MTCNN), 2016
- Repo `timesler/facenet-pytorch`
