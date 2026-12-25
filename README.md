---
title: AIChamcong - Face Attendance System
emoji: 🧑‍💼
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Chấm công bằng nhận diện khuôn mặt

Bài tập lớn môn Trí tuệ nhân tạo của Nhóm 4, Học viện Ngân hàng. Camera nhận ra nhân viên, hệ thống ghi giờ vào ra và trang quản trị tổng hợp báo cáo.

Trang web: [aichamcong.vercel.app](https://aichamcong.vercel.app)

## Cách hoạt động

1. InsightFace tìm khuôn mặt trong khung hình, sau đó ảnh được căn chỉnh về 112×112.
2. Mạng nhận diện đổi khuôn mặt thành một vector 512 chiều.
3. Vector được so với dữ liệu nhân viên bằng độ tương đồng cosine.
4. Nếu đủ giống, hệ thống ghi lượt chấm công vào Supabase.

Khi chạy, mô hình đi qua ONNX Runtime nên máy không có card đồ họa vẫn dùng được.

Nhóm tự huấn luyện hai mạng với hàm mất mát ArcFace, MobileNetV2 và ResNet-50, trên một phần của VGGFace2 (tối đa 4.000 người, 250 ảnh mỗi người). InsightFace có sẵn được dùng làm mốc so sánh. Mã đánh giá hỗ trợ LFW, CALFW, CPLFW và AgeDB-30.

## Công nghệ

- Mô hình: PyTorch, InsightFace, ONNX Runtime, OpenCV
- API: FastAPI
- Giao diện: React và Vite, kèm một bản Streamlit
- Dữ liệu: Supabase

## Chạy trên máy

Cần Python 3.10 trở lên và Node.js.

```bash
git clone https://github.com/QDat18/face-recognition-attendance.git
cd face-recognition-attendance
pip install -r requirement.txt
cp .env.example .env
uvicorn api.main:app --port 7860
```

Điền `SUPABASE_URL`, `SUPABASE_KEY` và `API_SECRET_KEY` vào `.env`. Lược đồ dữ liệu nằm ở `src/database/schema.sql`.

Giao diện web chạy ở cửa sổ khác. Đặt `VITE_API_BASE_URL` trỏ tới API rồi chạy:

```bash
cd frontend_web
npm install
npm run dev
```

### Đăng ký khuôn mặt từ dòng lệnh

```bash
python -m src.capture.capture_dataset --employee_id NV001 --max_images 50
python -m src.attendance.build_embeddings
python -m src.attendance.realtime_recognition
```

### Huấn luyện lại

```bash
python -m src.training.train_mobilenetv2_arcface --epochs 25 --batch-size 128
```

Dữ liệu huấn luyện và checkpoint không nằm trong repo.

## Thư mục

| Thư mục | Nội dung |
|---|---|
| `api/` | API FastAPI |
| `src/attendance/` | Căn chỉnh, tạo embedding, nhận diện thời gian thực |
| `src/training/`, `src/evaluation/` | Huấn luyện và đánh giá |
| `src/anti_spoofing/` | Kiểm tra ảnh giả bằng MiniFASNet, cần tải tệp ONNX riêng |
| `frontend_web/` | Trang quản trị React |
| `frontend_streamlit/` | Giao diện Streamlit |

## Nhóm thực hiện

[QDat18](https://github.com/QDat18), [KhiemHG](https://github.com/KhiemHG), [QuangDuy2005](https://github.com/QuangDuy2005) và [dxyefiruseaf](https://github.com/dxyefiruseaf).

Ảnh khuôn mặt là dữ liệu cá nhân. Chỉ thu thập khi có sự đồng ý và đừng đưa ảnh thật lên repo.
