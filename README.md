# Web API sắc thái nội dung trên môi trường số  (ViBERT)

Dự án tinh chỉnh (Fine-tuning) và triển khai mô hình học sâu `BERT` với kiến trúc API FastAPI, có khả năng phân biệt văn bản Tích cực (POS), Tiêu cực (NEG), Trung lập (NEU). Đặc biệt đã tích hợp khiên bảo mật kiểm tra ngôn ngữ và chuẩn hóa dữ liệu nhiễu.

---

## 1. Yêu cầu Cài đặt (Requirements)

Phiên bản tương thích ổn định nhất đã được thử nghiệm:
- **Ngôn ngữ:** Python 3.10 / 3.12
- **Driver GPU:** NVIDIA CUDA Driver 12.0 trở xuống tương thích PyTorch cu118 (Nếu chạy máy host nội bộ).

Chạy lệnh sau để cài đặt các thư viện cần thiết:
```bash
pip install -r req.txt
```
*(Nếu cài đặt trên môi trường có Card màn hình rời hãng NVIDIA, hệ thống sẽ tự động tải PyTorch phiên bản tăng tốc cu118).*

---

## 2. Các Bước Chạy Dự Án

### Bước 1: Tiền Xử Lý Dữ Liệu
Chạy luồng gộp dữ liệu giữa tập dữ liệu chuẩn Kaggle (UIT-VSFC) và các bộ câu nói mở rộng ngoài đời thật (Custom Data) để tạo thư viện tri thức đa chiều.
```bash
python 1_prepare_data.py
```
**Kết quả:** Sẽ sinh ra file `train_clean.csv` dưới thư mục `./data`.

### Bước 2: Huấn Luyện (Fine-Tune) Mô Hình
Tiến hành nạo vét não bộ của mô hình nguyên gốc để dạy thêm các dữ liệu mới và ánh xạ lại Index Nhãn (Label Mapping). Tùy chọn 3 Epoch.
```bash
python 2_train_model.py
```
**Kết quả:** Bụi bặm qua đi, tàng thư mô hình trọng số mới toanh sẽ được thiết lập tự động lưu vào `./visobert_finetuned`.

*(Lưu ý: Nếu không có GPU NVIDIA mà chỉ chạy bằng CPU thì quá trình Train khá mất thời gian do giới hạn phần cứng).*

### Bước 3: Đánh Giá So Sánh Hiệu Năng (Benchmark)
Tự động huấn luyện 3 thuật toán học máy cổ điển (Naive Bayes, SVM, BiLSTM) và cho thi đấu với model Fine-tuned trên cùng 1 tập Test ẩn (`test_clean.csv`) để so sánh Accuracy và F1-Macro.
```bash
python baseline_models/train_baselines.py
```
**Kết quả:** Sẽ in bảng thông số trực tiếp ra Terminal, đồng thời 📄 tự động xuất/ghi đè file báo cáo Markdown vào đường dẫn `output/benchmark_results.md`.

### Bước 4: Đưa Lên Chạy Trực Tiếp Website
Khởi động cổng API và Giao diện UI Glassmorphism hiện đại:
```bash
python app.py
```
**Kết quả:** Hệ thống sẽ In ra cửa sổ Terminal xác nhận sử dụng thư mục `./visobert_finetuned` và mở Server ứng dụng tại cổng `9087`.
Truy cập qua trình duyệt Web: `http://localhost:9087`

---

## 3. Kiến trúc Cốt Lõi

1. **Auto Fallback CPU/GPU:** Tự động điều hướng quá trình giải mã sang CPU nếu không có Card Màn Hình. Giúp App không bao giờ văng.
2. **LangDetect Shield:** Lớp bảo vệ chặn đứng mọi cố gắng nhập văn bản gây nghẽn bằng các từ viết tắc ("jsjaosn") hoặc các thứ ngôn ngữ quặc quéo. Nếu gõ sai ngôn ngữ có nghĩa, web sẽ báo lỗi thẳng thay vì chuyển cho AI gánh toán học vô ích.
3. **Mô hình Khắc phục Tokenizer:** Dấu chấm dứt mộng đau của các chuỗi Char BPE. Hệ thống vận hành nhờ bản `transformers==4.41.2` chuẩn bài!



## 4. Cấu trúc Thư mục và Giải thích Code

Dự án được phân chia thành các thành phần cụ thể nhằm đảm bảo tính tái sử dụng và dễ dàng nâng cấp:

- **`1_prepare_data.py` - Tiền Xử Lý Dữ Liệu:** Đảm nhiệm luồng đọc dữ liệu từ các nguồn khác nhau, thực hiện làm sạch (clean text), chuẩn hóa ngôn ngữ và tách tập dữ liệu ra thành Train/Test/Val. Kết quả được lưu vào trong thư mục `data/`.
- **`2_train_model.py` - Fine-tuning Mô Hình:** Lõi mã nguồn dùng thư viện `transformers` (Hugging Face) để tải Pre-trained ViSoBERT, nạp Data từ bước 1 và cập nhật lại trọng số. Giúp tinh chỉnh lại mô hình cho bài toán phân loại sắc thái 3 lớp. Trọng số mới sẽ được lưu vào mục `visobert_finetuned/`.
- **`3_evaluate_model.py` - Đánh Giá:** Tập lệnh dùng để chạy đo đạc lại các chỉ số (Accuracy, Recall, F1) của mô hình nhằm kiểm định lại khả năng hoạt động thực tế trên dữ liệu ẩn.
- **`baseline_models/` - Thuật Toán Cơ Sở:** Nơi chứa tập lệnh `train_baselines.py` giúp khởi tạo, huấn luyện và Benchmark các mô hình Học máy truyền thống (SVM, Naive Bayes, BiLSTM) trên cùng 1 tập Test để đem ra so sánh với model học sâu.
- **`model_load.py` - Module Quản lý Mô hình:** Cung cấp hàm nạp cấu hình Model và Tokenizer vào trong bộ nhớ để chuẩn bị cho giai đoạn dự đoán. Giúp tách biệt logic khởi tạo khỏi luồng API.
- **`app.py` - Khởi tạo Web Server:** Là tệp thực thi chính kết hợp **FastAPI** và giao diện, nhằm khởi chạy Backend, phục vụ UI đến người dùng, hứng các Request và tiến hành nội suy (Inference), sau đó đổ Response kết quả về.
- **`templates/` - Giao diện Web:** Chứa mã nguồn Frontend (bộ khung giao diện HTML và các cấu trúc UI).
- **`data/`**: Nơi lưu giữ raw data (Kaggle/Custom data) và các file kết quả `.csv` sau bước tiền xử lý.
- **`req.txt`**: Tập tin định nghĩa danh sách gói thư viện Python bổ sung bắt buộc cho dự án.
