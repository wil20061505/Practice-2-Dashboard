# PRACTICE 2 — CIFAR-10 Classification with Pre-trained Models

## 1. Project Overview

Dự án xây dựng pipeline phân loại ảnh trên bộ dữ liệu **CIFAR-10** bằng PyTorch, tập trung vào việc tải, điều chỉnh, huấn luyện và đánh giá các mô hình CNN đã được huấn luyện trước.

Ba mô hình được so sánh:

- **ResNet18**
- **VGG16**
- **DenseNet121**

Ngoài các mô hình pre-trained, dự án còn sử dụng **ResNet18 trích xuất đặc trưng kết hợp Logistic Regression** làm baseline để đối chiếu hiệu quả.

Toàn bộ quy trình được tổ chức trong Jupyter Notebook, từ chuẩn bị dữ liệu đến đánh giá, trực quan hóa kết quả và triển khai dự đoán.

## 2. Problem Statement

CIFAR-10 là bài toán phân loại ảnh gồm 10 lớp. Mục tiêu của dự án là khảo sát khả năng áp dụng các kiến trúc CNN pre-trained vào bài toán này, đồng thời so sánh hiệu quả giữa các mô hình trong cùng quy trình thực nghiệm.

Dự án hướng đến việc trả lời các câu hỏi:

- Mô hình nào đạt hiệu quả phân loại tốt nhất trên tập CIFAR-10?
- Việc fine-tune mô hình pre-trained có hiệu quả như thế nào?
- Các mô hình khác nhau ra sao về số lượng tham số và kết quả đánh giá?
- Những lớp ảnh nào thường bị phân loại nhầm?
- Các mô hình CNN được huấn luyện có cải thiện so với baseline ResNet18 + Logistic Regression hay không?

## 3. Main Features

- Cài đặt thư viện, thiết lập seed và tự động chọn thiết bị tính toán (`device`).
- Cấu hình số lượng mẫu train/validation/test, số epoch, patience và các mô hình cần chạy.
- Tải và chia bộ dữ liệu CIFAR-10 thành train, validation và test.
- Tiền xử lý ảnh và áp dụng data augmentation cho tập huấn luyện.
- Thực hiện EDA: kiểm tra kích thước dữ liệu, phân bố lớp và hiển thị ảnh mẫu.
- Xây dựng baseline bằng ResNet18 trích xuất đặc trưng kết hợp Logistic Regression.
- Tải ResNet18, VGG16, DenseNet121 pre-trained và thay đổi lớp phân loại cuối cho 10 lớp CIFAR-10.
- Hỗ trợ cấu hình freeze các lớp nền hoặc fine-tune mô hình.
- Huấn luyện mô hình với loss, optimizer, scheduler, early stopping và lưu checkpoint.
- Ghi lịch sử huấn luyện và theo dõi bằng TensorBoard.
- So sánh kết quả giữa các mô hình bằng bảng và biểu đồ.
- Đánh giá bằng confusion matrix, classification report và phân tích ảnh dự đoán sai.
- Lưu mô hình tốt nhất và cung cấp hàm `predict()` để dự đoán ảnh mới.

## 4. System Architecture

```text
CIFAR-10 Dataset
       |
       v
Data Preparation
(Transform, Augmentation, Train/Val/Test Split)
       |
       +------------------------------+
       |                              |
       v                              v
Baseline                         Pre-trained CNNs
ResNet18 Feature Extractor       ResNet18 / VGG16 / DenseNet121
       |                              |
       v                              v
Logistic Regression             Replace Classifier Head
                                      |
                                      v
                              Freeze / Fine-tune
                                      |
                                      v
                                  Training
                    (Loss, Optimizer, Scheduler, Early Stopping)
                                      |
                                      v
                               Model Evaluation
                   (Accuracy, Loss, Confusion Matrix, Report)
                                      |
                     +----------------+----------------+
                     |                |                |
                     v                v                v
               Comparison        Error Analysis    Checkpoint
               Dashboard         Misclassified     + predict()
                                      |
                                      v
                                  TensorBoard
```

## 5. Folder Structure

Cấu trúc thư mục gợi ý dựa trên notebook hiện tại và các đầu ra dự kiến:

```text
Practice2_CIFAR10/
│
├── practice2.ipynb
│
├── models/
│   ├── resnet18_best.pt
│   ├── vgg16_best.pt
│   └── densenet121_best.pt
│
├── outputs/
│   ├── comparison_results.csv
│   ├── model_comparison.png
│   ├── loss_accuracy.png
│   ├── confusion_matrix/
│   └── classification_reports/
│
├── runs/
│   └── tensorboard/
│
├── docs/
│   └── report.docx
│
└── requirements.txt
```

> Các thư mục và tệp trong `models/`, `outputs/`, `runs/`, `docs/` là đầu ra dự kiến; notebook cần được chạy để tạo chúng.

## 6. Installation and Setup

### Prerequisites

- Python 3.10 trở lên (khuyến nghị dùng môi trường tương thích với phiên bản PyTorch đang cài).
- Jupyter Notebook hoặc JupyterLab.
- VS Code có hỗ trợ Jupyter, hoặc môi trường notebook tương đương.
- Kết nối Internet lần đầu để tải CIFAR-10 và trọng số pre-trained.
- GPU NVIDIA và CUDA tương thích là tùy chọn; dự án có thể chạy trên CPU nhưng thời gian huấn luyện sẽ lâu hơn.

### Installation

Tạo và kích hoạt môi trường ảo trên Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Cài đặt các thư viện cần thiết:

```powershell
python -m pip install --upgrade pip
pip install torch torchvision scikit-learn numpy pandas matplotlib seaborn tensorboard tqdm jupyter
```

Nếu sử dụng GPU, hãy cài phiên bản PyTorch tương ứng với CUDA và phần cứng từ trang cài đặt chính thức của PyTorch.

### Configuration

Notebook có khu vực cấu hình các tham số chính:

- `device`: thiết bị chạy mô hình, CPU hoặc GPU.
- `N_TRAIN`, `N_VAL`, `N_TEST`: số lượng mẫu dùng cho các tập dữ liệu.
- `EPOCHS`: số epoch huấn luyện tối đa.
- `PATIENCE`: số epoch chờ trước khi early stopping.
- `CONFIGS`: cấu hình các mô hình và phương pháp huấn luyện.
- `CLASSES`: danh sách 10 nhãn CIFAR-10.
- `seed`: seed để hỗ trợ tái lập kết quả thực nghiệm.

Điều chỉnh các tham số trong notebook trước khi chạy. Đảm bảo tổng số mẫu được chọn không vượt quá kích thước dữ liệu tương ứng.

## 7. Usage

1. Mở `practice2.ipynb` bằng Jupyter Notebook, JupyterLab hoặc VS Code.
2. Chọn kernel thuộc môi trường Python đã cài các thư viện.
3. Chạy các cell theo thứ tự từ đầu notebook.
4. Notebook sẽ chuẩn bị dữ liệu, thực hiện EDA, chạy baseline, xây dựng mô hình, huấn luyện và đánh giá.
5. Theo dõi kết quả so sánh, biểu đồ, confusion matrix và classification report tại các phần dashboard/đánh giá.
6. Sử dụng checkpoint được lưu và hàm `predict()` để dự đoán ảnh khi phần triển khai đã được chạy.

Để theo dõi TensorBoard, chạy lệnh tại terminal trong thư mục dự án:

```powershell
tensorboard --logdir runs
```

Sau đó mở địa chỉ local được TensorBoard hiển thị trong terminal.

## 8. Testing

Notebook hiện tổ chức kiểm tra và đánh giá thông qua các bước thực nghiệm. Có thể xác minh pipeline bằng cách:

- Kiểm tra dữ liệu tải thành công và có đủ 10 lớp.
- Kiểm tra kích thước batch đầu vào và nhãn đầu ra.
- Kiểm tra output của mỗi mô hình có 10 logits cho mỗi ảnh.
- Kiểm tra loss có thể tính toán và quá trình huấn luyện không phát sinh lỗi.
- Kiểm tra checkpoint được lưu và có thể nạp lại.
- Kiểm tra hàm dự đoán trả về nhãn thuộc CIFAR-10.
- Đối chiếu Accuracy, Loss, Confusion Matrix và Classification Report trên cùng tập test.

## 9. Example Input and Output

### Input

Một batch ảnh CIFAR-10 sau tiền xử lý có dạng:

```text
Images: Tensor [batch_size, 3, 32, 32]
Labels: Tensor [batch_size]
```

Mỗi ảnh có kích thước 32 × 32 pixel, gồm 3 kênh màu RGB. Nhãn là số nguyên từ 0 đến 9.

### Output

Mô hình phân loại trả về logits cho 10 lớp:

```text
Logits: Tensor [batch_size, 10]
Predicted class: class index from 0 to 9
```

Tên lớp dự đoán được tra cứu từ danh sách `CLASSES` trong notebook.

## 10. Results

Notebook được thiết kế để ghi nhận và so sánh các kết quả sau:

- Test Accuracy và các chỉ số phân loại liên quan.
- Training Loss và Validation Loss theo epoch.
- Số lượng tham số của từng kiến trúc.
- Kết quả baseline ResNet18 Feature Extractor + Logistic Regression.
- Confusion Matrix và Classification Report.
- Các ảnh được dự đoán sai và phân tích lỗi.
- So sánh tổng quan ResNet18, VGG16 và DenseNet121.

**Chưa ghi số liệu kết quả cụ thể trong README này**, vì notebook được cung cấp hiện là notebook khung với các cell code chưa có nội dung thực thi. Cần chạy và hoàn thiện notebook trước khi đưa số liệu vào báo cáo.

## 11. Limitations

- Notebook hiện là khung quy trình; các cell code cần được hoàn thiện trước khi chạy end-to-end.
- Thời gian huấn luyện có thể lớn, đặc biệt khi fine-tune nhiều mô hình trên CPU.
- Kết quả phụ thuộc vào cấu hình, seed, cách chia dữ liệu, augmentation và thiết bị chạy.
- Các mô hình pre-trained có thể được huấn luyện ban đầu trên ImageNet, trong khi CIFAR-10 có ảnh kích thước nhỏ; việc điều chỉnh transform và classifier head cần được thực hiện phù hợp.
- Kết quả trên CIFAR-10 không đảm bảo khả năng tổng quát hóa sang bộ dữ liệu hoặc miền ảnh khác.

## 12. Future Improvements

- Hoàn thiện notebook thành các module Python riêng để dễ bảo trì và tái sử dụng.
- Thử nghiệm nhiều chiến lược freeze và fine-tune.
- Tối ưu learning rate, batch size, optimizer và augmentation.
- Bổ sung các chỉ số như Precision, Recall, F1-score theo lớp và macro average.
- Thực hiện nhiều lần chạy với seed khác nhau để đánh giá độ ổn định.
- Bổ sung kiểm thử tự động cho data pipeline, model output và hàm dự đoán.
- Xây dựng giao diện demo dự đoán ảnh.
- So sánh tốc độ huấn luyện, thời gian inference và số tham số bên cạnh độ chính xác.

## 13. Contributors

Dự án được chia thành 6 vai trò theo notebook:

| Thành viên | Phần phụ trách |
|---|---|
| 1. Trưởng nhóm | Cài đặt môi trường, cấu hình |
| 2. Dữ liệu | Chuẩn bị dữ liệu, EDA |
| 3. Baseline và kiến trúc | Baseline, tải/điều chỉnh mô hình, khám phá kiến trúc |
| 4. Huấn luyện | Loss, training loop, optimizer, scheduler, early stopping, checkpoint, TensorBoard log |
| 5. Dashboard | Bảng/biểu đồ so sánh, lịch sử loss-accuracy, confusion matrix, TensorBoard |
| 6. Đánh giá và triển khai | Classification report, phân tích lỗi, lưu mô hình, hàm predict, kết luận |

Điền họ tên thành viên và cập nhật phần đóng góp thực tế trước khi nộp dự án.
