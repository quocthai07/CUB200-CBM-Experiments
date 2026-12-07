# Đồ án cuối kỳ môn Học máy

**Độ chính xác và độ trung thực của Concept Bottleneck Models: So sánh thực nghiệm với mô hình hộp đen**

Khoa Công nghệ Thông tin · Trường Đại học Sư phạm TP.HCM

## Tổng quan

Đồ án đánh giá **Concept Bottleneck Models (CBM)** trên bài toán phân loại **200 loài chim** của CUB-200-2011. Mô hình Black-box dự đoán loài từ đặc trưng ảnh. Các CBM dự đoán **112 thuộc tính có thể diễn giải** như hình dạng mỏ, màu cánh và hoa văn đuôi, rồi dùng điểm thuộc tính để dự đoán loài.

| Câu hỏi | Thí nghiệm |
| --- | --- |
| **RQ1** · Dự đoán qua concept ảnh hưởng thế nào đến độ chính xác? | So sánh Top-1 test của Black-box, Independent, Sequential và Joint trên cùng split và seed. |
| **RQ2** · Concept được dự đoán đúng đến đâu và sửa concept ảnh hưởng thế nào đến dự đoán loài? | Đo concept accuracy, macro-F1 và vẽ đường Top-1 khi thay dần các nhóm concept bằng nhãn tham chiếu. |
| **RQ3** · Các biến thể thay đổi ra sao khi nhị phân hóa điểm concept? | Đối chiếu Top-1 với *soft–hard accuracy gap* khi dùng cùng label head với điểm sigmoid và điểm nhị phân. |

## Dữ liệu và thiết lập

| Hạng mục | Thiết lập |
| --- | --- |
| Dataset | CUB-200-2011 · **11.788 ảnh** · **200 loài** |
| Split | **5.394 train** · **600 validation** · **5.794 test**. Giữ test chính thức và tách validation từ train bằng seed `42`. |
| Nhãn concept | **112 thuộc tính** theo thứ tự của Koh et al. Nhãn theo loài được tổng hợp từ train. Nhãn theo từng ảnh và visibility được lưu cho phần đánh giá. |
| Backbone | **ResNet-50 `IMAGENET1K_V1` đóng băng**. Trích vector **2.048 chiều** một lần để dùng chung. |
| Profile `full` | **3 seed** `42`, `43`, `44`. Joint chạy **λ = 0.01, 0.1, 1**. |
| Chọn checkpoint | Dùng validation để chọn checkpoint. Tính kết quả cuối trên test với cùng `image_id`. |

| Mô hình | Cách huấn luyện |
| --- | --- |
| **Black-box** | Huấn luyện linear head dự đoán loài từ đặc trưng ảnh. |
| **Independent CBM** | Huấn luyện concept predictor và label head riêng. Label head học từ nhãn concept trên train và nhận điểm concept dự đoán khi đánh giá. |
| **Sequential CBM** | Dùng lại concept predictor. Label head học từ điểm concept dự đoán trên train. |
| **Joint CBM** | Huấn luyện đồng thời concept head và label head với cross-entropy cho loài và BCEWithLogitsLoss cho concept. Hệ số λ cân bằng hai loss. |

## Cấu trúc repository

| Thành phần | Nội dung |
| --- | --- |
| [notebooks/](notebooks/) | Chuẩn bị dữ liệu, trích đặc trưng, huấn luyện và đánh giá trên Colab. |
| [src/](src/) | Loader, tiền xử lý, danh sách 112 concept và code dùng chung. |
| [experiment_config.json](experiment_config.json) | Seed, số epoch, profile chạy, các giá trị λ và cấu hình đánh giá. |

Dataset, đặc trưng, checkpoint và bảng kết quả được lưu trong thư mục dự án trên Google Drive. Repository lưu code và các phiên bản notebook để theo dõi quá trình thực nghiệm.

## Chạy trên Google Colab

1. Tải mã nguồn từ repository rồi đặt thư mục dự án tại `MyDrive/CUB200_CBM_Experiments/`. Giữ hai thư mục `notebooks/` và `src/` cùng cấp với `experiment_config.json`.
2. Tạo `data/raw/` trong thư mục dự án trên Drive và đặt `CUB_200_2011.tgz` vào đó. Có thể đặt thêm gói `CUB200_CBM_Splits_112ConceptLabels_Loader.zip` để nhập lại split và nhãn đã chuẩn bị. [Tải dữ liệu CUB-200-2011](https://data.caltech.edu/records/65de6-vp158)
3. Mở các notebook bằng Colab theo thứ tự dưới đây và chọn **Run all**. Cấp quyền gắn Drive khi Colab yêu cầu. Ưu tiên GPU cho bước trích đặc trưng.

| Thứ tự | Notebook | Công việc |
| --- | --- | --- |
| 1 | [Prepare_CUB200_Data.ipynb](notebooks/Prepare_CUB200_Data.ipynb) | Chuẩn bị split, nhãn và 112 concept. |
| 2 | [Extract_ResNet50_Features.ipynb](notebooks/Extract_ResNet50_Features.ipynb) | Tạo cache đặc trưng cho train, validation và test. |
| 3 | [Train_BlackBox.ipynb](notebooks/Train_BlackBox.ipynb) | Chạy mô hình đối chứng. |
| 4 | [Train_Concept_Predictor.ipynb](notebooks/Train_Concept_Predictor.ipynb) | Huấn luyện bộ dự đoán concept dùng chung cho Independent và Sequential. |
| 5 | [Train_Independent_CBM.ipynb](notebooks/Train_Independent_CBM.ipynb) | Chạy Independent. |
| 6 | [Train_Sequential_CBM.ipynb](notebooks/Train_Sequential_CBM.ipynb) | Chạy Sequential. |
| 7 | [Train_Joint_CBM.ipynb](notebooks/Train_Joint_CBM.ipynb) | Chạy Joint theo từng λ và seed. |
| 8 | [Run_Concept_Count_Ablation.ipynb](notebooks/Run_Concept_Count_Ablation.ipynb) | So sánh Sequential với **112, 50 và 20 concept**. |
| 9 | [Evaluate_and_Compare_CBM_Models.ipynb](notebooks/Evaluate_and_Compare_CBM_Models.ipynb) | In kết quả, vẽ biểu đồ và xuất gói số liệu cho báo cáo. |

Profile mặc định là **full**. Có thể chọn **pilot** trong cấu hình để kiểm tra luồng bằng một seed và hai epoch. Khi chạy lại cùng cấu hình, notebook huấn luyện dùng kết quả đã hoàn tất hoặc tiếp tục từ `last.pt` đã lưu.

## Kết quả và báo cáo

Notebook đánh giá in **Top-1 accuracy, concept accuracy, macro-F1 và soft–hard accuracy gap** theo từng seed và tổng hợp **mean ± std**. Notebook cũng xuất đường intervention, bảng ablation và ví dụ định tính.

Với profile `full`, `run_status.csv` cho biết trạng thái của **18 lượt đánh giá** từ 6 cấu hình phân loại và 3 seed. Bảng số liệu CSV, biểu đồ PNG và cấu hình thực tế được gói trong `CUB200_CBM_Results_For_Report.zip` tại `report_results/` trên Drive.


## Tác giả

Đổng Quốc Thái

Trần Nguyễn Xuân Sơn
