# Ghi chú tài liệu OOD cho Mục 4.5 (T2 — RQ6)

Tài liệu tóm tắt các luận điểm, số liệu đối chứng và hướng giải thích phục vụ **Mục 4.5 (Thách thức T2: dịch chuyển phân phối ID $\to$ OOD trên CIFAR-10 $\to$ CIFAR-10.1 v6 — RQ6)**, trích trực tiếp từ hai bài báo trong `tai_lieu_tham_khao/selected/`.

---

## 1. Nguồn 1 — Fang et al. (ICML 2022)
**File:** `Fang2022_CLIP_Distributional_Robustness_ICML.pdf`  
**Tên bài:** *Data Determines Distributional Robustness in Contrastive Language Image Models (CLIP)*

### Luận điểm cốt lõi
1. **Phân phối dữ liệu tiền huấn luyện đa dạng mới là nguồn gốc chính của độ bền OOD (effective robustness):**
   - Thử nghiệm kiểm soát chéo trên ImageNet, YFCC và WIT cho thấy việc tăng quy mô dữ liệu đơn thuần, dùng giám sát ngôn ngữ khi huấn luyện, thêm câu nhắc khi suy luận (test-time prompts), hay dùng hàm mất mát tương phản (contrastive loss) **không tự tạo ra effective robustness**.
   - Độ bền OOD vượt trội của CLIP bắt nguồn chủ yếu từ **phân phối tiền huấn luyện đa dạng** (WebImageText — WIT).
2. **Fine-tuning trên phân phối hẹp làm suy giảm effective robustness:**
   - Bài báo dẫn kết quả của Andreassen et al. (2021) rằng việc fine-tune mô hình tiền huấn luyện trên một tập ID cụ thể làm **giảm đơn điệu effective robustness** so với Zero-shot ban đầu, dù độ chính xác ID tăng lên.
3. **Đo đúng độ dịch chuyển OOD phải tách ID accuracy khỏi OOD robustness:**
   - Không thể nhìn riêng Accuracy OOD hay riêng Accuracy ID để kết luận mô hình bền vững hơn; cần xét **độ sụt hiệu năng (Gap = Acc_ID - Acc_OOD)** giữa cặp tập ID và OOD tương ứng (như `CIFAR-10` vs `CIFAR-10.1 v6`).

### Cách vận dụng vào Mục 4.5 của đồ án
- **Giải thích nền Zero-shot mạnh trên OOD:** Zero-shot CLIP (`ViT-B/32`, `a photo of a {class}`) đã đạt **83,3%** (`1 666 / 2 000`) trên `CIFAR-10.1 v6` mà không cần bất kỳ ảnh support nào từ `CIFAR-10`, nhờ tiên nghiệm thị giác–ngôn ngữ đa dạng học từ WIT.
- **Giả thuyết cho hiện tượng tụt Gap ở Linear Probe / thích nghi có giám sát:** Khi Linear Probe (hoặc bộ phân loại học từ support `CIFAR-10`) chỉ nhìn vài ảnh mẫu `K`-shot thuộc phân phối thu thập riêng của `CIFAR-10`, biên quyết định bị kéo bám theo đặc trưng riêng của `CIFAR-10` (dataset bias). Do đó khi chuyển sang `CIFAR-10.1 v6` (ảnh thu thập mới theo quy trình tương tự nhưng lệch phân phối nhẹ), độ chính xác ID có thể tăng theo $K$ nhưng **Gap (pp)** có nguy cơ tăng theo nếu quá khớp vào support ID.
- **Vai trò của điều chuẩn $C$:** Cần kiểm tra xem trên Linear Probe, giá trị $C$ được chọn trên validation ID (`val` của CIFAR-10, 4 ảnh/lớp) có xu hướng chọn $C$ lớn (điều chuẩn yếu) ở $K=16$ dẫn tới sụt nhiều hơn trên `CIFAR-10.1 v6` so với $C$ nhỏ hay không.

---

## 2. Nguồn 2 — Tu et al. (2025)
**File:** `[][2025][Toward a Holistic Evaluation of Robustness in CLIP Models].pdf`  
**Tên bài:** *Toward a Holistic Evaluation of Robustness in CLIP Models*

### Số liệu và luận điểm cốt lõi
1. **Thiên lệch hình dạng (Shape Bias) của `ViT-B/32` qua các cách thích nghi (Bảng II, tr. 5):**
   - **Zero-shot `ViT-B/32`:** `0.575`
   - **Fine-tune trên 1K (supervised CE):** `0.401` *(giảm mạnh — chuyển sang dựa vào kết cấu/tín hiệu giả)*
   - **Contrastive FT:** `0.561`
   - **CoOp:** `0.549`
   - **Tip-Adapter:** `0.579` *(giữ nguyên và nhỉnh hơn nhẹ so với Zero-shot)*
2. **Vì sao thích nghi thuần Cross-Entropy dễ tổn thương OOD hơn Tip-Adapter (Mục IV-A(3), V(3), X-B):**
   - Học có giám sát thuần nhãn (supervised CE / không có ràng buộc gióng hàng văn bản–ảnh) dễ bám vào **tương quan giả (spurious correlations)** và **kết cấu cục bộ (texture bias)** trong tập huấn luyện ID, làm giảm hiệu chuẩn xác suất (calibration) và độ bền OOD.
   - Các phương pháp giữ tiên nghiệm Zero-shot như **Tip-Adapter** (trộn dự đoán cache $K$-shot với nhánh văn bản Zero-shot) bảo toàn được **shape bias (`0.579` vs `0.575`)** tốt hơn hẳn tinh chỉnh thuần CE (`0.401`).
3. **Nguồn tiền huấn luyện WIT của OpenAI CLIP (Mục V(1)–(2)):**
   - Cùng kiến trúc và mức ID accuracy tương đương, CLIP huấn luyện trên **WIT** (checkpoint OpenAI mà đồ án sử dụng) cho hành vi OOD nổi bật so với mô hình huấn luyện trên LAION.
4. **Vấn đề trùng lặp dữ liệu tiền huấn luyện (Dataset Overlap — Mục XI, tr. 15):**
   - Bài báo thảo luận trực tiếp rủi ro tập dữ liệu web quy mô lớn có thể vô tình chứa mẫu/lớp trùng với benchmark kiểm thử, nhưng chỉ ra rằng **so sánh tương đối giữa các phương pháp trên cùng một backbone** vẫn phản ánh đúng xu hướng đánh đổi ID–OOD.
   - Trong đồ án này: chúng ta đã kiểm sha256 từng ảnh chứng minh `CIFAR-10.1 v6` không trùng ảnh nào với train/val/test của `CIFAR-10`, đồng thời giữ cố định cùng backbone `ViT-B/32` cho cả Zero-shot, Linear Probe và Tip-Adapter nên phép so sánh `Gap_pp = Acc_ID - Acc_OOD` là công bằng.

---

## 3. Khung phân tích 4 bước khi có bảng kết quả Mục 4.5 (sau khi chạy thực nghiệm)
1. **Bảng định lượng chính (`evaluate.py` — `ood_summary.csv`):**
   - Báo cáo `Acc_ID (%)` (CIFAR-10 test, 10 000 ảnh), `Acc_OOD (%)` (CIFAR-10.1 v6, 2 000 ảnh) và `Gap_pp = Acc_ID - Acc_OOD` cho cả Zero-shot, Linear Probe ($K \in \{1,2,4,8,16\}$, trung bình 3 seed) và Tip-Adapter (training-free & Tip-Adapter-F).
2. **Kiểm chứng 2 giả thuyết từ y văn:**
   - *Giả thuyết A (từ Fang et al., 2022):* Linear Probe có tăng ID theo $K$ nhưng làm tăng `Gap_pp` (hoặc tụt dưới Zero-shot trên OOD ở $K$ nhỏ) do bám phân phối hẹp của `CIFAR-10` hay không?
   - *Giả thuyết B (từ Tu et al., 2025):* Tip-Adapter nhờ giữ nhánh Zero-shot có đạt **cân bằng ID–OOD tốt nhất** (giữ hoặc cải thiện ID nhưng hạn chế nới rộng `Gap_pp`) so với Linear Probe không?
3. **Phân tích lỗi theo lớp (`src/evaluate.py` — sụt giảm theo từng lớp):**
   - Liệt kê các lớp của `CIFAR-10` bị sụt nhiều nhất khi chuyển sang `CIFAR-10.1 v6` và đối chiếu cặp lớp dễ nhầm (nhóm động vật như `cat`/`dog`, `deer`/`horse` vs nhóm phương tiện `airplane`/`ship`/`truck`).
   - Liên hệ nhận xét về *shape vs texture bias*: nếu lớp dựa mạnh vào nền/kết cấu bị sụt mạnh ở Linear Probe nhưng đỡ hơn ở Zero-shot / Tip-Adapter, đó là bằng chứng thực nghiệm ủng hộ luận điểm của Tu et al. (2025).
4. **Kết luận thiết kế thực tiễn (nối sang Chương 5):**
   - Trả lời thẳng **RQ6**: Nêu rõ mức đánh đổi giữa lợi ích ID khi thêm ảnh mẫu và chi phí rủi ro sụt OOD, từ đó đề xuất khi nào nên giữ Zero-shot, khi nào nên dùng Linear Probe, và khi nào ưu tiên Tip-Adapter.
