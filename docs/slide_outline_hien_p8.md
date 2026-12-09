# Dàn ý 5 Slide P8 — Phần của Trần Phan Gia Hiển (24127161)

Phạm vi theo `Lo_trinh_do_an_CLIP.pdf` (CV-23, P8): **5 slide** phụ trách các nội dung:
1. Dữ liệu Coarse & tập đích OOD (`CIFAR-10`, `Caltech-101`, `CIFAR-10.1 v6`)
2. Phương pháp đối chứng **Linear Probe** (ẩn số, cách học, chọn $C$, quy trình kiểm thử)
3. Chi phí tính toán & bộ nhớ (**RQ4** — đo thời gian bằng `src/timing.py` & bảng tham số học)
4. Kết quả thách thức **T2: Dịch chuyển phân phối OOD** (`CIFAR-10` $\to$ `CIFAR-10.1 v6` — **RQ6**)
5. Phân tích sâu OOD theo lớp & tổng kết đóng góp phần việc cá nhân

> **Nguyên tắc đồng bộ báo cáo:** Bám sát cách tách **Khung thực nghiệm độc lập phương pháp (Ch1)** vs **Chi tiết từng phương pháp (Ch3–Ch4)** trong `docs/checklist_bao_cao.md`; mọi ô `[ĐIỀN SỐ SAU KHI CHẠY]` sẽ điền đúng từ CSV log sau khi có đặc trưng `encode.py`.

---

## Slide 1 — Dữ liệu Coarse-grained & Tập OOD (`CIFAR-10.1 v6`)
- **Mục tiêu slide:** Cho thấy quy chuẩn chia dữ liệu sạch, không rò rỉ nhãn/ảnh, và cách tạo tập support $K$-shot tái lập được.
- **Nội dung chính (3 khối ngắn trên slide):**
  1. **Bảng phân vùng thực tế (`docs/muc_4_1.tex`):**
     - `CIFAR-10` (10 lớp, $32\times 32$): `49 960` train | `40` val (4 ảnh/lớp, seed `2026`) | `10 000` test.
     - `Caltech-101` (100 lớp, bỏ `BACKGROUND_Google` & `Faces_easy`, chia 50/20/30 theo quy ước CoOp/Tip-Adapter): `4 128` train | `400` val (chọn từ `1 649` val_pool) | `2 465` test.
     - `CIFAR-10.1 v6` (tập đích OOD, 10 lớp $\times$ 200 ảnh): `2 000` test, **không có sha256 nào trùng** với train/val/test của `CIFAR-10`.
  2. **Giao thức tập support $K$-shot:**
     - 3 seed (`1, 2, 3`) $\times$ 5 mức $K \in \{1, 2, 4, 8, 16\}$ $\Rightarrow$ 15 tệp CSV mỗi bộ (`supports/`).
     - Lấy tiền tố lồng nhau theo cùng seed ($K=1 \subset K=2 \subset \dots \subset K=16$) để tách biến động dữ liệu khi tăng $K$.
  3. **Kiểm chứng sanity check:**
     - Zero-shot `ViT-B/32` trên `CIFAR-10.1 v6` đạt **83,3% (1 666 / 2 000)** $\Rightarrow$ xác nhận khớp hoàn toàn thứ tự 10 nhãn `CIFAR-10`.
- **Ghi chú trình bày (~45 giây):** Nhấn mạnh điểm mạnh về kiểm soát trùng lặp bằng sha256 pixel RGB và tập val cố định 4 ảnh/lớp dùng chung cho tất cả phương pháp.

---

## Slide 2 — Phương pháp đối chứng: Linear Probe trên đặc trưng đóng băng
- **Mục tiêu slide:** Trình bày đủ cả giai đoạn **Học** và **Kiểm thử** theo đúng lỗi 2, 4, 5 thầy dặn.
- **Nội dung chính (4 hộp + sơ đồ luồng):**
  1. **Đầu vào & đóng băng:** Đặc trưng ảnh $f(x) \in \mathbb{R}^{512}$ kiểu `float32`, chuẩn hóa L2 từ CLIP `ViT-B/32` (đóng băng toàn bộ backbone).
  2. **Ẩn số cần học:** Ma trận trọng số $W \in \mathbb{R}^{C_{\text{lớp}} \times 512}$ và bias $b \in \mathbb{R}^{C_{\text{lớp}}}$ (không dùng câu nhắc văn bản).
  3. **Hàm mục tiêu & tối ưu (`src/linear_probe.py`):**
     - Hồi quy logistic đa lớp (Cross-Entropy + điều chuẩn $L_2$ tỉ lệ nghịch $C$), giải bằng `L-BFGS` (`max_iter=1000`, `warm_start=True`, `random_state=2026`).
     - Quét lưới $C \in \{0{,}001;\ 0{,}01;\ 0{,}1;\ 1;\ 10;\ 100\}$; chọn $C^*$ trên tập `val` theo thứ tự ưu tiên: **(1) Val Top-1 $\uparrow$ $\to$ (2) Val MPCA $\uparrow$ $\to$ (3) $C$ nhỏ hơn**.
  4. **Kiểm thử & OOD (không fit lại):** Nạp bộ trọng số `W, b` của $C^*$ từ file `.npz` để chấm thẳng cả test ID lẫn `CIFAR-10.1 v6`.
- **Ghi chú trình bày (~60 giây):** Làm rõ vì sao Linear Probe là **mốc đối chứng thuần thị giác** rất quan trọng: nó chỉ học từ ảnh support mà bỏ qua kênh văn bản của CLIP.

---

## Slide 3 — Chi phí tính toán & Bộ nhớ (RQ4)
- **Mục tiêu slide:** Trả lời **RQ4** bằng số đo thực chứng (thời gian `warmup=1, repeats=3` + số tham số học) thay vì chỉ nói chung chung.
- **Nội dung chính:**
  1. **Bảng so sánh 3 phương pháp (`[ĐIỀN SỐ TỪ aggregate_results.py]`):**
     - **Số tham số cần lưu/học:** Zero-shot = $0$ tham số học (chỉ $C_{\text{lớp}} \times 512$ text prototypes); Linear Probe = $(512+1)\times C_{\text{lớp}}$ tham số; Tip-Adapter = cache $N=K \cdot C_{\text{lớp}}$ vector ($N \times 512$), bản `-F` tinh chỉnh thêm ma trận key.
     - **Thời gian thích nghi (s):** Zero-shot (tạo text prototype) vs Linear Probe (`sweep_c` 6 mức $C$ trên CPU) vs Tip-Adapter (training-free / `-F`).
     - **Thời gian suy luận (ms / batch) & Peak CUDA memory (MB):** `[ĐIỀN TỪ timing_summary.csv]` *(ghi chú rõ Linear Probe fit trên CPU nên `peak_mem_mb` không đo qua CUDA allocator như ghi ở Mục 3.6)*.
  2. **Biểu đồ đề xuất:** Scatter / Bar trade-off **Thời gian thích nghi (trục X) vs Mean Top-1 Accuracy ở $K=16$ (trục Y)** cho thấy điểm cân bằng giữa Zero-shot, Linear Probe và Tip-Adapter.
- **Ghi chú trình bày (~50 giây):** Nhấn mạnh góc nhìn kỹ thuật: chi phí trích đặc trưng chỉ trả **1 lần duy nhất**, sau đó Linear Probe và Tip-Adapter cạnh tranh nhau ở tốc độ thích nghi và độ nhạy dữ liệu ít mẫu.

---

## Slide 4 — Thách thức T2: Dịch chuyển phân phối ID $\to$ OOD (RQ6)
- **Mục tiêu slide:** Trình bày kết quả chính của cặp **CIFAR-10 (ID) $\to$ CIFAR-10.1 v6 (OOD)** và so sánh mức độ sụt `Gap_pp`.
- **Nội dung chính:**
  1. **Bảng định lượng T2 (`[ĐIỀN TỪ ood_summary.csv]`):**
     - Hàng: Zero-shot (`Acc_ID`, `Acc_OOD = 83,3%` ở bước sanity check, `Gap_pp`), Linear Probe ($K=1,4,16$), Tip-Adapter ($K=1,4,16$), Tip-Adapter-F ($K=1,4,16$).
     - Độ đo chính: $\text{Gap (pp)} = \text{Acc}_{\text{CIFAR-10}} - \text{Acc}_{\text{CIFAR-10.1 v6}}$.
  2. **Biểu đồ đề xuất (2 đường hoặc Slope chart):**
     - Đường nối **ID vs OOD** theo $K$ cho thấy Accuracy ID tăng có kéo theo OOD tăng tương ứng hay làm `Gap` nới rộng ra.
  3. **Nhận định đối chiếu y văn (`docs/ood_notes_m4_5.md`):**
     - Fang et al. (2022): Độ bền OOD gốc đến từ phân phối WIT đa dạng; tinh chỉnh trên tập ID hẹp làm xói mòn *effective robustness*.
     - Tu et al. (2025): Tinh chỉnh thuần Cross-Entropy dễ tụt *shape bias* (`0.575 -> 0.401`), trong khi Tip-Adapter bảo toàn được tiên nghiệm Zero-shot (`0.579`).
- **Ghi chú trình bày (~60 giây):** Chỉ rõ xem trong thực nghiệm của nhóm, Linear Probe hay Tip-Adapter bị nới rộng `Gap` nhiều hơn, và ngưỡng $K$ nào giúp OOD thắng lại Zero-shot.

---

## Slide 5 — Phân tích lỗi OOD theo lớp & Tổng kết phần việc
- **Mục tiêu slide:** Đi từ con số tổng quát xuống lỗi cụ thể (theo đúng yêu cầu "không chỉ báo mỗi con số tổng" của thầy) và khép lại rõ đóng góp cá nhân.
- **Nội dung chính:**
  1. **Top lớp sụt giảm mạnh nhất khi chuyển sang `CIFAR-10.1 v6` (`[ĐIỀN TỪ evaluate.py]`):**
     - So sánh nhóm lớp dễ giữ phong độ (phương tiện có biên dạng rõ như `airplane`, `ship`, `automobile`) vs nhóm lớp dễ sụt/nhầm (`cat`, `dog`, `deer`, `frog`...) kèm 2–3 ví dụ ảnh/cặp nhầm tiêu biểu.
     - Giải thích cơ chế: khi ảnh OOD đổi góc chụp, bối cảnh thu thập và tỉ lệ nền mới, bộ phân loại dựa nặng vào đặc trưng tương quan cục bộ của `CIFAR-10` dễ sai hơn nhánh giữ tiên nghiệm ngữ nghĩa Zero-shot.
  2. **Bảng tổng hợp đóng góp phần việc (Hiển — 24127161):**
     - Chuẩn bị & kiểm định dữ liệu Coarse + OOD (`prepare_data.py`, `splits/`, `supports/`, `muc_4_1.tex`).
     - Cài đặt & kiểm thử Linear Probe (`linear_probe.py`, `test_linear_probe.py`), đo chi phí (`timing.py`), chuẩn bị tổng hợp kết quả (`aggregate_results.py`).
     - Phân tích thực nghiệm RQ4 & T2 OOD (Mục 4.4, Mục 4.5).
- **Ghi chú trình bày (~45 giây):** Kết nối mượt sang phần Chương 5 (Tổng kết & Hướng phát triển) hoặc phần tiếp theo của thành viên kế tiếp.
