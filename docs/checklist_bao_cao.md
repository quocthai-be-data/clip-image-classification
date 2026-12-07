# Checklist sửa báo cáo CLIP

Nguồn yêu cầu: `readme_requirement.md`. Đối chiếu trên `main.pdf` (5/12) cùng `docs/muc_3_4.tex`, `docs/muc_4_1.tex`.
Trạng thái: `[ ]` chưa làm · `[~]` đã viết bản sửa trong `docs/c1_c2_sua.tex`, chờ dán vào báo cáo · `[x]` đã vào báo cáo.
Kết quả kiểm ban đầu: 6 lỗi dính hẳn (2, 3, 4, 5, 7, 8), 2 lỗi dính một phần (1, 6).
Rà soát độc lập 7/12: `c1_c2_sua.tex` đã đối chiếu nguồn, điền CoCoOp và CLIP-Adapter, biên dịch thử bằng xelatex không lỗi.

## A. Tám lỗi thầy nêu

| # | Lỗi | Ban đầu | Sửa ở | Trạng thái |
|---|---|---|---|---|
| 1 | Framework chỉ nêu công đoạn, không gắn phương pháp cụ thể | Một phần | Ch1 §1.3.3 (viết lại, bỏ CLIP/ViT/LP khỏi framework; "mô tả học được" chỉ còn ở công đoạn 3, adapter thuộc công đoạn 2) | [~] |
| 2 | Xác định ẩn số cần tìm ở từng công đoạn | Dính | Ch1 §1.3.3 (bảng ẩn số) | [~] |
| 3 | Related works: SOTA, so sánh cùng cột tiêu chí theo công đoạn, cùng dàn bài | Dính | Ch2 §2.2 (mẫu 6 mục, đủ 6 giải pháp), §2.3 (bảng cột theo công đoạn) | [~] SOTA mới dừng ở 2022 |
| 4 | Giai đoạn học: input, groundtruth, cách gán nhãn, loss | Dính | Ch1 §1.3.4 (mức tổng quát, ba cách dùng nhãn), Ch2 §2.2 (từng giải pháp), Ch3 (chi tiết) | [~] Ch1–3 (nhãn chuẩn, loss, input của từng phương pháp ở Ch3) |
| 5 | Trình bày tiến trình học và kiểm thử để ra kết quả | Dính | Ch3 (sơ đồ + giải thuật). Ch1 chỉ có luồng tổng quát ở §1.3.3 | [~] Ch1 và Ch3 (sơ đồ có nét đứt học / nét liền kiểm thử, giải thuật gắn nhãn [Học]/[Kiểm thử]) |
| 6 | Độ đo độ chính xác và độ phức tạp; loss liên hệ với độ đo | Một phần | Ch1 §1.3.5 (độ đo), §1.3.4 (loss–độ đo, kể cả T3), Ch2 §2.2 mục (e), Ch4 §4.4 (số đo thật) | [~] Ch1–2, [ ] Ch4 |
| 7 | Mô tả dữ liệu: gán nhãn, số mẫu, đa dạng, tiêu chí chọn, thách thức | Dính | Ch1 §1.3.2 (bảng + tiêu chí chọn) | [~] còn cặp lớp nhầm của CIFAR-10 chờ Ch4 |
| 8 | Related works nêu khuyết điểm tồn đọng theo công đoạn, cần cải tiến chính xác hay độ phức tạp | Dính | Ch2 §2.4 | [~] |

## B. Thiếu so với yêu cầu chung

- [ ] Bảng phân công công việc có mốc thời gian (mục 2.9 trong hướng dẫn).
- [~] Chương 3 đã viết nháp (`docs/chuong_3.tex`, mục 3.4 là `docs/muc_3_4.tex`). Còn `[CHỖ ĐIỀN]`: mã nguồn ba phương pháp, ví dụ Pilot, bảng câu nhắc của CIFAR-10, Caltech-101, Flowers-102.
- [ ] Xác nhận với thầy: Tip-Adapter là giải pháp tiên tiến chính của Chương 3 (Zero-shot làm nền, Linear Probe làm đối chứng) hay phải chọn đúng một phương pháp.
- [ ] Chốt một mẫu câu nhắc: `muc_4_1.tex` và `env_check.py` dùng `a photo of a {class}` không dấu chấm cuối, Aircraft dùng `a photo of a {label}, a type of aircraft.` có dấu chấm. Chuẩn hóa tên lớp Caltech-101 (dấu gạch dưới).
- [~] P5 (Hiển): `src/linear_probe.py` và `tests/test_linear_probe.py` đã viết, test pass trên đặc trưng giả. Còn: chạy Pilot Linear Probe trên đặc trưng CLIP thật của CIFAR-10 và Caltech-101 ở K=1, 16, seed 1 (cần `encode.py` của Thái), rồi điền ví dụ Pilot vào mục 3.4.
- [ ] Chưa có script trích đặc trưng, `zero_shot.py`, `tip_adapter.py`: các câu trong Ch3 về kho đặc trưng, cắt 20 pixel của Aircraft đang viết ở thì tương lai.
- [ ] `timing.py` chỉ ghi bộ nhớ CUDA đỉnh (tổng, không phải phần tăng thêm) và không đo bộ nhớ trên CPU; Linear Probe fit trên CPU nên chưa có số bộ nhớ. Mục 3.6 đã nêu hạn chế này; cân nhắc mở rộng `timing.py` nếu cần số bộ nhớ.
- [ ] Chương 4 trống từ 4.2 đến 4.7, chưa có bảng kết quả. Môi trường phần cứng/phần mềm (`muc_4_1.tex`) chưa ghép vào PDF.
- [ ] Chương 5 trống.
- [ ] Chọn "một giải pháp tiên tiến" để trình bày ở Ch3: báo cáo đang trình bày ba phương pháp, cần hỏi lại thầy.
- [ ] Slide cập nhật theo bản báo cáo mới.
- [ ] Flowers-102 và Aircraft chưa có file chia trong repo (`splits/` chỉ có CIFAR-10, Caltech-101, CIFAR-10.1; `supports/` chỉ có CIFAR-10, Caltech-101). Số ảnh 4 093/408/2 463 và 3 334/400/3 333 hiện chỉ có trong `main.pdf`.
- [ ] Chưa có lượt chạy thực nghiệm nào: `src/` chỉ có `env_check.py`, `prepare_data.py`, `timing.py`; `logs/` chỉ có log env_check. §1.4 mới chỉ được nói "thiết kế 181 lượt", không được nói "đã cài đặt lại".

- [ ] SOTA: mọi giải pháp trong mục 2.2 đều từ 2021–2022. Để đạt yêu cầu "SOTA" của lỗi 3 cần tải và đọc thêm các bài mới hơn vào `tai_lieu_tham_khao/` rồi thêm vào mục 2.2 và Bảng 2.3 (không thêm khi chưa có nguồn).
- [~] Khi ghép 1.3.1 (Ch3 đã chứa thiết kế T1–T3, lưới siêu tham số, quy tắc chọn ở §3.6; còn phải bỏ Bảng 1.2 và các tham chiếu `protocol.yaml`, `challenges.yaml` khỏi Ch1): chuyển phần gắn với phương pháp (lưới $C_{\mathrm{lp}}$, $\alpha/\beta$, Bảng 1.2, đoạn "Nguồn của quy ước") sang mục 3.6 và 4.1, để Chương 1 không còn gắn phương pháp (lỗi 1 ở mức phát biểu bài toán).

## C. Lỗi riêng của báo cáo

- [ ] Ref [14] là Google Doc nội bộ nhưng được trích nhiều lần. Thay bằng bài báo gốc, hoặc bỏ phần dựa vào nó.
- [ ] Báo cáo nhắc file không có trong thư mục: `src/prepare_fine_data.py`, `tests/test_p3_fine.py`, `protocol.yaml`, `challenges.yaml`, `challenge_manifest.csv`, `manifest.csv`. Hai mục `.tex` còn nhắc `src/linear_probe.py` và `src/check_splits.py` cũng chưa có. Đưa file vào repo hoặc bỏ khỏi báo cáo.
- [~] §1.4 viết "dự kiến", chỉ nói thiết kế so sánh (viết lại trong `c1_c2_sua.tex`; giữ ý "thiết kế", không nói đã chạy).
- [ ] `muc_4_1.tex` dùng `\section`, cần đổi số mục khi ghép vào Ch4.
- [ ] Không có `main.tex` trong thư mục: ghép nội dung theo số mục vào bản gốc (Prism/Overleaf).
- [ ] Ref [1] là bản ICML nhưng phần còn lại của báo cáo (2.2.1, 1.3.3) trích theo số mục bản arXiv: "[1, Mục 3.1.4]" không tồn tại trong bản ICML; Linear Probe là Mục 3.3 (không phải 3.2); "Zero-shot thắng LP trên ResNet-50" là Hình 4 (không phải 5). Sửa ở mọi chỗ ngoài `c1_c2_sua.tex`.
- [ ] Báo cáo hiện tại (2.2.3) ghi Tip-Adapter-F "tối ưu bằng SGD" và "suy luận 10,42 ms" như thời gian mỗi ảnh. Bài gốc: phần cài đặt ghi AdamW, lr 0,001, batch 256; 10,42 ms đo với batch 32. Sửa nếu giữ đoạn đó.
- [ ] [12] được ghi là bản IJCV và [13] là bản ECCV, nhưng số mục/bảng trong báo cáo đối chiếu trên bản arXiv (2109.01134, 2207.09519). Kiểm lại số mục/bảng trên bản chính thức, hoặc ghi rõ trích bản arXiv.

## D. Việc cần xác minh trước khi nộp (đánh dấu `% KIỂM` trong `c1_c2_sua.tex`)

- [ ] Khóa `\cite` trong `c1_c2_sua.tex` khớp file `.bib` của nhóm (đã biên dịch thử với bib giả 10 khóa: radford2021, zhou2022, zhang2022tip, wei2022, recht2018, maji2013, caltech101, flowers102, zhou2022cocoop, gao2021adapter).
- [x] Tài liệu mới thêm (CoCoOp, CLIP-Adapter) được đối chiếu với trang gốc, kể cả năm và nơi đăng. CoCoOp: CVPR 2022 (bỏ số trang vì CVF và DBLP ghi khác nhau). CLIP-Adapter: IJCV 132(2):581–595, 2024, doi 10.1007/s11263-023-01891-x (online 9/2023). Mục .bib ở cuối `c1_c2_sua.tex`.
- [~] Mọi con số lấy từ bài gốc đã được đối chiếu với bản PDF trong `tai_lieu_tham_khao/` (xong cho `c1_c2_sua.tex`; phần còn lại của báo cáo chưa rà).
- [ ] Còn một dòng `% KIEM` trong `c1_c2_sua.tex`: thêm cặp lớp CIFAR-10 bị nhầm nhiều nhất khi có kết quả Chương 4.
