# Biên bản kiểm thử gói nộp (P8 — `CV-23`)

- **Người thực hiện:** Trần Phan Gia Hiển (24127161)
- **Ngày kiểm tra:** 20/12/2026
- **Mốc mã nguồn:** `main` (`9569bd5`) + bổ sung kiểm chứng LP/RQ4 nhánh `feat/hien-p7-p8`
- **Môi trường kiểm thử:** Windows 11, Python `3.13.14` (`.venv`), GPU `NVIDIA GeForce RTX 4060 Laptop`, `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, `scikit-learn 1.9.1`, OpenAI CLIP (`ViT-B/32`, commit `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`)

---

## 1. Bảng tổng hợp các lệnh kiểm định đã chạy

| Bước | Lệnh thực thi | Thời lượng / Phạm vi | Kết quả quan sát |
|---|---|---|---|
| 1 | `python src/check_splits.py` | 5/5 bộ dữ liệu (`cifar10`, `caltech101`, `cifar10_1_v6`, `flowers102`, `fgvc_aircraft`) | **`PASS`** cả 5 bộ (`49 960/40/10 000`; `4 128/400/1 249/2 465`; `2 000`; `4 093/408/1 633/2 463`; `3 334/400/3 333/3 333`) |
| 2 | `python src/check_manifest.py --verify-outputs --require-all-done` | Toàn bộ `181` bản ghi (`124` nền + `19` T2 + `38` T3) | **`PASS`** (`done=181, todo=0, failed=0, running=0, errors=0`) |
| 3 | `python src/aggregate_results.py --strict-existing` | Đối soát lại 181 tệp `results/predictions/*.csv` với `splits/` | **`OK`** xuất đủ 6 tệp (`summary.csv`, `challenge_summary.csv`, `ood_gap.csv`, `t1_errors.csv`, `t2_errors.csv`, `hierarchy_metrics.csv`) không sai lệch |
| 4 | `python -m unittest discover -s tests -p "test_*.py" -v` | Toàn bộ bộ kiểm thử tự động trong `tests/` (`24,16 s` trên bản sạch không có `features/` tại PR `#11`) | **`OK`** (`82` tests discovered: `81 passed, 1 skipped, 0 failed`; `TestRerunOnRealFeatures` tự bỏ qua khi thiếu `features/`; + `all linear probe/split/timing checks passed`) |
| 5 | `python src/lp_checks.py rerun` (chạy lại 4 cấu hình Linear Probe đại diện `K=16, seed=1` qua `src/run.py` vào thư mục tạm; `python src/lp_checks.py all` sinh lại cả `lp_c_sensitivity_val.csv`, `timing_summary_rq4.csv` và hai hình) | 4 tập (`cifar10`, `caltech101`, `flowers102`, `fgvc_aircraft:variant`) | **`100%` khớp** từng mẫu dự đoán (`pred_mismatch_count=0`, `delta_top1_pp=0.000000` trong `results/error_analysis/rerun_check_lp.csv`) |

---

## 2. Xác nhận trạng thái các sản phẩm đầu ra
- **Kho đặc trưng dùng chung (`features/`):** Đủ 5 bộ dữ liệu (`cifar10`, `caltech101`, `cifar10_1_v6` từ bản `encode.py` chuẩn trên `main`; `flowers102`, `fgvc_aircraft` từ `features_fine_vitb32.zip`), tổng dung lượng nén chia sẻ qua Drive `Data/`.
- **Bảng kết quả & hình vẽ P7 trong repo:**
  - Bảng chuẩn: `results/summary.csv` (44 dòng), `results/challenge_summary.csv` (21 dòng), `results/ood_gap.csv` (19 dòng), `results/hierarchy_metrics.csv` (19 dòng), `results/t1_errors.csv`, `results/t2_errors.csv`.
  - Phân tích lỗi & kiểm chứng P7 (`results/error_analysis/`): đầy đủ bảng lỗi của Khoa (`confusion_pairs.csv`, `method_comparison.csv`, `errors.csv`, `t1_transitions.json`, `t2_ood_per_class.csv`, `t3_hierarchy_errors.json`), bảng của Thái (`rerun_check_zs.csv`, `prompt_sensitivity_val.csv`, `representative_errors_k16_s1.csv`), và bảng của Hiển (`rerun_check_lp.csv`, `lp_c_sensitivity_val.csv`, `timing_summary_rq4.csv`).
  - Biểu đồ 300 DPI (`results/figures/`): đủ 13 hình (`4 kshot_*.png`, `4 tip_heatmap_*.png`, `t2_ood_gap.png`, `t3_hierarchy.png`, `error_cases_k16_s1.png`, `rq4_cost_comparison.png`, `lp_c_sensitivity.png`).

---

## 3. Ghi chú về chạy sạch từ thư mục trống
- Phiên kiểm thử trên được thực thi trong môi trường `.venv` đã cài đúng các phiên bản trong `requirements.txt` (khớp `environment.json`) trên nhánh `main` đầy đủ sau PR `#10` (`9569bd5`).
- Nếu dựng lại từ máy mới hoặc thư mục trống: cài môi trường theo `README.md`, tải dữ liệu thô (`data/`) hoặc giải nén 2 tệp `features_coarse_ood_vitb32.zip` và `features_fine_vitb32.zip` từ Drive `Data/` vào `features/`, sau đó chạy lần lượt 4 lệnh kiểm định ở Mục 1 để xác nhận lại toàn bộ kết quả.

---

## 4. Chạy sạch từ thư mục trống (22/12/2026)

- **Mốc mã nguồn:** clone mới của `main` (`e2b7d7e`) vào thư mục trống, môi trường `venv` mới, bộ đệm pip mới, trọng số CLIP tải mới.
- **Máy:** Windows 11, GPU RTX 4060 Laptop, cài theo `requirements.txt` (`torch 2.11.0+cu128`). Chưa có `README_final.md`, nên làm theo `requirements.txt` và `README.md`.
- **Dữ liệu:** ảnh gốc đọc từ thư mục có sẵn trên máy (git không lưu ảnh); đặc trưng của cả 5 tập được trích lại từ đầu, không chép từ `features/` cũ.

| Bước | Lệnh | Thời gian | Kết quả |
|---|---|---|---|
| 1 | `git clone <repo>` | 35 s | Đạt |
| 2 | `python -m venv venv` | 7 s | Đạt |
| 3 | `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128` | 1162 s | Đạt |
| 4 | `python src/env_check.py` (tải và nạp ViT-B/32) | 139 s | Đạt |
| 5 | `python src/check_splits.py` | 1 s | 5/5 `PASS` |
| 6 | `python src/encode.py --dataset <tập> --device cuda --data-dir <ảnh gốc>` (CIFAR-10.1 thêm `--splits test`) | cifar10 41 s, caltech101 56 s, cifar10_1_v6 14 s, flowers102 79 s, fgvc_aircraft 149 s | Đạt |
| 7 | `python -m unittest discover -s tests` | 36 s | 82/82 `OK` |
| 8 | `python src/zero_shot.py --self-test` | 1 s | Đạt |
| 9 | `python src/check_manifest.py --verify-outputs --require-all-done` | 2 s | `PASS`, done=181, errors=0 |
| 10 | `python src/aggregate_results.py --strict-existing` (trên kết quả đã nộp) | 3 s | Cả 6 bảng sinh lại khớp bản đã nộp |
| 11 | `python src/run.py --results-dir <tạm> --warmup 0 --repeats 1` (chạy lại 181 lượt) | 231 s | 181 chạy, 0 lỗi |
| 12 | `python src/aggregate_results.py --strict-existing` (trên kết quả chạy lại) | 4 s | Đạt |
| 13 | `python src/lp_checks.py all --out-dir <tạm> --fig-dir <tạm>` | 21 s | `lp_c_sensitivity_val.csv`, `timing_summary_rq4.csv` khớp (hai bảng này chỉ đọc lại `results/` đã nộp, nên chỉ cho thấy script cho kết quả ổn định, không chứng minh thí nghiệm tái lập); `rerun_check_lp.csv` khác (xem dưới) |

**Trạng thái hội tụ (chạy lại):** 78 log, 468/468 lần fit hội tụ, tối đa 210 vòng lặp (bản đã nộp: tối đa 194).

**Độ tái lập so với kết quả đã nộp (181 lượt, 730 745 dự đoán):**

- 157 lượt trùng Top-1. 24 lượt lệch, tất cả là Linear Probe trên FGVC-Aircraft (21) và Flowers102 (3). Zero-shot, Tip-Adapter và toàn bộ CIFAR-10, Caltech-101, CIFAR-10.1 trùng Top-1.
- 31 lượt có dự đoán khác (2 469 ảnh): Linear Probe FGVC-Aircraft 25, Linear Probe Flowers102 3, Tip-Adapter FGVC-Aircraft 3 (3 lượt này đổi dự đoán nhưng Top-1 không đổi). Lệch Top-1 lớn nhất: 2,79 điểm (`t3 family linear_probe K=4 s2`); trong 7 lượt lệch lớn tiếp theo, tối đa 0,33 điểm.
- **Quan sát khi trích lại đặc trưng:** Theo `meta.json`, cache Fine lịch sử ghi môi trường CPU với Python `3.13.17` và `torch 2.14.1+cpu`. So với cache đó, lần trích lại trên GPU ghi nhận chênh lệch vector tối đa khoảng `1e-5` ở phần lớn phép đối chiếu, riêng Flowers102 Test tối đa `9,5e-3`. Đặc trưng của ba tập Coarse/OOD khớp trong lần đối chiếu này. Quy trình chạy sạch vừa trích lại đặc trưng vừa fit lại, nên chưa cô lập được ảnh hưởng riêng của mỗi bước.
- **Đối chứng giữ nguyên đặc trưng Fine (báo cáo §5.2):** Áp lại 48 bộ hệ số Linear Probe đã lưu trên cùng đầu vào cho dự đoán khớp cả 48 lượt. Khi fit lại trên Linux với cùng kho đặc trưng và các phiên bản thư viện số đã ghim, 25/48 lượt đổi Top-1, với độ lệch tuyệt đối lớn nhất 2,7903 điểm phần trăm. Đây là phép kiểm riêng với lần chạy sạch 181 lượt nêu trên. Nguyên nhân sai lệch chưa được xác định đầy đủ. Ba ca đối chứng trên môi trường tạo kết quả gốc chưa có xác nhận. Các bảng Test tiếp tục dùng snapshot `b3d04ba`.
- Vì vậy `summary.csv`, `challenge_summary.csv`, `hierarchy_metrics.csv`, `t1_errors.csv` sinh từ lần chạy lại khác bản đã nộp; `ood_gap.csv` và `t2_errors.csv` trùng.
- **Chưa kiểm:** `notebooks/demo.ipynb` (`requirements.txt` không có Jupyter).
- **Đo lại thời gian (22/12):** `results/timing.csv` do ba thành viên chạy riêng nên thời gian không so được với nhau. Cả 181 lượt được đo lại trên cùng một máy (i7-14650HX) vào `results/timing_same_machine.csv`, Top-1 trùng 181/181; `timing_summary_rq4.csv` và `rq4_cost_comparison.png` từ nay lấy từ tệp này.
- **Cập nhật mốc `main @ 5f5331a`:** Tổng bộ kiểm thử hiện tại là **`83` tests** (`83/83 PASS` khi có `features/`, `82 passed + 1 skipped` khi không có `features/`). Lệnh `python src/aggregate_results.py --strict-existing` không còn cần truyền cờ `--predictions-dir` (đã mặc định trỏ tới `<results-dir>/predictions`).

---

## 5. Trạng thái chốt P8
- **`notebooks/demo.ipynb`:** Tại mốc P8 ban đầu, chưa kiểm qua Jupyter trong môi trường sạch. Kết quả Windows của bản demo đã vá được cập nhật ở Mục 6.
- **`README_final.md`:** Đã tạo tại thư mục gốc repository với cấu trúc 8 thư mục gói nộp, trình tự lệnh tái lập trọn gói và quy ước RQ4 (`results/timing_same_machine.csv`).
- **Cấu trúc 8 thư mục gói nộp bài:** `configs/`, `src/`, `tests/`, `splits/`, `supports/`, `results/`, `notebooks/`, `docs/` *(không commit `data/` và `features/`)*.

## 6. Kiểm thử demo Jupyter trên Windows (hồ sơ v4)

- **Định danh bản demo:** snapshot Test `b3d04bafad47b73403fed762ecfdc60c63165013` + `demo_v3_from_b3d04ba.patch` hoặc `demo_v3_overlay_from_b3d04ba.zip`. Chọn một cách dựng trên checkout riêng của snapshot. SHA-256 của `notebooks/demo.ipynb`: `9cb0473f031bd1140ddaffdcaaca084184e3bf5b3d36255e637dae44a8af9dc4`.
- **Windows, Python 3.13.17:** 54/54 ca chính và 7/7 ca bổ sung qua kernel Jupyter; 6/6 ca dự phòng chạy các ô theo thứ tự với CLIP ViT-B/32 trên ảnh mẫu; 108/108 unit test. Trong ma trận chính, 29/29 ca `official_test` có Top-5 khớp phương pháp và mã lượt chạy trong manifest. SHA-256 trước/sau khớp ở cả 948 tệp Test và đặc trưng được bảo vệ.
- **Bằng chứng:** biên bản `demo_jupyter_handoff_20261224_v4.md` trong gói bàn giao `CLIP_Demo_Handoff_v4`. Đối chiếu ma trận và log chính trong `windows_v4_full_matrix.json`, `jupyter_v4_full.log`; các ca bổ sung trong `ab_supplemental_checks_v4.json`; dự phòng trong `real_fallback_matrix_v4.json`, `real_fallback_v4.log`; unit test trong `unittest_windows_v4.log`. Hash và kernel được ghi trong `demo_v3_file_checksums_v4.json`, `patch_and_kernel_check_v4.json`.

Các ca bổ sung xác nhận đầu ra dự phòng ghi đúng phương pháp đã chạy và nguồn ảnh mẫu, đồng thời giá trị `MODE` sai bị chặn trước khi nạp dữ liệu Test. Mẫu số 29 là phần đối chiếu bên trong ma trận 54 ca.
