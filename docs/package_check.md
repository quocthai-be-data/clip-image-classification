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
| 4 | `python -m unittest discover -s tests -p "test_*.py" -v` | Toàn bộ bộ kiểm thử tự động trong `tests/` (`24,16 s` trên bản sạch không có `features/`) | **`OK`** (`82/82` `unittest` pass, 1 test chạy lại trên đặc trưng thật tự bỏ qua khi thiếu `features/`; + `all linear probe/split/timing checks passed`) |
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
