# CLIP Few-Shot Image Classification (`README_final.md`)

Tài liệu hướng dẫn tái lập trọn gói `181/181` lượt thực nghiệm P6 (`ViT-B/32`, `logit_scale=100.0`) và các bước kiểm định P7–P8.

## 1. Cấu trúc 8 thư mục chính của gói nộp

| Thư mục | Vai trò |
|---|---|
| `configs/` | Cấu hình khóa (`protocol.yaml`, `challenges.yaml`, `prompts.yaml`) |
| `src/` | Toàn bộ mã nguồn xử lý dữ liệu, trích xuất đặc trưng, thực nghiệm và kiểm định |
| `tests/` | Bộ kiểm thử tự động (`83` unit/integration tests) |
| `splits/` | Danh sách chia tập chuẩn (`cifar10`, `caltech101`, `cifar10_1_v6`, `flowers102`, `fgvc_aircraft`) |
| `supports/` | Danh sách ảnh hỗ trợ K-shot (`K ∈ {1,2,4,8,16}`, `3` seeds) |
| `results/` | Kết quả `181/181` lượt (`manifest*.csv`, `*results.csv`, `predictions/`, `configs/`, `tuning/`, `timing*.csv`, `summary.csv`, `error_analysis/`, `figures/`) |
| `notebooks/` | Notebook minh họa `demo.ipynb` (`pilot_val` / `official_test`) |
| `docs/` | Tài liệu tổng quan và biên bản kiểm thử `package_check.md` |

> **Lưu ý:** Dữ liệu ảnh gốc (`data/`) và kho đặc trưng nhị phân (`features/`) **không commit lên Git** (xem `.gitignore`). Tải hoặc giải nén 2 gói đặc trưng (`features_coarse_ood_vitb32.zip`, `features_fine_vitb32.zip`) vào `features/` trước khi chạy lại từ đầu.

## 2. Trình tự lệnh tái lập trọn gói

```bash
# 1. Cài môi trường & kiểm tra CLIP ViT-B/32
pip install -r requirements.txt
python src/env_check.py

# 2. Kiểm định chia tập & kho đặc trưng
python src/check_splits.py
python src/encode.py --dataset <cifar10|caltech101|flowers102|fgvc_aircraft|cifar10_1_v6> --device <cuda|cpu>
python src/evaluate.py --check-features features/

# 3. Chạy thực nghiệm (dùng --pilot để chạy thử trên Val không chạm manifest)
python src/run.py --pilot --method zero_shot
python src/run.py --resume

# 4. Kiểm định Gate P6 & tổng hợp P7
python src/check_manifest.py --verify-outputs --require-all-done
python src/aggregate_results.py --strict-existing

# 5. Phân tích lỗi, biểu đồ 300 DPI & kiểm chứng LP/RQ4
python src/error_analysis.py
python src/lp_checks.py all
# src/plot_results.py cung cấp các hàm vẽ biểu đồ dùng chung (300 DPI)

# 6. Chạy toàn bộ bộ kiểm thử (83/83 PASS khi có features/; 82 passed + 1 skipped khi thiếu)
python -m unittest discover -s tests -q
```

## 3. Ghi chú thiết bị (CPU/CUDA) & quy ước RQ4

- **Chọn thiết bị:** Dùng `--device cuda` khi trích đặc trưng (`src/encode.py`) nếu có GPU NVIDIA tương thích (nhanh hơn rõ rệt); nếu không có GPU thì truyền `--device cpu`. Phần chạy mô hình (`src/run.py`) trên đặc trưng đã trích sẵn đều thực thi nhanh trên CPU.
- **Quy ước đo chi phí RQ4:** `results/timing.csv` ghi nhận thời gian từ 3 máy chạy khác nhau của các nhánh P6 (chỉ dùng để tham chiếu lịch sử). Mọi bảng biểu và so sánh chi phí RQ4 chính thức (`results/error_analysis/timing_summary_rq4.csv`, `results/figures/rq4_cost_comparison.png`) đều tổng hợp từ **`results/timing_same_machine.csv`** (đo lại trọn bộ `181/181` lượt trên cùng một máy `i7-14650HX`, Top-1 trùng `181/181`).
