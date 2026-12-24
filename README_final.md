# CLIP Few-Shot Image Classification (`README_final.md`)

Tài liệu hướng dẫn tái lập trọn gói `181/181` lượt thực nghiệm P6 (`ViT-B/32`, `logit_scale=100.0`) và các bước kiểm định P7–P8.

## 1. Cấu trúc 8 thư mục chính của gói nộp

| Thư mục | Vai trò |
|---|---|
| `configs/` | Cấu hình khóa (`protocol.yaml`, `challenges.yaml`, `prompts.yaml`) |
| `src/` | Toàn bộ mã nguồn xử lý dữ liệu, trích xuất đặc trưng, thực nghiệm và kiểm định |
| `tests/` | Bộ kiểm thử tự động (83 ca ở snapshot Test, 108 ca ở bản demo đã vá) |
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

## 4. Bản demo Jupyter đã kiểm thử (hồ sơ v4)

- **Định danh bản demo:** snapshot Test `b3d04bafad47b73403fed762ecfdc60c63165013` + `demo_v3_from_b3d04ba.patch` hoặc `demo_v3_overlay_from_b3d04ba.zip`. Chọn một cách dựng trên checkout riêng của snapshot. SHA-256 của `notebooks/demo.ipynb`: `9cb0473f031bd1140ddaffdcaaca084184e3bf5b3d36255e637dae44a8af9dc4`.
- **Windows, Python 3.13.17:** 54/54 ca chính và 7/7 ca bổ sung qua kernel Jupyter; 6/6 ca dự phòng chạy các ô theo thứ tự với CLIP ViT-B/32 trên ảnh mẫu; 108/108 unit test. Trong ma trận chính, 29/29 ca `official_test` có Top-5 khớp phương pháp và mã lượt chạy trong manifest. SHA-256 trước/sau khớp ở cả 948 tệp Test và đặc trưng được bảo vệ.
- **Bằng chứng:** biên bản `demo_jupyter_handoff_20261224_v4.md` trong gói bàn giao `CLIP_Demo_Handoff_v4`. Đối chiếu ma trận và log chính trong `windows_v4_full_matrix.json`, `jupyter_v4_full.log`; các ca bổ sung trong `ab_supplemental_checks_v4.json`; dự phòng trong `real_fallback_matrix_v4.json`, `real_fallback_v4.log`; unit test trong `unittest_windows_v4.log`. Hash và kernel được ghi trong `demo_v3_file_checksums_v4.json`, `patch_and_kernel_check_v4.json`.

Xem [biên bản P8](docs/package_check.md#6-kiểm-thử-demo-jupyter-trên-windows-hồ-sơ-v4) để biết cách đối chiếu từng nhóm kiểm thử.
