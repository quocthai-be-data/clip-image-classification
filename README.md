# clip-image-classification

**A Survey on Image Classification Based on Vision-Language Models (CLIP)** — Đồ án môn học *Xử lý ảnh và video số* (Lớp 24TGMT, Trường ĐH Khoa học Tự nhiên — ĐHQG-HCM, Nhóm **CODEX**).

## Thành viên nhóm CODEX
| Thành viên | MSSV | Vai trò chính |
| :--- | :---: | :--- |
| Trương Minh Quốc Thái | 24127537 | Điều phối LaTeX, Thiết kế T1, Prompt/Check Splits, Zero-shot, Kết luận |
| Trần Phan Gia Hiển | 24127161 | Dữ liệu Coarse & T2 (OOD), Linear Probe, Timing & Kiểm chứng độc lập |
| **Trần Đăng Khoa** | **24127425** | **Giao thức YAML & Manifest, T3 Phân cấp, Dữ liệu Fine, Tip-Adapter, Plot & Slide** |

---

## Cấu trúc mã nguồn & dữ liệu chuẩn hóa (P1 – P3)

```text
├── configs/
│   ├── protocol.yaml              # Khóa thông số mô hình ViT-B/32, splits, LP & Tip-Adapter
│   └── challenges.yaml            # Đặc tả 3 thách thức T1, T2 (OOD) và T3 (Phân cấp 3 tầng)
├── src/
│   ├── make_manifest.py           # Sinh 124 lượt nền + 57 lượt thách thức = 181 run_id
│   ├── download_fine_data.py      # Tải nhãn/ảnh Oxford Flowers 102 & FGVC-Aircraft 2013b
│   └── prepare_fine_data.py       # Chuẩn hóa splits/, supports/, cây 3 tầng Aircraft & SHA-256
├── splits/
│   ├── flowers102/                # Bản chia CoOp (102 lớp, 8.189 ảnh; Val cố định 408 ảnh)
│   └── fgvc_aircraft/             # FGVC-Aircraft 2013b (30-70-100, labels_all.csv, aircraft_hierarchy.json)
├── supports/
│   ├── flowers102/                # 15 tệp support prefix-nested (K in {1,2,4,8,16}, s in {1,2,3})
│   └── fgvc_aircraft/             # 15 tệp support dùng chung image_id qua cả 3 tầng nhãn
├── results/
│   ├── manifest.csv               # 124 lượt nền (62 Coarse + 62 Fine) ở trạng thái todo
│   └── challenge_manifest.csv     # 57 lượt bổ sung (19 T2 OOD + 38 T3 cấp cha)
├── tests/
│   └── test_p3_fine.py            # Bộ unit tests kiểm định toàn vẹn P3 (4/4 pass)
└── docs/                          # Phiếu đọc tài liệu P2 & bảng tổng hợp literature.csv
```

---

## Hướng dẫn tái lập nhanh (P1 & P3)

### 1. Sinh lại bộ Manifest 181 kịch bản (P1)
```bash
python src/make_manifest.py
```

### 2. Tải dữ liệu Fine-grained & kiểm chứng P3
```bash
# Tải bộ tệp nhãn gốc VGG Oxford & split CoOp (chỉ ~1.2 MB)
python src/download_fine_data.py --mode meta

# (Khi chạy trích xuất đặc trưng ảnh ở P4) Tải toàn bộ ảnh gốc JPEG
python src/download_fine_data.py --mode images

# Sinh toàn bộ splits/, supports/, aircraft_hierarchy.json và labels_all.csv
python src/prepare_fine_data.py

# Chạy kiểm định tự động (không phụ thuộc PyTorch, kiểm tra SHA-256 & cây 3 tầng)
python -m unittest discover -s tests -p "test_p3_fine.py" -v
```
