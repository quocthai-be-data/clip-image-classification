# CLIP Few-shot / OOD Project: môi trường & dữ liệu

## 1. Cài đặt môi trường

Đã kiểm thử: Python 3.13.14, Windows 11, RTX 4060 Laptop (CUDA 12.8). Chi tiết ở `environment.json`, phiên bản chính xác ở `requirements.txt`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

**Máy có GPU NVIDIA (CUDA 12.8):**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

**Máy chỉ có CPU:** trong `requirements.txt` đổi `torch==2.11.0+cu128` → `torch==2.11.0+cpu`, `torchvision==0.26.0+cu128` → `torchvision==0.26.0+cpu`, rồi:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

OpenAI CLIP được ghim tại commit `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`. Checkpoint `ViT-B/32` tự tải về `~/.cache/clip/ViT-B-32.pt`, sha256 phải là `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`.

Kiểm tra môi trường (ghi `environment.json` và `logs/env_check_<device>.log`):

```powershell
.\.venv\Scripts\python.exe src/env_check.py --device cpu
.\.venv\Scripts\python.exe src/env_check.py --device cuda
```

Script ép model về fp32 và tắt TF32 để kết quả tái lập.

### Log nạp ViT-B/32 và dự đoán thử 1 ảnh

```
[OK] loaded ViT-B/32 on cpu | ckpt sha256=40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af
     params=151,277,313 | input_resolution=224

[DEMO] samples/airplanes.jpg  candidates=['airplane', 'motorbike', 'butterfly', 'pizza', 'sunflower', 'dog', 'cat', 'car', 'ship', 'tree']
       airplane   0.7390
       cat        0.0798
       car        0.0580
```

### Log kiểm tra 5 ảnh mẫu (`samples/`)

Người chạy lại phải thấy sha256 ảnh, nhãn top-1 và xác suất (4 chữ số) giống hệt bảng này. Log CPU và CUDA (fp32, TF32 tắt) cho ra bảng giống nhau.

```
  name       | sha256[:12]  | top1       | prob   | feat_l1
  airplanes  | 419fea6bcbd2 | airplane   | 0.7390 | 15.072
  Motorbikes | 0f5658383dbe | motorbike  | 0.9965 | 13.482
  butterfly  | 991dda014e12 | butterfly  | 0.9998 | 12.897
  pizza      | 690aaec2e238 | pizza      | 0.9998 | 12.853
  sunflower  | cf93cee197a0 | sunflower  | 0.9998 | 11.253
```

Log đầy đủ: `logs/env_check_cpu.log`, `logs/env_check_cuda.log`.

## 2. Dữ liệu: `splits/` và `supports/`

Tạo lại toàn bộ bằng `.\.venv\Scripts\python.exe -I src/prepare_data.py` (xác định, không dùng ngẫu nhiên ngoài các seed bên dưới). Kiểm tra bằng `.\.venv\Scripts\python.exe -I tests/test_splits.py`.

Dữ liệu gốc đặt tại `cifar-10/` (Kaggle `train.7z` + `trainLabels.csv`, script tự giải nén vào `cifar-10/train/`), `cifar-10-official/` (`cifar-10-python.tar.gz` từ https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz, md5 `c58f30108f718f92721af3b95e74349a`, giải nén thành `cifar-10-batches-py/`; chỉ dùng `test_batch`), `caltech-101/`, `cifar-10.1/` (`cifar10.1_v6_data.npy`, `cifar10.1_v6_labels.npy`).

| File | Cột `split` | Số ảnh |
|---|---|---|
| `splits/cifar10.csv` | `train` (còn lại, nguồn của support), `val` (selected, 4 ảnh/lớp, seed 2026), `test` (CIFAR-10 chính thức, ID test cho T2) | 49 960 / 40 / 10 000 |
| `splits/caltech101.csv` | `train`, `val` (selected, 4 ảnh/lớp từ val_pool, seed 2026), `val_pool` (phần val còn lại, không dùng), `test` | 4 128 / 400 / 1 249 / 2 465 |
| `splits/cifar10_1_v6.csv` | `test` (chỉ test, OOD cho T2) | 2 000 |

Cột: `image_id, path, label, class_name, split, hash`. `hash` (sha256) là hash byte pixel RGB uint8 đã giải mã với họ CIFAR (so được chéo CIFAR-10 và CIFAR-10.1), và hash byte file với Caltech-101. `image_id` có dạng `cifar10/train/00001`, `caltech101/<lớp>/<file>.jpg`, `cifar10.1_v6/0000`.

`supports/<dataset>_seed<s>_K<k>.csv` (cột `image_id, label, class_name`) với `s ∈ {1,2,3}`, `K ∈ {1,2,4,8,16}` ảnh/lớp, rút từ `split == train`. Mỗi seed hoán vị từng lớp một lần rồi lấy K phần tử đầu, nên tập K nhỏ là tiền tố của tập K lớn hơn (đã kiểm bằng test).

### Quyết định cần biết

- **Caltech-101**: dùng quy ước CoOp/Tip-Adapter: bỏ `BACKGROUND_Google` và `Faces_easy` (còn 100 lớp), đổi tên `airplanes→airplane`, `Faces→face`, `Leopards→leopard`, `Motorbikes→motorbike`, chia 50/20/30 theo từng lớp với `random.Random(1)`. Tổng khớp CoOp (4128 / 1649 / 2465), **nhưng đây là split tái tạo theo quy trình, không phải file `split_zhou_Caltech101.json` gốc**, nên danh sách ảnh cụ thể có thể khác bản của CoOp. Nếu nhóm cần khớp tuyệt đối, đặt file JSON đó vào dự án và sửa `caltech101()` để đọc từ file.
- **CIFAR-10**: train lấy từ Kaggle, test lấy từ bản chính thức. Đã kiểm 50 000/50 000 ảnh: `cifar10/train/N` (id Kaggle) chính là `torchvision.datasets.CIFAR10(train=True)[N-1]` (hash pixel và nhãn khớp). `cifar10/test/N` ↔ chỉ số test `N-1`. Test không trùng hash với train, val và CIFAR-10.1.
- **CIFAR-10.1 v6**: đúng 2 000 ảnh 32×32, 200 ảnh/lớp, không trùng hash với train CIFAR-10. Thứ tự nhãn khớp CIFAR-10: zero-shot CLIP ViT-B/32 với tên lớp CIFAR-10 đạt 83,3% (nếu thứ tự lệch thì sẽ gần mức ngẫu nhiên).

### Phối hợp

Sau khi sinh xong `splits/` và `supports/`, báo Thái chạy `src/check_splits.py` để kiểm tra trùng `image_id` và khóa hash toàn bộ dữ liệu (file này chưa có trong dự án).
