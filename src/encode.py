"""Trích xuất và lưu kho đặc trưng dùng chung bằng OpenAI CLIP ViT-B/32 (P4 - CV-10).

Phụ trách: Trương Minh Quốc Thái (24127537)
Tuân thủ tuyệt đối protocol.yaml, env_check.py (Hiển) và evaluate.py (Khoa):
  - Checkpoint cố định: OpenAI CLIP ViT-B/32, đóng băng 100% (.float().eval(), no_grad).
  - Tắt TF32 và bật chế độ deterministic để tái lập trên cùng phần cứng.
  - Không dùng Data Augmentation; riêng FGVC-Aircraft cắt bỏ dải bản quyền 20px ở cạnh đáy
    trước khi đưa vào bộ tiền xử lý của CLIP (Maji et al., 2013; Báo cáo Mục 4.1).
  - Tương thích cả 2 schema dữ liệu:
      * Coarse (Hiển): splits/{cifar10,caltech101,cifar10_1_v6}.csv (hỗ trợ cả ảnh PNG/JPG,
        CIFAR-10 pickle `test_batch[i]` và CIFAR-10.1 `cifar10.1_v6_data.npy[i]`).
      * Fine (Khoa): splits/{flowers102,fgvc_aircraft}/{train,val,test}.csv.
  - Để tối ưu thời gian trích xuất (đúng lộ trình P4), split `train` mặc định chỉ mã hóa
    hợp (union) của tất cả ảnh trong tập support K=16 qua 3 seed (có thể truyền --full-train
    nếu muốn trích toàn bộ tập train).
  - Xuất kho đặc trưng chuẩn:
      features/{dataset}/
        ├── feature_inputs.json          (danh sách image_id + SHA-256 theo từng split)
        ├── {split}.npz                  (X: float32 (N,512) L2-norm, y: int64, image_id: str;
        │                                 riêng fgvc_aircraft lưu thêm y_variant, y_family, y_manufacturer)
        ├── text_{level}_{prompt_id}.npy (đặc trưng văn bản float32 (C,512) L2-norm)
        └── meta.json                    (checkpoint hash, transform, shape, l2_max_err, versions, ...)

Cách chạy từ thư mục gốc dự án:
  python src/encode.py --dataset flowers102 --device cuda
  python src/encode.py --dataset fgvc_aircraft --device cuda --log-timing results/timing.csv
  python src/encode.py --dataset cifar10 --device cuda --log-timing results/timing.csv
  python src/encode.py --dataset cifar10_1_v6 --splits test --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
import re
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from check_splits import (
    ALL_DATASETS,
    SEEDS,
    find_support_csv,
    load_dataset_splits,
    read_csv,
    sha256_lines,
)

INDEXED_PATH_RE = re.compile(r"^(?P<file>.+)\[(?P<idx>\d+)\]$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class UnifiedImageReader:
    """Bộ đọc ảnh RGB thống nhất cho file ảnh thường, pickle test_batch[i] và npy[i]."""

    def __init__(self, root: Path, data_dir: Path, crop_bottom_px: int = 0) -> None:
        self.root = root
        self.data_dir = data_dir
        self.crop_bottom_px = int(crop_bottom_px)
        self._pickle_cache: dict[Path, np.ndarray] = {}
        self._npy_cache: dict[Path, np.ndarray] = {}

    def _resolve_file(self, rel_str: str) -> Path:
        p = Path(rel_str)
        if p.is_absolute() and p.exists():
            return p
        for base in (self.root, self.data_dir):
            cand = base / p
            if cand.exists():
                return cand
        raise FileNotFoundError(f"Không tìm thấy tệp ảnh '{rel_str}' dưới {self.root} hoặc {self.data_dir}")

    def _load_indexed_array(self, file_path: Path) -> np.ndarray:
        if file_path.suffix == ".npy":
            if file_path not in self._npy_cache:
                self._npy_cache[file_path] = np.load(file_path)
            return self._npy_cache[file_path]
        # CIFAR-10 official pickle test_batch
        if file_path not in self._pickle_cache:
            with file_path.open("rb") as f:
                tb = pickle.load(f, encoding="bytes")
            arr = tb[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            self._pickle_cache[file_path] = arr
        return self._pickle_cache[file_path]

    def read_rgb(self, path_spec: str) -> Image.Image:
        m = INDEXED_PATH_RE.match(path_spec)
        if m:
            fpath = self._resolve_file(m.group("file"))
            idx = int(m.group("idx"))
            arr = self._load_indexed_array(fpath)[idx]
            img = Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), mode="RGB")
        else:
            fpath = self._resolve_file(path_spec)
            img = Image.open(fpath).convert("RGB")

        if self.crop_bottom_px > 0 and img.height > self.crop_bottom_px:
            img = img.crop((0, 0, img.width, img.height - self.crop_bottom_px))
        return img


def load_clip_model(backbone: str, device: str):
    import clip
    import torch

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    model, preprocess = clip.load(backbone, device=device)
    model = model.float().eval()
    for p in model.parameters():
        p.requires_grad_(False)

    ckpt_name = backbone.replace("/", "-") + ".pt"
    ckpt_path = Path.home() / ".cache" / "clip" / ckpt_name
    ckpt_sha256 = sha256_file(ckpt_path) if ckpt_path.is_file() else None
    return model, preprocess, ckpt_sha256


def validate_l2_features(X: np.ndarray, expected_dim: int = 512, l2_tol: float = 1e-4) -> float:
    if X.dtype != np.float32:
        raise AssertionError(f"Feature phải có dtype=float32, nhận được {X.dtype}")
    if X.ndim != 2 or X.shape[1] != expected_dim:
        raise AssertionError(f"Feature phải có shape (N, {expected_dim}), nhận được {X.shape}")
    if not np.all(np.isfinite(X)):
        raise AssertionError("Feature chứa giá trị NaN hoặc Inf!")
    norms = np.linalg.norm(X, axis=1)
    max_err = float(np.max(np.abs(norms - 1.0))) if len(norms) > 0 else 0.0
    if max_err > l2_tol:
        raise AssertionError(f"Sai số chuẩn hóa L2 vượt ngưỡng: {max_err:.2e} > {l2_tol:.2e}")
    return max_err


def encode_images(
    model: Any,
    preprocess: Any,
    records: list[dict[str, Any]],
    reader: UnifiedImageReader,
    device: str,
    batch_size: int = 128,
) -> tuple[np.ndarray, float, float | None]:
    import torch

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    feats_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch_recs = records[start : start + batch_size]
            imgs = [preprocess(reader.read_rgb(r["path"])) for r in batch_recs]
            tensor = torch.stack(imgs, dim=0).to(device=device, dtype=torch.float32)
            out = model.encode_image(tensor).float()
            out = out / out.norm(dim=-1, keepdim=True)
            feats_list.append(out.cpu().numpy().astype(np.float32))

    if device == "cuda":
        torch.cuda.synchronize()
        peak_mem_mb = float(torch.cuda.max_memory_allocated() / (2**20))
    else:
        peak_mem_mb = None
    elapsed = time.perf_counter() - t0

    X = np.vstack(feats_list).astype(np.float32) if feats_list else np.empty((0, 512), dtype=np.float32)
    return X, elapsed, peak_mem_mb


def encode_texts(
    model: Any,
    classnames: list[str],
    template: str,
    device: str,
) -> np.ndarray:
    import clip
    import torch

    prompts = [template.format(**{"class": c}) for c in classnames]
    tokens = clip.tokenize(prompts).to(device)
    with torch.no_grad():
        feats = model.encode_text(tokens).float()
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy().astype(np.float32)


def select_train_support_union(
    root: Path, dataset: str, train_records: list[dict[str, Any]], max_k: int = 16
) -> list[dict[str, Any]]:
    """Chỉ chọn hợp (union) của tất cả image_id xuất hiện trong support K=16 qua 3 seed."""
    needed_ids: set[str] = set()
    for seed in SEEDS:
        sp_path = find_support_csv(root / "supports", dataset, max_k, seed)
        if sp_path is None:
            raise FileNotFoundError(
                f"Không tìm thấy support K={max_k}, seed={seed} cho {dataset} để lọc tập train union."
            )
        for r in read_csv(sp_path):
            needed_ids.add(r["image_id"].strip())
    selected = [r for r in train_records if r["image_id"] in needed_ids]
    selected.sort(key=lambda r: r["image_id"])
    if len(selected) != len(needed_ids):
        raise ValueError(
            f"Lệch số ảnh union support cho {dataset}: khớp {len(selected)}/{len(needed_ids)} image_id trong train."
        )
    return selected


def get_level_classnames(root: Path, dataset: str, level: str, id_to_name: dict[int, str]) -> list[str]:
    if dataset == "fgvc_aircraft":
        hier = json.loads((root / "splits" / "fgvc_aircraft" / "aircraft_hierarchy.json").read_text(encoding="utf-8"))
        return list(hier["levels"][level]["classes"])
    return [id_to_name[i] for i in sorted(id_to_name)]


def append_shared_timing(
    timing_csv: Path, feature_task_id: str, elapsed_sec: float, peak_mem_mb: float | None, device: str
) -> None:
    try:
        from timing import log_timing

        stats = {"seconds": [elapsed_sec], "peak_mem_mb": peak_mem_mb, "device": device}
        log_timing(timing_csv, feature_task_id, "", "encode_shared", stats)
    except ImportError:
        import csv

        timing_csv.parent.mkdir(parents=True, exist_ok=True)
        fields = ["feature_task_id", "run_id", "phase", "repeat", "seconds", "peak_mem_mb", "device"]
        is_new = not timing_csv.exists()
        with timing_csv.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fields)
            if is_new:
                w.writeheader()
            w.writerow(
                {
                    "feature_task_id": feature_task_id,
                    "run_id": "",
                    "phase": "encode_shared",
                    "repeat": 1,
                    "seconds": f"{elapsed_sec:.6f}",
                    "peak_mem_mb": "" if peak_mem_mb is None else f"{peak_mem_mb:.1f}",
                    "device": device,
                }
            )


def get_clip_commit() -> str | None:
    try:
        p = Path(metadata.distribution("clip").locate_file("clip-1.0.dist-info/direct_url.json"))
        return json.loads(p.read_text(encoding="utf-8"))["vcs_info"]["commit_id"]
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Trích xuất kho đặc trưng CLIP ViT-B/32 dùng chung (P4).")
    parser.add_argument("--root", type=Path, default=ROOT, help="Thư mục gốc dự án")
    parser.add_argument("--data-dir", type=Path, default=None, help="Thư mục chứa ảnh thô (mặc định: <root>/data)")
    parser.add_argument("--dataset", required=True, choices=list(ALL_DATASETS))
    parser.add_argument("--splits", nargs="+", default=None, help="Các split cần trích (mặc định: train val test; OOD: test)")
    parser.add_argument("--full-train", action="store_true", help="Trích toàn bộ tập train thay vì chỉ union support K=16")
    parser.add_argument("--prompts", type=Path, default=None, help="Đường dẫn configs/prompts.yaml")
    parser.add_argument("--include-diagnostics", action="store_true", help="Mã hóa thêm các prompt diagnostic (cho P7)")
    parser.add_argument("--backbone", default="ViT-B/32")
    parser.add_argument("--device", default=None, choices=["cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--log-timing", type=Path, default=None, help="Đường dẫn results/timing.csv để ghi encode_shared")
    args = parser.parse_args()

    import torch
    import torchvision

    root = args.root.resolve()
    data_dir = (args.data_dir or (root / "data")).resolve()
    prompts_path = args.prompts or (root / "configs" / "prompts.yaml")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    prompts_cfg = yaml.safe_load(prompts_path.read_text(encoding="utf-8"))
    ds_cfg = prompts_cfg["datasets"][args.dataset]
    crop_bottom = int(ds_cfg.get("crop_bottom_px", 0))

    target_splits = args.splits or (["test"] if args.dataset == "cifar10_1_v6" else ["train", "val", "test"])
    layout, splits_data, id_to_name = load_dataset_splits(root / "splits", args.dataset)

    out_dir = root / "features" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INIT] Loading CLIP {args.backbone} on {device} (fp32, TF32=OFF, crop_bottom={crop_bottom}px)...")
    model, preprocess, ckpt_sha256 = load_clip_model(args.backbone, device)
    reader = UnifiedImageReader(root=root, data_dir=data_dir, crop_bottom_px=crop_bottom)

    feature_inputs: dict[str, Any] = {
        "dataset": args.dataset,
        "layout": layout,
        "train_mode": "full_train" if args.full_train else "support_union_k16",
        "splits": {},
    }
    meta: dict[str, Any] = {
        "dataset": args.dataset,
        "backbone": args.backbone,
        "checkpoint_sha256": ckpt_sha256,
        "clip_commit": get_clip_commit(),
        "dtype": "float32",
        "dim": 512,
        "logit_scale": float(prompts_cfg.get("logit_scale", 100.0)),
        "data_augmentation": False,
        "crop_bottom_px": crop_bottom,
        "device": device,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
        },
        "image_files": {},
        "text_files": {},
    }

    # 1. Trích xuất đặc trưng ảnh cho từng split
    for sp in target_splits:
        if sp not in splits_data:
            raise KeyError(f"Dataset '{args.dataset}' không có split '{sp}'")
        recs = list(splits_data[sp])
        if sp == "train" and not args.full_train:
            recs = select_train_support_union(root, args.dataset, recs, max_k=16)
        else:
            recs.sort(key=lambda r: r["image_id"])

        image_ids = [r["image_id"] for r in recs]
        selection_hash = sha256_lines(image_ids)
        feature_inputs["splits"][sp] = {
            "num_images": len(image_ids),
            "selection_hash": selection_hash,
            "image_ids": image_ids,
        }

        print(f"[ENCODE IMAGE] {args.dataset}/{sp}: N={len(recs)} ảnh ...")
        X, elapsed, peak_mem_mb = encode_images(model, preprocess, recs, reader, device, batch_size=args.batch_size)
        l2_err = validate_l2_features(X, expected_dim=512, l2_tol=1e-4)

        npz_path = out_dir / f"{sp}.npz"
        payload: dict[str, Any] = {
            "X": X,
            "y": np.asarray([r["label"] for r in recs], dtype=np.int64),
            "image_id": np.asarray(image_ids, dtype=str),
        }
        if args.dataset == "fgvc_aircraft":
            payload["y_variant"] = payload["y"]
            payload["y_family"] = np.asarray([r["family_id"] for r in recs], dtype=np.int64)
            payload["y_manufacturer"] = np.asarray([r["manufacturer_id"] for r in recs], dtype=np.int64)
        np.savez(npz_path, **payload)

        task_id = f"{args.dataset}__{sp}"
        if args.log_timing is not None:
            append_shared_timing(args.log_timing, task_id, elapsed, peak_mem_mb, device)

        meta["image_files"][sp] = {
            "file": npz_path.name,
            "file_sha256": sha256_file(npz_path),
            "feature_task_id": task_id,
            "shape": list(X.shape),
            "dtype": str(X.dtype),
            "l2_max_err": l2_err,
            "selection_hash": selection_hash,
            "seconds": round(elapsed, 6),
            "peak_mem_mb": None if peak_mem_mb is None else round(peak_mem_mb, 2),
        }
        print(f"  -> Đã lưu {npz_path} | shape={X.shape} | l2_err={l2_err:.2e} | {elapsed:.2f}s")

    # 2. Trích xuất đặc trưng văn bản theo prompts.yaml
    for level_name, lv_cfg in ds_cfg["levels"].items():
        classnames = get_level_classnames(root, args.dataset, level_name, id_to_name)
        c_hash = sha256_lines(classnames)
        for prompt_id, p_cfg in lv_cfg["prompts"].items():
            if p_cfg.get("role") != "primary" and not args.include_diagnostics:
                continue
            template = p_cfg["template"]
            T = encode_texts(model, classnames, template, device)
            l2_err = validate_l2_features(T, expected_dim=512, l2_tol=1e-4)

            fname = (
                f"text_{prompt_id}.npy"
                if level_name == "default"
                else f"text_{level_name}_{prompt_id}.npy"
            )
            npy_path = out_dir / fname
            np.save(npy_path, T)
            meta["text_files"][f"{level_name}:{prompt_id}"] = {
                "file": fname,
                "level": level_name,
                "prompt_id": prompt_id,
                "role": p_cfg.get("role", "primary"),
                "template": template,
                "num_classes": len(classnames),
                "classnames_hash": c_hash,
                "shape": list(T.shape),
                "dtype": str(T.dtype),
                "l2_max_err": l2_err,
                "file_sha256": sha256_file(npy_path),
            }
            print(f"[ENCODE TEXT ] {args.dataset}/{level_name}/{prompt_id} -> {npy_path} | shape={T.shape}")

    (out_dir / "feature_inputs.json").write_text(
        json.dumps(feature_inputs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[DONE] Hoàn tất kho đặc trưng tại: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
