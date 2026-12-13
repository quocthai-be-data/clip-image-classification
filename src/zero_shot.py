"""Phân lớp Zero-shot CLIP trên kho đặc trưng đóng băng (P4 - CV-10).

Phụ trách: Trương Minh Quốc Thái (24127537)
Tuân thủ tuyệt đối protocol.yaml, prompts.yaml, encode.py và evaluate.py (Khoa):
  - Sử dụng đặc trưng ảnh X (N, 512) và trọng số văn bản W_text (C, 512) dạng float32,
    khác rỗng (N > 0), hữu hạn, chuẩn hóa L2 (sai số <= 1e-4).
  - Công thức điểm khớp tuyệt đối với nhánh Zero-shot trong src/tip_adapter.py:
        logits = logit_scale * (X @ W_text.T), với logit_scale = 100.0 (float32).
  - Khắc phục F1 (Schema Prediction chuẩn hóa cho toàn bộ dự án & T3):
      * Luôn xuất đầy đủ 10 cột chuẩn:
          image_id, y_true, y_pred, true_class_id, pred_class_id,
          true_class_name, pred_class_name, top1_logit, top1_prob, correct
      * Đối với fgvc_aircraft (T3), bắt buộc giải mã đầy đủ tên lớp chuẩn hóa khớp
        aircraft_hierarchy.json (không bao giờ âm thầm ghi chuỗi rỗng).
      * Cột `y_true`, `y_pred` mặc định ở chế độ `auto`: ghi tên lớp chuẩn hóa cho
        fgvc_aircraft (khớp trực tiếp parent_map_name của evaluate.py / aggregate_results.py)
        và ghi chỉ số số nguyên 0..C-1 cho các tập nền phẳng; đồng thời luôn lưu kèm
        `true_class_id`, `pred_class_id` (số nguyên) và `true_class_name`, `pred_class_name`
        (chuỗi) ở mọi dataset. Có thể ép tường minh qua `--label-format {auto,id,name}`.
  - Đo thời gian suy luận theo chuẩn timing.py (warm-up=1, repeats=3) khi có --log-timing.
  - Mặc định chạy Pilot trên `--split val`, không ghi đè results/results.csv.

Cách chạy từ thư mục gốc dự án:
  python src/zero_shot.py --self-test
  python src/zero_shot.py --dataset cifar10 --split val --log-out logs/pilot_zero_shot.log
  python src/zero_shot.py --dataset fgvc_aircraft --level variant --split val \
      --save-preds results/predictions/pilot__fgvc_aircraft__variant__zero_shot__k0__s0.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DEFAULT_LOGIT_SCALE = 100.0
ALL_DATASETS = ("cifar10", "caltech101", "cifar10_1_v6", "flowers102", "fgvc_aircraft")
PREDICTION_CSV_FIELDS = (
    "image_id",
    "y_true",
    "y_pred",
    "true_class_id",
    "pred_class_id",
    "true_class_name",
    "pred_class_name",
    "top1_logit",
    "top1_prob",
    "correct",
)


def _validate_l2_array(
    arr: np.ndarray, expected_dim: int = 512, l2_tol: float = 1e-4, name: str = "features"
) -> float:
    """Kiểm định mảng đặc trưng float32, khác rỗng, hữu hạn, chuẩn hóa L2 (đồng bộ evaluate.py)."""
    if arr.dtype != np.float32:
        raise ValueError(f"{name} phải là float32, nhận được {arr.dtype}")
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        raise ValueError(f"{name} phải có shape (N, {expected_dim}), nhận được {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} không được rỗng (0 mẫu).")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} chứa giá trị NaN hoặc Inf.")
    norms = np.linalg.norm(arr, axis=1)
    max_err = float(np.max(np.abs(norms - 1.0)))
    if max_err > l2_tol:
        raise ValueError(f"{name} sai số chuẩn hóa L2 vượt ngưỡng: {max_err:.2e} > {l2_tol:.2e}")
    return max_err


def _compute_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    image_ids: Sequence[str],
    classes: Sequence[Any],
) -> dict[str, float]:
    """Ưu tiên gọi src/evaluate.py của Khoa để thống nhất thang [0, 100]% toàn dự án."""
    try:
        from evaluate import compute_classification_metrics

        return compute_classification_metrics(
            y_true=y_true,
            y_pred=y_pred,
            image_ids=image_ids,
            classes=list(classes),
        )
    except ImportError:
        yt = list(y_true)
        yp = list(y_pred)
        if len(yt) == 0:
            raise ValueError("Danh sách nhãn rỗng.")
        top1 = float(sum(a == b for a, b in zip(yt, yp)) / len(yt) * 100.0)
        per_cls = []
        for c in classes:
            idxs = [i for i, v in enumerate(yt) if v == c]
            if idxs:
                per_cls.append(sum(yp[i] == c for i in idxs) / len(idxs) * 100.0)
        return {
            "top1_acc": top1,
            "mean_per_class_acc": float(np.mean(per_cls)) if per_cls else 0.0,
            "num_samples": int(len(yt)),
        }


def _measure_infer(fn, warmup: int = 1, repeats: int = 3) -> dict[str, Any]:
    """Dùng src/timing.py của Hiển nếu đã có trong src/, ngược lại dùng bộ đo tương đương."""
    try:
        from timing import measure

        return measure(fn, warmup=warmup, repeats=repeats, device="cpu")
    except ImportError:
        for _ in range(warmup):
            fn()
        seconds: list[float] = []
        out = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = fn()
            seconds.append(time.perf_counter() - t0)
        return {"seconds": seconds, "peak_mem_mb": None, "device": "cpu", "result": out}


def _append_infer_timing(
    timing_csv: Path, feature_task_id: str, run_id: str, stats: dict[str, Any]
) -> None:
    """Ghi pha 'infer' vào timing.csv đúng schema của timing.py."""
    try:
        from timing import log_timing

        log_timing(timing_csv, feature_task_id, run_id, "infer", stats)
    except ImportError:
        fields = ["feature_task_id", "run_id", "phase", "repeat", "seconds", "peak_mem_mb", "device"]
        timing_csv.parent.mkdir(parents=True, exist_ok=True)
        is_new = not timing_csv.exists()
        with timing_csv.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fields)
            if is_new:
                w.writeheader()
            for i, sec in enumerate(stats["seconds"], 1):
                w.writerow(
                    {
                        "feature_task_id": feature_task_id,
                        "run_id": run_id,
                        "phase": "infer",
                        "repeat": i,
                        "seconds": f"{sec:.6f}",
                        "peak_mem_mb": ""
                        if stats["peak_mem_mb"] is None
                        else f"{stats['peak_mem_mb']:.1f}",
                        "device": stats["device"],
                    }
                )


def softmax_probs(logits: np.ndarray) -> np.ndarray:
    """Tính softmax ổn định số học theo từng hàng (shape N x C)."""
    shifted = logits.astype(np.float64) - np.max(logits, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return (exp_x / np.sum(exp_x, axis=1, keepdims=True)).astype(np.float32)


def zero_shot_logits(
    features: np.ndarray,
    text_weights: np.ndarray,
    logit_scale: float = DEFAULT_LOGIT_SCALE,
) -> np.ndarray:
    """Tính logits Zero-shot CLIP: logit_scale * (X @ W_text.T), trả về float32."""
    X = np.asarray(features, dtype=np.float32)
    W = np.asarray(text_weights, dtype=np.float32)
    if X.ndim != 2 or W.ndim != 2 or X.shape[1] != W.shape[1]:
        raise ValueError(f"Kích thước không tương thích: features={X.shape}, text_weights={W.shape}")
    if X.shape[0] == 0 or W.shape[0] == 0:
        raise ValueError(f"Mảng đầu vào rỗng: features={X.shape}, text_weights={W.shape}")
    return (float(logit_scale) * (X @ W.T)).astype(np.float32)


def predict_zero_shot(
    features: np.ndarray,
    text_weights: np.ndarray,
    logit_scale: float = DEFAULT_LOGIT_SCALE,
    validate: bool = True,
) -> dict[str, np.ndarray]:
    """Suy luận Zero-shot đầy đủ: trả về logits, probs, y_pred, top1_logit, top1_prob."""
    X = np.asarray(features, dtype=np.float32)
    W = np.asarray(text_weights, dtype=np.float32)
    if validate:
        _validate_l2_array(X, expected_dim=W.shape[1], name="image_features")
        _validate_l2_array(W, expected_dim=W.shape[1], name="text_weights")

    logits = zero_shot_logits(X, W, logit_scale=logit_scale)
    probs = softmax_probs(logits)
    y_pred = np.argmax(logits, axis=1).astype(np.int64)
    idx = np.arange(len(y_pred))
    return {
        "logits": logits,
        "probs": probs,
        "y_pred": y_pred,
        "top1_logit": logits[idx, y_pred].astype(np.float32),
        "top1_prob": probs[idx, y_pred].astype(np.float32),
    }


def resolve_prompt_config(
    prompts_path: Path, dataset: str, level: str | None = None, prompt_id: str | None = None
) -> dict[str, Any]:
    """Đọc cấu hình dataset/level/prompt_id từ configs/prompts.yaml."""
    import yaml

    cfg = yaml.safe_load(prompts_path.read_text(encoding="utf-8"))
    if dataset not in cfg.get("datasets", {}):
        raise KeyError(f"Không tìm thấy dataset '{dataset}' trong {prompts_path}")
    ds_cfg = cfg["datasets"][dataset]
    lv = level or ds_cfg["default_level"]
    if lv not in ds_cfg["levels"]:
        raise KeyError(f"Dataset '{dataset}' không có level '{lv}' (có: {list(ds_cfg['levels'].keys())})")
    lv_cfg = ds_cfg["levels"][lv]
    pid = prompt_id or lv_cfg["primary_prompt_id"]
    if pid not in lv_cfg["prompts"]:
        raise KeyError(f"Level '{lv}' không có prompt_id '{pid}' (có: {list(lv_cfg['prompts'].keys())})")
    p_cfg = lv_cfg["prompts"][pid]
    return {
        "dataset": dataset,
        "level": lv,
        "prompt_id": pid,
        "role": p_cfg.get("role", "primary"),
        "template": p_cfg["template"],
        "logit_scale": float(cfg.get("logit_scale", DEFAULT_LOGIT_SCALE)),
        "inherits_from": ds_cfg.get("inherits_classnames_from"),
        "num_classes": int(lv_cfg.get("num_classes", ds_cfg.get("num_classes", 0))),
    }


def load_classnames(root: Path, dataset: str, level: str) -> list[str]:
    """Nạp danh sách tên lớp theo đúng thứ tự chỉ số 0..C-1."""
    if dataset == "fgvc_aircraft":
        hier_path = root / "splits" / "fgvc_aircraft" / "aircraft_hierarchy.json"
        if hier_path.is_file():
            hier = json.loads(hier_path.read_text(encoding="utf-8"))
            return list(hier["levels"][level]["classes"])
        cname_path = root / "splits" / "fgvc_aircraft" / f"classnames_{level}.json"
        if cname_path.is_file():
            return list(json.loads(cname_path.read_text(encoding="utf-8"))["classes"])
        raise FileNotFoundError(
            f"Thiếu bảng tên lớp FGVC-Aircraft cho cấp '{level}' ({hier_path} hoặc {cname_path})."
        )
    if dataset == "flowers102":
        cname_path = root / "splits" / "flowers102" / "classnames.json"
        if cname_path.is_file():
            return list(json.loads(cname_path.read_text(encoding="utf-8"))["classes"])

    from check_splits import load_dataset_splits

    _, _, id_to_name = load_dataset_splits(root / "splits", dataset)
    return [id_to_name[i] for i in sorted(id_to_name)]


def load_feature_split(
    features_dir: Path, dataset: str, split: str, level: str = "default"
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Nạp (X, y, image_ids) từ features/{dataset}/{split}.npz (hỗ trợ 3 cấp Aircraft)."""
    npz_path = features_dir / dataset / f"{split}.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"Chưa có kho đặc trưng {npz_path}. Hãy chạy src/encode.py --dataset {dataset} trước."
        )
    data = np.load(npz_path, allow_pickle=False)
    X = data["X"].astype(np.float32)
    image_ids = [str(x) for x in data["image_id"].tolist()]

    if dataset == "fgvc_aircraft":
        key = f"y_{level}"
        if key in data:
            y = data[key].astype(np.int64)
        elif level == "variant" and "y" in data:
            y = data["y"].astype(np.int64)
        else:
            raise KeyError(f"Thiếu khóa nhãn '{key}' trong {npz_path}")
    else:
        y = data["y"].astype(np.int64)

    if len(X) != len(y) or len(X) != len(image_ids):
        raise ValueError(
            f"Lệch số dòng trong {npz_path}: X={len(X)}, y={len(y)}, image_id={len(image_ids)}"
        )
    return X, y, image_ids


def load_text_weights(
    features_dir: Path,
    dataset: str,
    level: str,
    prompt_id: str,
    inherits_from: str | None = None,
) -> tuple[np.ndarray, Path]:
    """Nạp ma trận đặc trưng văn bản (C, 512) do src/encode.py xuất ra."""
    fname = f"text_{prompt_id}.npy" if level == "default" else f"text_{level}_{prompt_id}.npy"
    candidates = [features_dir / dataset / fname]
    if inherits_from:
        candidates.append(features_dir / inherits_from / fname)
    for path in candidates:
        if path.is_file():
            return np.load(path).astype(np.float32), path
    raise FileNotFoundError(
        f"Không tìm thấy trọng số văn bản {fname} tại {[str(p) for p in candidates]}. "
        f"Hãy chạy src/encode.py --dataset {dataset} trước."
    )


def resolve_effective_label_format(dataset: str, label_format: str = "auto") -> str:
    """Quyết định định dạng giá trị cho cột y_true/y_pred:
    - 'auto': dùng tên lớp chuẩn hóa cho fgvc_aircraft (khớp trực tiếp parent_map_name T3),
              dùng ID số nguyên cho các dataset phẳng còn lại.
    - 'id' / 'name': ép tường minh định dạng tương ứng.
    """
    if label_format not in ("auto", "id", "name"):
        raise ValueError(f"label_format không hợp lệ: '{label_format}' (chỉ nhận auto/id/name)")
    if label_format == "auto":
        return "name" if dataset == "fgvc_aircraft" else "id"
    return label_format


def save_predictions_csv(
    out_path: Path,
    image_ids: Sequence[str],
    y_true: Sequence[int],
    y_pred: Sequence[int],
    top1_logit: Sequence[float],
    top1_prob: Sequence[float],
    classnames: Sequence[str] | None = None,
    label_format: str = "id",
    require_classnames: bool = False,
) -> None:
    """Lưu file dự đoán chi tiết từng ảnh (predictions/{run_id}.csv) theo schema chuẩn hóa F1.

    Luôn ghi đầy đủ cặp cột số nguyên (true_class_id, pred_class_id) và cặp cột tên chuỗi
    (true_class_name, pred_class_name). Cột y_true/y_pred mang giá trị ID hoặc tên tùy
    theo `label_format` ('id' hoặc 'name').
    """
    if label_format not in ("id", "name"):
        raise ValueError(f"save_predictions_csv chỉ nhận label_format='id' hoặc 'name', nhận '{label_format}'")

    must_have_names = require_classnames or (label_format == "name")
    if must_have_names and not classnames:
        raise ValueError("Thiếu danh sách classnames bắt buộc để xuất nhãn chuẩn hóa (T3 / label_format='name').")

    n = len(image_ids)
    if not (len(y_true) == len(y_pred) == len(top1_logit) == len(top1_prob) == n):
        raise ValueError("Độ dài các mảng đầu vào của save_predictions_csv không khớp nhau.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(PREDICTION_CSV_FIELDS))
        w.writeheader()
        for iid, yt, yp, lg, pr in zip(image_ids, y_true, y_pred, top1_logit, top1_prob):
            yt_i, yp_i = int(yt), int(yp)
            if classnames is not None:
                if not (0 <= yt_i < len(classnames)) or not (0 <= yp_i < len(classnames)):
                    raise ValueError(
                        f"Chỉ số lớp ngoài miền [0, {len(classnames) - 1}] tại image_id={iid}: "
                        f"y_true={yt_i}, y_pred={yp_i}"
                    )
                t_name = str(classnames[yt_i]).strip()
                p_name = str(classnames[yp_i]).strip()
                if must_have_names and (not t_name or not p_name):
                    raise ValueError(f"Tên lớp rỗng tại image_id={iid}: y_true={yt_i}, y_pred={yp_i}")
            else:
                t_name = ""
                p_name = ""

            y_true_out: Any = t_name if label_format == "name" else yt_i
            y_pred_out: Any = p_name if label_format == "name" else yp_i
            w.writerow(
                {
                    "image_id": iid,
                    "y_true": y_true_out,
                    "y_pred": y_pred_out,
                    "true_class_id": yt_i,
                    "pred_class_id": yp_i,
                    "true_class_name": t_name,
                    "pred_class_name": p_name,
                    "top1_logit": f"{float(lg):.6f}",
                    "top1_prob": f"{float(pr):.6f}",
                    "correct": int(yt_i == yp_i),
                }
            )


def evaluate_zero_shot_split(
    root: Path,
    dataset: str,
    split: str = "val",
    level: str | None = None,
    prompt_id: str | None = None,
    prompts_path: Path | None = None,
    features_dir: Path | None = None,
    save_preds: Path | None = None,
    log_timing_csv: Path | None = None,
    run_id: str | None = None,
    label_format: str = "auto",
    warmup: int = 1,
    repeats: int = 3,
) -> dict[str, Any]:
    """Chạy chấm điểm Zero-shot trọn gói cho một (dataset, level, split)."""
    prompts_file = prompts_path or (root / "configs" / "prompts.yaml")
    feats_root = features_dir or (root / "features")

    pcfg = resolve_prompt_config(prompts_file, dataset, level=level, prompt_id=prompt_id)
    lv = pcfg["level"]
    pid = pcfg["prompt_id"]
    logit_scale = pcfg["logit_scale"]
    eff_label_format = resolve_effective_label_format(dataset, label_format)

    X, y_true, image_ids = load_feature_split(feats_root, dataset, split=split, level=lv)
    W_text, text_path = load_text_weights(
        feats_root, dataset, level=lv, prompt_id=pid, inherits_from=pcfg["inherits_from"]
    )
    _validate_l2_array(X, expected_dim=W_text.shape[1], name=f"{dataset}/{split}.X")
    _validate_l2_array(W_text, expected_dim=W_text.shape[1], name=text_path.name)

    require_names = (dataset == "fgvc_aircraft") or (eff_label_format == "name")
    try:
        classnames: list[str] | None = load_classnames(root, dataset, lv)
    except Exception:
        if require_names:
            raise
        classnames = None

    if classnames is not None and len(classnames) != int(W_text.shape[0]):
        raise ValueError(
            f"Số tên lớp ({len(classnames)}) không khớp số hàng text_weights ({W_text.shape[0]}) "
            f"cho {dataset}/{lv}."
        )

    stats = _measure_infer(
        lambda: predict_zero_shot(X, W_text, logit_scale=logit_scale, validate=False),
        warmup=warmup,
        repeats=repeats,
    )
    out = stats["result"]
    y_pred = out["y_pred"]

    metrics = _compute_metrics(
        y_true=y_true.tolist(),
        y_pred=y_pred.tolist(),
        image_ids=image_ids,
        classes=list(range(int(W_text.shape[0]))),
    )

    if save_preds is not None:
        save_predictions_csv(
            save_preds,
            image_ids=image_ids,
            y_true=y_true.tolist(),
            y_pred=y_pred.tolist(),
            top1_logit=out["top1_logit"].tolist(),
            top1_prob=out["top1_prob"].tolist(),
            classnames=classnames,
            label_format=eff_label_format,
            require_classnames=require_names,
        )

    eff_run_id = run_id or f"pilot__{dataset}__{lv}__zero_shot__k0__s0"
    feature_task_id = f"{dataset}__{split}"
    if log_timing_csv is not None:
        _append_infer_timing(log_timing_csv, feature_task_id, eff_run_id, stats)

    sample_preview = []
    for i in range(min(5, len(image_ids))):
        yt_i, yp_i = int(y_true[i]), int(y_pred[i])
        sample_preview.append(
            {
                "image_id": image_ids[i],
                "y_true": yt_i,
                "y_pred": yp_i,
                "true_class": classnames[yt_i] if classnames else str(yt_i),
                "pred_class": classnames[yp_i] if classnames else str(yp_i),
                "top1_logit": round(float(out["top1_logit"][i]), 4),
                "top1_prob": round(float(out["top1_prob"][i]), 4),
            }
        )

    return {
        "run_id": eff_run_id,
        "dataset": dataset,
        "label_level": lv,
        "split": split,
        "method": "zero_shot",
        "k_shot": 0,
        "seed": 0,
        "prompt_id": pid,
        "prompt_role": pcfg["role"],
        "template": pcfg["template"],
        "label_format": eff_label_format,
        "logit_scale": logit_scale,
        "num_classes": int(W_text.shape[0]),
        "num_samples": int(metrics["num_samples"]),
        "top1_acc": round(float(metrics["top1_acc"]), 4),
        "mean_per_class_acc": round(float(metrics["mean_per_class_acc"]), 4),
        "infer_seconds_mean": round(float(np.mean(stats["seconds"])), 6),
        "infer_seconds_all": [round(float(s), 6) for s in stats["seconds"]],
        "text_weights_file": str(text_path),
        "predictions_file": str(save_preds) if save_preds is not None else None,
        "sample_preview": sample_preview,
    }


def run_self_test() -> None:
    """Tự kiểm tra logic Zero-shot, chặn mảng rỗng, đối chiếu Tip-Adapter và luồng ghi->đọc T3."""
    import tempfile

    rng = np.random.default_rng(2026)
    num_classes, dim = 4, 512
    W = rng.normal(size=(num_classes, dim)).astype(np.float32)
    W /= np.linalg.norm(W, axis=1, keepdims=True)

    try:
        _validate_l2_array(np.empty((0, dim), dtype=np.float32), expected_dim=dim, name="empty")
        raise AssertionError("Không chặn mảng 0 mẫu!")
    except ValueError:
        pass

    X = np.vstack([W[0], W[0], W[0], W[1], W[1], W[2]]).astype(np.float32)
    y_true = [0, 0, 0, 1, 1, 1]
    image_ids = [f"syn_{i}" for i in range(6)]

    pred_out = predict_zero_shot(X, W, logit_scale=100.0, validate=True)
    y_pred = pred_out["y_pred"].tolist()
    assert y_pred == [0, 0, 0, 1, 1, 2], f"Dự đoán sai: {y_pred}"
    assert np.allclose(pred_out["top1_logit"], 100.0, atol=1e-3), pred_out["top1_logit"]
    assert np.allclose(np.sum(pred_out["probs"], axis=1), 1.0, atol=1e-5)

    try:
        from tip_adapter import zero_shot_logits as tip_zs_logits

        diff = float(np.max(np.abs(pred_out["logits"] - tip_zs_logits(X, W, logit_scale=100.0))))
        assert diff <= 1e-6, f"Lệch logits so với tip_adapter.py: {diff}"
    except ImportError:
        pass

    metrics = _compute_metrics(y_true, y_pred, image_ids, classes=[0, 1])
    assert abs(metrics["top1_acc"] - (5.0 / 6.0 * 100.0)) < 1e-5, metrics
    assert abs(metrics["mean_per_class_acc"] - ((100.0 + 200.0 / 3.0) / 2.0)) < 1e-5, metrics

    v_names = ["737-200", "737-300", "A320"]
    f_names = ["Boeing 737", "A320"]
    m_names = ["Boeing", "Airbus"]
    v2f = {"737-200": "Boeing 737", "737-300": "Boeing 737", "A320": "A320"}
    f2m = {"Boeing 737": "Boeing", "A320": "Airbus"}

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        p_v, p_f, p_m = td_path / "v.csv", td_path / "f.csv", td_path / "m.csv"
        save_predictions_csv(
            p_v, ["img0", "img1", "img2"], [0, 1, 2], [0, 0, 2], [90.0, 80.0, 85.0], [0.9, 0.8, 0.85],
            classnames=v_names, label_format=resolve_effective_label_format("fgvc_aircraft", "auto"),
            require_classnames=True,
        )
        save_predictions_csv(
            p_f, ["img0", "img1", "img2"], [0, 0, 1], [0, 0, 0], [92.0, 88.0, 70.0], [0.92, 0.88, 0.7],
            classnames=f_names, label_format=resolve_effective_label_format("fgvc_aircraft", "auto"),
            require_classnames=True,
        )
        save_predictions_csv(
            p_m, ["img0", "img1", "img2"], [0, 0, 1], [0, 0, 1], [95.0, 91.0, 89.0], [0.95, 0.91, 0.89],
            classnames=m_names, label_format=resolve_effective_label_format("fgvc_aircraft", "auto"),
            require_classnames=True,
        )
        with p_v.open("r", encoding="utf-8") as fv, p_f.open("r", encoding="utf-8") as ff, p_m.open("r", encoding="utf-8") as fm:
            rv, rf, rm = list(csv.DictReader(fv)), list(csv.DictReader(ff)), list(csv.DictReader(fm))
        assert [r["y_pred"] for r in rv] == ["737-200", "737-200", "A320"]
        assert [int(r["pred_class_id"]) for r in rv] == [0, 0, 2]
        consistent = sum(
            v2f[a["y_pred"]] == b["y_pred"] and f2m[b["y_pred"]] == c["y_pred"]
            for a, b, c in zip(rv, rf, rm)
        )
        assert consistent == 2, f"Kỳ vọng 2/3 mẫu nhất quán cây T3, nhận {consistent}"

    print("[SELF-TEST PASS] zero_shot.py hợp lệ: L2/empty check, logit_scale=100.0, metrics và T3 schema F1 OK.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Chạy suy luận Zero-shot CLIP trên kho features/ (P4).")
    parser.add_argument("--root", type=Path, default=ROOT, help="Thư mục gốc dự án")
    parser.add_argument("--dataset", choices=list(ALL_DATASETS), help="Tên tập dữ liệu")
    parser.add_argument("--level", default=None, help="Cấp nhãn (vd: variant, family, manufacturer cho fgvc_aircraft)")
    parser.add_argument("--split", default="val", choices=["val", "test", "train"], help="Split đánh giá (mặc định: val)")
    parser.add_argument("--prompt-id", default=None, help="Mã prompt trong prompts.yaml (mặc định lấy primary)")
    parser.add_argument("--prompts", type=Path, default=None, help="Đường dẫn configs/prompts.yaml")
    parser.add_argument("--features-dir", type=Path, default=None, help="Đường dẫn thư mục features/")
    parser.add_argument("--save-preds", type=Path, default=None, help="Xuất CSV dự đoán từng ảnh")
    parser.add_argument(
        "--label-format",
        default="auto",
        choices=["auto", "id", "name"],
        help="Định dạng cột y_true/y_pred trong CSV (auto: 'name' cho fgvc_aircraft, 'id' cho tập khác)",
    )
    parser.add_argument("--log-out", type=Path, default=None, help="Ghi kết quả JSON ra file log")
    parser.add_argument("--log-timing", type=Path, default=None, help="Ghi thời gian pha infer vào CSV")
    parser.add_argument("--run-id", default=None, help="Mã run_id dùng khi ghi log timing")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--self-test", action="store_true", help="Chạy kiểm thử tự động trên dữ liệu giả lập")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    if not args.dataset:
        parser.error("Cần truyền --dataset <tên_tập> hoặc --self-test.")

    res = evaluate_zero_shot_split(
        root=args.root.resolve(),
        dataset=args.dataset,
        split=args.split,
        level=args.level,
        prompt_id=args.prompt_id,
        prompts_path=args.prompts,
        features_dir=args.features_dir,
        save_preds=args.save_preds,
        log_timing_csv=args.log_timing,
        run_id=args.run_id,
        label_format=args.label_format,
        warmup=args.warmup,
        repeats=args.repeats,
    )

    print(
        f"[ZERO-SHOT] {res['dataset']} ({res['label_level']}) [{res['split']}] "
        f"| prompt={res['prompt_id']} | label_fmt={res['label_format']} | N={res['num_samples']} "
        f"| Top-1={res['top1_acc']:.2f}% | MPCA={res['mean_per_class_acc']:.2f}% "
        f"| infer={res['infer_seconds_mean'] * 1000:.3f} ms"
    )

    if args.log_out is not None:
        args.log_out.parent.mkdir(parents=True, exist_ok=True)
        args.log_out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[LOG] Đã lưu kết quả Zero-shot tại: {args.log_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
