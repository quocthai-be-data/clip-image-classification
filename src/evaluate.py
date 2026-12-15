"""
Mô-đun đánh giá chuẩn hóa cho đồ án CLIP Few-Shot (P4 - CV-12 - Trần Đăng Khoa):
1. Độ đo nền & T1: Top-1 Accuracy, Mean Per-class Accuracy, Gain_pp, tổng hợp Mean +- Sample Std (ddof=1),
   phân tích chuyển trạng thái lỗi giữa K=1 và K=16 và cặp lớp nhầm lẫn nhiều nhất.
2. Độ đo T2 (OOD Shift): Gap_pp = Accuracy_ID - Accuracy_OOD theo từng cặp source_run_id, sụt giảm theo lớp.
3. Độ đo T3 (Phân lớp phân cấp 3 tầng FGVC-Aircraft): Level Accuracy, Exact-path Accuracy,
   Consistency Rate, Ancestor Accuracy (từ Variant suy ngược Family & Manufacturer) và phân loại lỗi 3 nhóm.
4. Kiểm định kho đặc trưng features/: kiểu float32, chiều D=512, hữu hạn, chuẩn hóa L2 (sai số <= 1e-4).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np


REQUIRED_NPZ_KEYS = ("X", "y", "image_id")
AIRCRAFT_LEVEL_NPZ_KEYS = ("y_variant", "y_family", "y_manufacturer")
AIRCRAFT_LEVELS = ("variant", "family", "manufacturer")
_INT_ID_RE = re.compile(r"^-?\d+$")


def _to_1d_array(values: Sequence[Any], name: str) -> np.ndarray:
    arr = np.asarray(list(values))
    if arr.ndim != 1:
        raise ValueError(f"{name} phải là mảng 1 chiều, nhận được shape={arr.shape}")
    return arr


def _check_unique_aligned_ids(ids_list: Sequence[Sequence[str]], names: Sequence[str]) -> list[str]:
    if not ids_list:
        return []
    base = list(ids_list[0])
    if len(set(base)) != len(base):
        dups = [k for k, v in Counter(base).items() if v > 1]
        raise ValueError(f"Phát hiện image_id bị trùng trong {names[0]}: {dups[:5]}")
    base_set = set(base)
    for ids, nm in zip(ids_list[1:], names[1:]):
        cur = list(ids)
        if len(set(cur)) != len(cur):
            dups = [k for k, v in Counter(cur).items() if v > 1]
            raise ValueError(f"Phát hiện image_id bị trùng trong {nm}: {dups[:5]}")
        if set(cur) != base_set or cur != base:
            missing = sorted(base_set - set(cur))
            extra = sorted(set(cur) - base_set)
            raise ValueError(
                f"Lệch danh sách/thứ tự image_id giữa {names[0]} và {nm}: "
                f"thiếu={missing[:3]}, thừa={extra[:3]}"
            )
    return base


def compute_top1_acc(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    yt = _to_1d_array(y_true, "y_true")
    yp = _to_1d_array(y_pred, "y_pred")
    if len(yt) != len(yp) or len(yt) == 0:
        raise ValueError(f"Độ dài y_true ({len(yt)}) và y_pred ({len(yp)}) không hợp lệ.")
    return float(np.mean(yt == yp) * 100.0)


def compute_mean_per_class_acc(
    y_true: Sequence[Any], y_pred: Sequence[Any], classes: Sequence[Any] | None = None
) -> float:
    yt = _to_1d_array(y_true, "y_true")
    yp = _to_1d_array(y_pred, "y_pred")
    if len(yt) != len(yp) or len(yt) == 0:
        raise ValueError("y_true và y_pred phải khác rỗng và cùng độ dài.")
    cls_list = list(classes) if classes is not None else sorted(set(yt.tolist()), key=str)
    per_class = []
    for c in cls_list:
        mask = yt == c
        if np.any(mask):
            per_class.append(float(np.mean(yp[mask] == c) * 100.0))
    if not per_class:
        raise ValueError("Không có lớp hợp lệ nào để tính Mean Per-class Accuracy.")
    return float(np.mean(per_class))


def compute_classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    image_ids: Sequence[str] | None = None,
    classes: Sequence[Any] | None = None,
) -> dict[str, float]:
    if image_ids is not None:
        if len(set(image_ids)) != len(image_ids):
            raise ValueError("Phát hiện image_id bị trùng trong tập đánh giá.")
        if len(image_ids) != len(y_true):
            raise ValueError("Độ dài image_ids không khớp y_true.")
    return {
        "top1_acc": compute_top1_acc(y_true, y_pred),
        "mean_per_class_acc": compute_mean_per_class_acc(y_true, y_pred, classes=classes),
        "num_samples": int(len(y_true)),
    }


def compute_gain_pp(acc_few_shot: float, acc_zero_shot: float) -> float:
    return float(acc_few_shot - acc_zero_shot)


def compute_ood_gap_pp(acc_id: float, acc_ood: float) -> float:
    return float(acc_id - acc_ood)


def summarize_across_seeds(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if len(arr) == 0:
        raise ValueError("Danh sách giá trị qua seed không được rỗng.")
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(np.mean(arr)), "std": std, "n": int(len(arr))}


def analyze_t1_transitions(
    image_ids: Sequence[str],
    y_true: Sequence[Any],
    pred_k1: Sequence[Any],
    pred_k16: Sequence[Any],
    class_names: dict[Any, str] | None = None,
    max_examples: int = 5,
    top_n_pairs: int = 2,
) -> dict[str, Any]:
    ids = _check_unique_aligned_ids([image_ids], ["t1_transitions"])
    if not (len(ids) == len(y_true) == len(pred_k1) == len(pred_k16)):
        raise ValueError("Độ dài các mảng T1 transitions không khớp nhau.")

    w2r, r2w, w2w = [], [], []
    confused_k16: Counter[tuple[str, str]] = Counter()

    for img_id, yt, p1, p16 in zip(ids, y_true, pred_k1, pred_k16):
        ok1 = p1 == yt
        ok16 = p16 == yt
        if (not ok1) and ok16:
            w2r.append(img_id)
        elif ok1 and (not ok16):
            r2w.append(img_id)
        elif (not ok1) and (not ok16):
            w2w.append(img_id)
        if not ok16:
            t_lbl = class_names.get(yt, str(yt)) if class_names else str(yt)
            p_lbl = class_names.get(p16, str(p16)) if class_names else str(p16)
            confused_k16[(t_lbl, p_lbl)] += 1

    return {
        "counts": {
            "wrong_to_right": len(w2r),
            "right_to_wrong": len(r2w),
            "wrong_to_wrong": len(w2w),
        },
        "examples": {
            "wrong_to_right": w2r[:max_examples],
            "right_to_wrong": r2w[:max_examples],
            "wrong_to_wrong": w2w[:max_examples],
        },
        "top_confused_pairs_k16": [
            {"true_label": k[0], "pred_label": k[1], "count": int(v)}
            for k, v in confused_k16.most_common(top_n_pairs)
        ],
    }


def analyze_t2_ood_per_class(
    y_true_id: Sequence[Any],
    y_pred_id: Sequence[Any],
    y_true_ood: Sequence[Any],
    y_pred_ood: Sequence[Any],
    class_names: Sequence[str] | dict[Any, str] | None = None,
    top_n_drops: int = 2,
) -> dict[str, Any]:
    yt_id = _to_1d_array(y_true_id, "y_true_id")
    yp_id = _to_1d_array(y_pred_id, "y_pred_id")
    yt_ood = _to_1d_array(y_true_ood, "y_true_ood")
    yp_ood = _to_1d_array(y_pred_ood, "y_pred_ood")

    classes = sorted(set(yt_id.tolist()) | set(yt_ood.tolist()), key=str)
    per_class = []
    for c in classes:
        m_id = yt_id == c
        m_ood = yt_ood == c
        acc_id = float(np.mean(yp_id[m_id] == c) * 100.0) if np.any(m_id) else 0.0
        acc_ood = float(np.mean(yp_ood[m_ood] == c) * 100.0) if np.any(m_ood) else 0.0
        if isinstance(class_names, dict):
            cname = class_names.get(c, str(c))
        elif isinstance(class_names, (list, tuple)) and isinstance(c, (int, np.integer)):
            cname = class_names[int(c)]
        else:
            cname = str(c)
        per_class.append(
            {
                "class_id": c,
                "class_name": cname,
                "acc_id": acc_id,
                "acc_ood": acc_ood,
                "gap_pp": acc_id - acc_ood,
            }
        )

    worst = sorted(per_class, key=lambda x: (-x["gap_pp"], str(x["class_id"])))[:top_n_drops]
    return {
        "overall_acc_id": compute_top1_acc(yt_id, yp_id),
        "overall_acc_ood": compute_top1_acc(yt_ood, yp_ood),
        "overall_gap_pp": compute_top1_acc(yt_id, yp_id) - compute_top1_acc(yt_ood, yp_ood),
        "per_class": per_class,
        "largest_drop_classes": worst,
    }


def load_aircraft_hierarchy_maps(hierarchy_json: Path) -> tuple[dict[str, str], dict[str, str]]:
    data = json.loads(hierarchy_json.read_text(encoding="utf-8"))
    pm = data["parent_map_name"]
    return dict(pm["variant_to_family"]), dict(pm["family_to_manufacturer"])


def compute_hierarchical_metrics(
    image_ids_variant: Sequence[str],
    y_true_variant: Sequence[str],
    y_pred_variant: Sequence[str],
    image_ids_family: Sequence[str],
    y_true_family: Sequence[str],
    y_pred_family: Sequence[str],
    image_ids_manufacturer: Sequence[str],
    y_true_manufacturer: Sequence[str],
    y_pred_manufacturer: Sequence[str],
    variant_to_family: dict[str, str],
    family_to_manufacturer: dict[str, str],
    max_error_examples: int = 5,
) -> dict[str, Any]:
    """Tính 4 độ đo phân cấp T3 kèm kiểm tra khớp image_id và phân loại lỗi.

    Lưu ý: 3 nhóm lỗi trong error_breakdown (wrong_variant_right_parent,
    wrong_parent, hierarchy_violation) được thống kê theo từng tiêu chí độc lập
    và có thể giao nhau (ví dụ một mẫu vừa sai cấp cha vừa vi phạm cây),
    không cộng trực tiếp 3 số đếm này làm tổng số mẫu lỗi.
    """
    ids = _check_unique_aligned_ids(
        [image_ids_variant, image_ids_family, image_ids_manufacturer],
        ["variant", "family", "manufacturer"],
    )
    n = len(ids)
    if n == 0:
        raise ValueError("Danh sách mẫu kiểm thử T3 không được rỗng.")
    for arr_name, arr in [
        ("y_true_variant", y_true_variant),
        ("y_pred_variant", y_pred_variant),
        ("y_true_family", y_true_family),
        ("y_pred_family", y_pred_family),
        ("y_true_manufacturer", y_true_manufacturer),
        ("y_pred_manufacturer", y_pred_manufacturer),
    ]:
        if len(arr) != n:
            raise ValueError(f"{arr_name} có độ dài {len(arr)} != {n}.")

    # Kiểm chứng ground-truth bản thân nó tuân thủ cây 3 tầng
    for img_id, tv, tf, tm in zip(ids, y_true_variant, y_true_family, y_true_manufacturer):
        if variant_to_family.get(tv) != tf or family_to_manufacturer.get(tf) != tm:
            raise ValueError(f"Nhãn ground-truth mâu thuẫn cây tại image_id={img_id}: ({tm}, {tf}, {tv})")

    level_v = compute_top1_acc(y_true_variant, y_pred_variant)
    level_f = compute_top1_acc(y_true_family, y_pred_family)
    level_m = compute_top1_acc(y_true_manufacturer, y_pred_manufacturer)

    mpc_v = compute_mean_per_class_acc(y_true_variant, y_pred_variant)
    mpc_f = compute_mean_per_class_acc(y_true_family, y_pred_family)
    mpc_m = compute_mean_per_class_acc(y_true_manufacturer, y_pred_manufacturer)

    exact_cnt = 0
    consistent_cnt = 0
    anc_f_cnt = 0
    anc_m_cnt = 0

    err_wrong_v_right_parent: list[str] = []
    err_wrong_parent: list[str] = []
    err_tree_violation: list[str] = []

    for img_id, tv, pv, tf, pf, tm, pm in zip(
        ids,
        y_true_variant,
        y_pred_variant,
        y_true_family,
        y_pred_family,
        y_true_manufacturer,
        y_pred_manufacturer,
    ):
        is_exact = (pv == tv) and (pf == tf) and (pm == tm)
        if is_exact:
            exact_cnt += 1

        inferred_f = variant_to_family.get(pv)
        inferred_m = family_to_manufacturer.get(inferred_f) if inferred_f is not None else None
        is_consistent = (inferred_f == pf) and (family_to_manufacturer.get(pf) == pm)
        if is_consistent:
            consistent_cnt += 1

        if inferred_f == tf:
            anc_f_cnt += 1
        if inferred_m == tm:
            anc_m_cnt += 1

        if not is_consistent:
            err_tree_violation.append(img_id)
        if pv != tv and (pf == tf and pm == tm):
            err_wrong_v_right_parent.append(img_id)
        if pf != tf or pm != tm:
            err_wrong_parent.append(img_id)

    return {
        "num_samples": n,
        "level_acc_manufacturer": level_m,
        "level_acc_family": level_f,
        "level_acc_variant": level_v,
        "mean_per_class_manufacturer": mpc_m,
        "mean_per_class_family": mpc_f,
        "mean_per_class_variant": mpc_v,
        "exact_path_acc": (exact_cnt / n) * 100.0,
        "consistency_rate": (consistent_cnt / n) * 100.0,
        "ancestor_acc_family": (anc_f_cnt / n) * 100.0,
        "ancestor_acc_manufacturer": (anc_m_cnt / n) * 100.0,
        "error_breakdown": {
            "wrong_variant_right_parent_count": len(err_wrong_v_right_parent),
            "wrong_parent_count": len(err_wrong_parent),
            "hierarchy_violation_count": len(err_tree_violation),
            "examples": {
                "wrong_variant_right_parent": err_wrong_v_right_parent[:max_error_examples],
                "wrong_parent": err_wrong_parent[:max_error_examples],
                "hierarchy_violation": err_tree_violation[:max_error_examples],
            },
        },
    }


def validate_feature_array(
    features: np.ndarray,
    expected_dim: int = 512,
    l2_tolerance: float = 1e-4,
    name: str = "features",
) -> dict[str, Any]:
    """Kiểm định tensor đặc trưng CLIP: float32, D=512, hữu hạn, chuẩn hóa L2."""
    if not isinstance(features, np.ndarray):
        raise ValueError(f"{name}: phải là numpy.ndarray, nhận được {type(features).__name__}")
    if features.dtype != np.float32:
        raise ValueError(f"{name}: dtype phải là float32, nhận được {features.dtype}")
    if features.ndim != 2 or features.shape[1] != expected_dim:
        raise ValueError(f"{name}: shape phải là (N, {expected_dim}), nhận được {features.shape}")
    if features.shape[0] == 0:
        raise ValueError(f"{name}: không được chứa 0 mẫu.")
    if not np.all(np.isfinite(features)):
        raise ValueError(f"{name}: chứa NaN hoặc Inf.")

    norms = np.linalg.norm(features, axis=1)
    max_err = float(np.max(np.abs(norms - 1.0)))
    if max_err > l2_tolerance:
        raise ValueError(
            f"{name}: sai số chuẩn hóa L2 tối đa {max_err:.2e} vượt ngưỡng {l2_tolerance:.2e}"
        )
    return {
        "name": name,
        "num_samples": int(features.shape[0]),
        "dim": int(features.shape[1]),
        "dtype": str(features.dtype),
        "max_l2_error": max_err,
    }


def validate_feature_npz(
    npz_path: Path,
    expected_dim: int = 512,
    l2_tolerance: float = 1e-4,
) -> dict[str, Any]:
    """Kiểm định tệp đặc trưng ảnh/nhãn đóng gói .npz do encode.py xuất."""
    with np.load(npz_path, allow_pickle=False) as data:
        keys = set(data.files)
        missing = [k for k in REQUIRED_NPZ_KEYS if k not in keys]
        if missing:
            raise ValueError(f"{npz_path}: thiếu khóa bắt buộc trong .npz: {missing}")

        report = validate_feature_array(
            data["X"],
            expected_dim=expected_dim,
            l2_tolerance=l2_tolerance,
            name=str(npz_path),
        )
        n_rows = report["num_samples"]

        y_arr = data["y"]
        if y_arr.ndim != 1 or len(y_arr) != n_rows:
            raise ValueError(f"{npz_path}: mảng 'y' phải có shape ({n_rows},), nhận được {y_arr.shape}")
        if not np.issubdtype(y_arr.dtype, np.integer):
            raise ValueError(f"{npz_path}: 'y' phải có dtype số nguyên, nhận được {y_arr.dtype}")

        id_arr = data["image_id"]
        if id_arr.ndim != 1 or len(id_arr) != n_rows:
            raise ValueError(
                f"{npz_path}: mảng 'image_id' phải có shape ({n_rows},), nhận được {id_arr.shape}"
            )
        id_strs = [str(v).strip() for v in id_arr.tolist()]
        if any(not s for s in id_strs):
            raise ValueError(f"{npz_path}: 'image_id' chứa giá trị rỗng.")
        if len(set(id_strs)) != n_rows:
            raise ValueError(f"{npz_path}: 'image_id' bị trùng lặp.")

        for level_key in AIRCRAFT_LEVEL_NPZ_KEYS:
            if level_key in keys:
                lvl_arr = data[level_key]
                if lvl_arr.ndim != 1 or len(lvl_arr) != n_rows:
                    raise ValueError(
                        f"{npz_path}: mảng '{level_key}' phải có shape ({n_rows},), nhận được {lvl_arr.shape}"
                    )
                if not np.issubdtype(lvl_arr.dtype, np.integer):
                    raise ValueError(
                        f"{npz_path}: '{level_key}' phải có dtype số nguyên, nhận được {lvl_arr.dtype}"
                    )

        report["format"] = "npz"
        report["keys"] = sorted(keys)
        return report


def validate_features_dir(features_dir: Path, expected_dim: int = 512, l2_tolerance: float = 1e-4) -> list[dict[str, Any]]:
    if not features_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục đặc trưng: {features_dir}")
    reports: list[dict[str, Any]] = []
    feature_files = sorted(
        p for p in features_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".npy", ".npz"}
    )
    for feat_path in feature_files:
        if feat_path.suffix.lower() == ".npy":
            arr = np.load(feat_path, allow_pickle=False)
            report = validate_feature_array(
                arr, expected_dim=expected_dim, l2_tolerance=l2_tolerance, name=str(feat_path)
            )
            report["format"] = "npy"
            reports.append(report)
        else:
            reports.append(
                validate_feature_npz(
                    feat_path, expected_dim=expected_dim, l2_tolerance=l2_tolerance
                )
            )
    if not reports:
        raise FileNotFoundError(f"Không có tệp .npy hoặc .npz nào trong {features_dir}")
    return reports


def resolve_hierarchy_labels(
    labels: Sequence[str],
    level: str,
    hierarchy_json: Path,
) -> list[str]:
    """Ánh xạ danh sách nhãn ID số sang tên lớp chuẩn hóa cho cấp FGVC-Aircraft."""
    if level not in AIRCRAFT_LEVELS:
        raise ValueError(f"level không hợp lệ cho Aircraft: {level!r} (chỉ chấp nhận {AIRCRAFT_LEVELS}).")
    data = json.loads(hierarchy_json.read_text(encoding="utf-8"))
    classes = data["levels"][level]["classes"]
    resolved: list[str] = []
    for raw in labels:
        text = str(raw).strip()
        if not text:
            raise ValueError(f"Nhãn rỗng khi ánh xạ cấp {level} từ {hierarchy_json}.")
        if _INT_ID_RE.match(text):
            idx = int(text)
            if idx < 0 or idx >= len(classes):
                raise ValueError(
                    f"class_id={idx} vượt ngoài miền [0, {len(classes) - 1}] của cấp {level}."
                )
            resolved.append(str(classes[idx]))
        else:
            resolved.append(text)
    return resolved


def load_prediction_csv(
    path: Path,
    prefer_class_names: bool = False,
    *,
    level: str | None = None,
    hierarchy_json: Path | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Đọc CSV dự đoán 3 cột hoặc schema 10 cột chuẩn hóa, giữ nguyên ngữ cảnh nhãn."""
    if (level is None) != (hierarchy_json is None):
        raise ValueError("Cần truyền đồng thời cả `level` và `hierarchy_json` để ánh xạ class_id sang tên lớp.")

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        rows = list(reader)

    if not rows:
        raise ValueError(f"Tệp dự đoán rỗng: {path}")
    for req_col in ("image_id", "y_true", "y_pred"):
        if req_col not in fieldnames:
            raise ValueError(f"{path}: thiếu cột bắt buộc '{req_col}'.")

    ids = [str(r["image_id"]) for r in rows]
    raw_true = [str(r["y_true"]) for r in rows]
    raw_pred = [str(r["y_pred"]) for r in rows]

    has_name_pair = {"true_class_name", "pred_class_name"}.issubset(fieldnames)
    if prefer_class_names and has_name_pair:
        true_names = [str(r.get("true_class_name") or "").strip() for r in rows]
        pred_names = [str(r.get("pred_class_name") or "").strip() for r in rows]
        if all(true_names) and all(pred_names):
            return ids, true_names, pred_names

    if level is not None and hierarchy_json is not None:
        has_id_pair = {"true_class_id", "pred_class_id"}.issubset(fieldnames)
        if has_id_pair:
            true_ids = [str(r.get("true_class_id") or "").strip() for r in rows]
            pred_ids = [str(r.get("pred_class_id") or "").strip() for r in rows]
            if all(true_ids) and all(pred_ids):
                return (
                    ids,
                    resolve_hierarchy_labels(true_ids, level=level, hierarchy_json=hierarchy_json),
                    resolve_hierarchy_labels(pred_ids, level=level, hierarchy_json=hierarchy_json),
                )
        return (
            ids,
            resolve_hierarchy_labels(raw_true, level=level, hierarchy_json=hierarchy_json),
            resolve_hierarchy_labels(raw_pred, level=level, hierarchy_json=hierarchy_json),
        )

    return ids, raw_true, raw_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm định kho features/ và chấm điểm T3.")
    parser.add_argument("--check-features", type=Path, default=None, help="Đường dẫn thư mục features/")
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--tol", type=float, default=1e-4)
    args = parser.parse_args()

    if args.check_features is not None:
        try:
            reports = validate_features_dir(args.check_features, expected_dim=args.dim, l2_tolerance=args.tol)
        except (FileNotFoundError, ValueError) as exc:
            sys.exit(f"[LỖI] {exc}")
        print(f"[OK] Đã kiểm tra {len(reports)} tệp đặc trưng hợp lệ.")
        for r in reports:
            print(f"  - {r['name']}: shape=({r['num_samples']}, {r['dim']}), max_l2_err={r['max_l2_error']:.2e}")


if __name__ == "__main__":
    main()
