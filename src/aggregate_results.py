"""
Kiểm chứng độc lập 181 lượt chạy và tổng hợp bảng kết quả P7 (CV-20 - Trần Phan Gia Hiển):
1. Tính lại độc lập Top-1 Accuracy & Mean Per-class Accuracy từ predictions/<run_id>.csv
   cho đủ 124 lượt nền (manifest.csv) + 57 lượt thách thức (challenge_manifest.csv).
2. Đối soát chéo với results/results.csv và results/challenge_results.csv (nếu đã có).
3. Xuất:
   - results/summary.csv (44 dòng: 4 tập × [1 ZS + 5 LP + 5 Tip])
   - results/challenge_summary.csv (21 dòng: 7 T2 + 14 T3)
   - results/ood_gap.csv (19 cặp ID/OOD theo source_run_id)
   - results/t1_errors.csv & results/t2_errors.csv (mẫu lỗi đại diện K=1 vs K=16, T2 K=16 s=1)
   - results/hierarchy_metrics.csv (19 dòng phân tích cây T3 nếu truyền aircraft_hierarchy.json)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from evaluate import (
    analyze_t1_transitions,
    analyze_t2_ood_per_class,
    compute_classification_metrics,
    compute_gain_pp,
    compute_hierarchical_metrics,
    compute_ood_gap_pp,
    load_aircraft_hierarchy_maps,
    load_prediction_csv,
    summarize_across_seeds,
)

SUMMARY_FIELDS = [
    "dataset", "group", "label_level", "method", "k_shot", "n_seeds",
    "top1_mean", "top1_std", "mpca_mean", "mpca_std",
    "gain_top1_pp", "gain_mpca_pp", "min_k_positive_gain",
]

OOD_GAP_FIELDS = [
    "run_id", "source_run_id", "method", "k_shot", "seed",
    "acc_id_top1", "acc_ood_top1", "gap_top1_pp",
    "acc_id_mpca", "acc_ood_mpca", "gap_mpca_pp",
]

CHALLENGE_SUMMARY_FIELDS = [
    "challenge_id", "dataset", "label_level", "method", "k_shot", "n_seeds",
    "top1_mean", "top1_std", "mpca_mean", "mpca_std",
    "gap_top1_mean", "gap_top1_std", "gap_mpca_mean", "gap_mpca_std",
]

T1_ERROR_FIELDS = [
    "dataset", "method", "seed",
    "wrong_to_right_count", "right_to_wrong_count", "wrong_to_wrong_count",
    "wrong_to_right_examples", "right_to_wrong_examples", "wrong_to_wrong_examples",
    "top_confused_pairs_k16",
]

T2_ERROR_FIELDS = [
    "run_id", "source_run_id", "method", "k_shot", "seed",
    "overall_acc_id", "overall_acc_ood", "overall_gap_pp",
    "error_image_ids", "largest_drop_classes",
]

HIERARCHY_FIELDS = [
    "method", "k_shot", "seed",
    "variant_run_id", "family_run_id", "manufacturer_run_id", "num_samples",
    "level_acc_manufacturer", "level_acc_family", "level_acc_variant",
    "mean_per_class_manufacturer", "mean_per_class_family", "mean_per_class_variant",
    "exact_path_acc", "consistency_rate",
    "ancestor_acc_family", "ancestor_acc_manufacturer",
    "wrong_variant_right_parent_count", "wrong_parent_count", "hierarchy_violation_count",
]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _read_existing_results(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None or not path.exists():
        return {}
    by_id: dict[str, dict[str, str]] = {}
    for r in read_csv_rows(path):
        rid = r["run_id"]
        if rid in by_id:
            raise ValueError(f"Trùng run_id={rid} trong {path}")
        by_id[rid] = r
    return by_id


_ID_RE = re.compile(r"\d+")
SAMPLE_COUNT_FIELDS = ("n_test", "num_samples")  # strict: bảng phải có một trong hai cột số mẫu


def _finite_number(raw: Any, field: str, rid: str) -> float:
    """float(raw) nếu hữu hạn; rỗng, thiếu, không phải số, NaN hay Inf đều là ValueError."""
    text = "" if raw is None else str(raw).strip()
    if text == "":
        raise ValueError(f"Trường {field} rỗng hoặc thiếu tại {rid}")
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"Trường {field} không phải số tại {rid}: {text!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"Trường {field} không hữu hạn tại {rid}: {text}")
    return value


AIRCRAFT_LEVELS = ("variant", "family", "manufacturer")


class GroundTruth:
    """Nhãn chuẩn của tập test một (dataset, label_level) đọc từ splits/, kèm miền nhãn hợp lệ."""

    def __init__(self, test_labels: dict[str, int], name_to_id: dict[str, int]) -> None:
        self.test_labels = test_labels  # image_id -> class id
        self.name_to_id = name_to_id
        self.valid_ids = set(name_to_id.values())

    def normalize(self, raw: Any, where: str) -> int:
        """Tên lớp hoặc ID số -> ID chuẩn; ngoài miền thì ValueError."""
        text = str(raw).strip()
        if text in self.name_to_id:
            return self.name_to_id[text]
        if _ID_RE.fullmatch(text) and int(text) in self.valid_ids:
            return int(text)
        raise ValueError(f"{where}: nhãn {text!r} nằm ngoài miền lớp hợp lệ")


def load_ground_truth(splits_dir: Path, dataset: str, label_level: str) -> GroundTruth:
    """Nạp (image_id, nhãn) của split test chuẩn cho hai layout: CSV phẳng (Coarse/OOD) và thư mục Fine/Aircraft.

    Layout phẳng: splits/<dataset>.csv có cột image_id, label, class_name, split. Layout thư mục:
    splits/<dataset>/*.csv với (class_id, class_name) cho Flowers hoặc (<level>_id, <level>_name) cho Aircraft.
    Miền nhãn lấy từ mọi dòng của dataset (không chỉ test) để một lớp vắng mặt ở test vẫn là nhãn hợp lệ.
    """
    flat = splits_dir / f"{dataset}.csv"
    if flat.exists():
        files, id_col, name_col = [flat], "label", "class_name"
    elif (splits_dir / dataset).is_dir():
        if dataset == "fgvc_aircraft":
            if label_level not in AIRCRAFT_LEVELS:
                raise ValueError(f"label_level của fgvc_aircraft phải thuộc {AIRCRAFT_LEVELS}, nhận {label_level!r}")
            id_col, name_col = f"{label_level}_id", f"{label_level}_name"
        else:
            id_col, name_col = "class_id", "class_name"
        files = sorted((splits_dir / dataset).glob("*.csv"))
    else:
        raise FileNotFoundError(f"Không tìm thấy split của {dataset} trong {splits_dir}")

    test_labels: dict[str, int] = {}
    name_to_id: dict[str, int] = {}
    for path in files:
        for r in read_csv_rows(path):
            if id_col not in r or name_col not in r:
                break  # tệp phụ không có cột nhãn (ví dụ val_pool của vài tập)
            cid = int(r[id_col])
            if name_to_id.setdefault(r[name_col], cid) != cid:
                raise ValueError(f"{path.name}: tên lớp {r[name_col]!r} ứng với hai ID khác nhau")
            if r.get("split") == "test" or path.name == "test.csv":
                test_labels[r["image_id"]] = cid
    if not test_labels:
        raise ValueError(f"Không có dòng test nào cho {dataset}/{label_level} trong {splits_dir}")
    return GroundTruth(test_labels, name_to_id)


def check_against_ground_truth(
    rid: str, ids: list[str], y_true: list[str], y_pred: list[str], gt: GroundTruth
) -> tuple[list[int], list[int]]:
    """Từ chối nếu tập image_id khác test chuẩn, y_true sai nhãn chuẩn hoặc nhãn nằm ngoài miền.

    Trả (y_true, y_pred) đã chuẩn hóa về ID nguyên để tính metric không phụ thuộc cách ghi tên/ID.
    """
    if len(set(ids)) != len(ids):
        raise ValueError(f"{rid}: image_id bị trùng trong tệp dự đoán")
    missing, extra = set(gt.test_labels) - set(ids), set(ids) - set(gt.test_labels)
    if missing or extra:
        raise ValueError(
            f"{rid}: tập image_id khác test chuẩn (thiếu {len(missing)}, thừa {len(extra)}; "
            f"ví dụ thiếu {sorted(missing)[:2]}, thừa {sorted(extra)[:2]})"
        )
    true_ids = [gt.normalize(v, f"{rid} y_true") for v in y_true]
    pred_ids = [gt.normalize(v, f"{rid} y_pred") for v in y_pred]
    wrong = [i for i, t in zip(ids, true_ids) if gt.test_labels[i] != t]
    if wrong:
        raise ValueError(f"{rid}: y_true sai nhãn chuẩn ở {len(wrong)}/{len(ids)} ảnh, ví dụ {wrong[:3]}")
    return true_ids, pred_ids


def verify_runs(
    manifest_rows: list[dict[str, str]],
    predictions_dir: Path,
    existing_results_path: Path | None = None,
    require_existing: bool = False,
    tol: float = 1e-4,
    *,
    splits_dir: Path | None,
) -> dict[str, dict[str, Any]]:
    """Tính lại độc lập Top-1 và MPCA từ predictions/<run_id>.csv; đối soát nếu có file results.

    splits_dir (bắt buộc, không có mặc định): chế độ kiểm chứng thực nghiệm chuẩn. Mỗi tệp dự đoán phải có tập image_id đúng bằng split test
    trong splits/, y_true khớp nhãn chuẩn 100% và nhãn dự đoán thuộc miền lớp (xem check_against_ground_truth).
    None là chế độ fixture tổng hợp: chỉ tính lại số học, KHÔNG xác nhận dữ liệu là test thật.

    require_existing (strict): tập run_id của bảng kết quả phải bằng đúng tập run_id của manifest (không thiếu,
    không thừa; trùng bị _read_existing_results chặn), và mỗi run phải có top1_acc, mean_per_class_acc, số mẫu (n_test hoặc
    num_samples, phải bằng số dòng predictions), cùng gap_pp với run T2; tất cả khác rỗng và hữu hạn
    trước khi so sai số. Không strict: trường có mặt mà không hữu hạn vẫn bị từ chối.
    """
    existing = _read_existing_results(existing_results_path)
    if require_existing and not existing:
        raise FileNotFoundError(f"Không tìm thấy tệp kết quả để đối soát: {existing_results_path}")
    if require_existing:
        expected = {r["run_id"] for r in manifest_rows}
        missing = [r["run_id"] for r in manifest_rows if r["run_id"] not in existing]
        extra = sorted(set(existing) - expected)
        if missing:
            raise ValueError(
                f"Thiếu {len(missing)}/{len(manifest_rows)} run_id của manifest trong {existing_results_path}: "
                f"{missing[:5]}"
            )
        if extra:
            raise ValueError(f"Thừa {len(extra)} run_id ngoài manifest trong {existing_results_path}: {extra[:5]}")

    verified: dict[str, dict[str, Any]] = {}
    gt_cache: dict[tuple[str, str], GroundTruth] = {}
    for row in manifest_rows:
        rid = row["run_id"]
        if rid in verified:
            raise ValueError(f"Manifest chứa run_id trùng lặp: {rid}")
        pred_path = predictions_dir / f"{rid}.csv"
        if not pred_path.exists():
            raise FileNotFoundError(f"Thiếu tệp dự đoán cho {rid}: {pred_path}")

        ids, y_true, y_pred = load_prediction_csv(pred_path)
        if splits_dir is not None:
            key = (row["dataset"], row["label_level"])
            if key not in gt_cache:
                gt_cache[key] = load_ground_truth(splits_dir, *key)
            y_true, y_pred = check_against_ground_truth(rid, ids, y_true, y_pred, gt_cache[key])
        metrics = compute_classification_metrics(y_true, y_pred, image_ids=ids)

        if rid in existing:
            ex = existing[rid]
            for key in ("top1_acc", "mean_per_class_acc"):
                if require_existing or ex.get(key, "") != "":
                    table_value = _finite_number(ex.get(key), key, rid)
                    if abs(table_value - metrics[key]) > tol:
                        raise ValueError(
                            f"Sai lệch đối soát độc lập tại {rid} ({key}): "
                            f"bảng={table_value:.6f} vs tính lại={metrics[key]:.6f}"
                        )
            if require_existing:
                count_field = next((f for f in SAMPLE_COUNT_FIELDS if f in ex), None)
                if count_field is None:
                    raise ValueError(f"Bảng kết quả thiếu cột số mẫu {SAMPLE_COUNT_FIELDS} tại {rid}")
                n_table = _finite_number(ex[count_field], count_field, rid)
                if n_table != metrics["num_samples"]:
                    raise ValueError(
                        f"Số mẫu không khớp tại {rid}: bảng {count_field}={n_table:g} "
                        f"vs predictions={metrics['num_samples']}"
                    )
                if row.get("challenge_id") == "T2":
                    _finite_number(ex.get("gap_pp"), "gap_pp", rid)

        verified[rid] = {
            **row,
            "k_shot": int(row["k_shot"]),
            "seed": int(row["seed"]),
            "top1_acc": metrics["top1_acc"],
            "mean_per_class_acc": metrics["mean_per_class_acc"],
            "num_samples": metrics["num_samples"],
        }
    return verified


def build_baseline_summary(baseline_metrics: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Tổng hợp 124 lượt nền thành 44 dòng (Mean +- Sample Std ddof=1, Gain_pp, min_k_positive_gain)."""
    grouped: dict[tuple[str, str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    zs_by_dataset: dict[str, dict[str, Any]] = {}

    for rec in baseline_metrics.values():
        key = (rec["dataset"], rec["group"], rec["label_level"], rec["method"], rec["k_shot"])
        grouped[key].append(rec)
        if rec["method"] == "zero_shot":
            zs_by_dataset[rec["dataset"]] = rec

    # Xác định trước mức K nhỏ nhất có mean gain Top-1 > 0 cho từng (dataset, method)
    gain_lookup: dict[tuple[str, str, int], float] = {}
    for (ds, _grp, _lvl, method, k), recs in grouped.items():
        if method == "zero_shot":
            continue
        zs = zs_by_dataset[ds]
        mean_top1 = summarize_across_seeds([r["top1_acc"] for r in recs])["mean"]
        gain_lookup[(ds, method, k)] = compute_gain_pp(mean_top1, zs["top1_acc"])

    min_k_pos: dict[tuple[str, str], str | int] = {}
    for (ds, method, k), g in sorted(gain_lookup.items(), key=lambda item: item[0][2]):
        if g > 0.0 and (ds, method) not in min_k_pos:
            min_k_pos[(ds, method)] = k

    rows: list[dict[str, Any]] = []
    for (ds, grp, lvl, method, k), recs in sorted(
        grouped.items(),
        key=lambda item: (item[0][1], item[0][0], item[0][3], item[0][4]),
    ):
        s_top1 = summarize_across_seeds([r["top1_acc"] for r in recs])
        s_mpca = summarize_across_seeds([r["mean_per_class_acc"] for r in recs])
        zs = zs_by_dataset[ds]
        rows.append({
            "dataset": ds,
            "group": grp,
            "label_level": lvl,
            "method": method,
            "k_shot": k,
            "n_seeds": s_top1["n"],
            "top1_mean": round(s_top1["mean"], 4),
            "top1_std": round(s_top1["std"], 4),
            "mpca_mean": round(s_mpca["mean"], 4),
            "mpca_std": round(s_mpca["std"], 4),
            "gain_top1_pp": round(compute_gain_pp(s_top1["mean"], zs["top1_acc"]), 4),
            "gain_mpca_pp": round(compute_gain_pp(s_mpca["mean"], zs["mean_per_class_acc"]), 4),
            "min_k_positive_gain": "" if method == "zero_shot" else min_k_pos.get((ds, method), ""),
        })
    return rows


def build_ood_gap(
    challenge_metrics: dict[str, dict[str, Any]],
    baseline_metrics: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Tính Gap_pp cho 19 cặp đối chiếu T2 (ID CIFAR-10 -> OOD CIFAR-10.1 v6)."""
    rows: list[dict[str, Any]] = []
    t2_runs = [r for r in challenge_metrics.values() if r["challenge_id"] == "T2"]
    for ood in sorted(t2_runs, key=lambda r: (r["method"], r["k_shot"], r["seed"])):
        src_id = ood["source_run_id"]
        if src_id not in baseline_metrics:
            raise KeyError(f"Không tìm thấy source_run_id={src_id} cho {ood['run_id']}")
        src = baseline_metrics[src_id]
        rows.append({
            "run_id": ood["run_id"],
            "source_run_id": src_id,
            "method": ood["method"],
            "k_shot": ood["k_shot"],
            "seed": ood["seed"],
            "acc_id_top1": round(src["top1_acc"], 4),
            "acc_ood_top1": round(ood["top1_acc"], 4),
            "gap_top1_pp": round(compute_ood_gap_pp(src["top1_acc"], ood["top1_acc"]), 4),
            "acc_id_mpca": round(src["mean_per_class_acc"], 4),
            "acc_ood_mpca": round(ood["mean_per_class_acc"], 4),
            "gap_mpca_pp": round(compute_ood_gap_pp(src["mean_per_class_acc"], ood["mean_per_class_acc"]), 4),
        })
    return rows


GAP_TOLERANCE_PP = 1e-4  # điểm phần trăm; cùng mặc định với tol của verify_runs


def verify_t2_gap_pp(
    challenge_metrics: dict[str, dict[str, Any]],
    baseline_metrics: dict[str, dict[str, Any]],
    challenge_results_path: Path | None,
    tol: float = GAP_TOLERANCE_PP,
) -> int:
    """Đối soát gap_pp của bảng T2 với Acc_ID - Acc_OOD tính lại từ predictions, ghép theo source_run_id.

    Run T2 có gap_pp trong bảng thì phải hữu hạn và lệch không quá tol (điểm phần trăm) so với giá trị tính lại.
    Gap âm là hợp lệ (OOD cao hơn ID). Trả số run đã đối soát. Ô gap_pp trống ở chế độ không strict thì bỏ qua;
    strict đã bắt buộc gap_pp có mặt trong verify_runs.
    """
    existing = _read_existing_results(challenge_results_path)
    checked = 0
    for rid, rec in challenge_metrics.items():
        if rec["challenge_id"] != "T2" or rid not in existing:
            continue
        raw = existing[rid].get("gap_pp")
        if raw is None or str(raw).strip() == "":
            continue
        table_gap = _finite_number(raw, "gap_pp", rid)
        src = baseline_metrics.get(rec["source_run_id"])
        if src is None:
            raise ValueError(f"{rid}: source_run_id={rec['source_run_id']} không có trong manifest nền")
        expected = compute_ood_gap_pp(src["top1_acc"], rec["top1_acc"])
        if abs(table_gap - expected) > tol:
            raise ValueError(
                f"Sai lệch đối soát gap_pp tại {rid}: bảng={table_gap:.6f} vs tính lại "
                f"{src['top1_acc']:.6f} - {rec['top1_acc']:.6f} = {expected:.6f} (ngưỡng {tol:g} pp)"
            )
        checked += 1
    return checked


def build_challenge_summary(
    challenge_metrics: dict[str, dict[str, Any]],
    ood_gap_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Tổng hợp 57 lượt thách thức thành 21 dòng (7 dòng T2 + 14 dòng T3)."""
    gap_by_run = {r["run_id"]: r for r in ood_gap_rows}
    grouped: dict[tuple[str, str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in challenge_metrics.values():
        key = (rec["challenge_id"], rec["dataset"], rec["label_level"], rec["method"], rec["k_shot"])
        grouped[key].append(rec)

    rows: list[dict[str, Any]] = []
    for (cid, ds, lvl, method, k), recs in sorted(grouped.items()):
        s_top1 = summarize_across_seeds([r["top1_acc"] for r in recs])
        s_mpca = summarize_across_seeds([r["mean_per_class_acc"] for r in recs])
        row: dict[str, Any] = {
            "challenge_id": cid,
            "dataset": ds,
            "label_level": lvl,
            "method": method,
            "k_shot": k,
            "n_seeds": s_top1["n"],
            "top1_mean": round(s_top1["mean"], 4),
            "top1_std": round(s_top1["std"], 4),
            "mpca_mean": round(s_mpca["mean"], 4),
            "mpca_std": round(s_mpca["std"], 4),
            "gap_top1_mean": "",
            "gap_top1_std": "",
            "gap_mpca_mean": "",
            "gap_mpca_std": "",
        }
        if cid == "T2":
            g_top1 = summarize_across_seeds([gap_by_run[r["run_id"]]["gap_top1_pp"] for r in recs])
            g_mpca = summarize_across_seeds([gap_by_run[r["run_id"]]["gap_mpca_pp"] for r in recs])
            row["gap_top1_mean"] = round(g_top1["mean"], 4)
            row["gap_top1_std"] = round(g_top1["std"], 4)
            row["gap_mpca_mean"] = round(g_mpca["mean"], 4)
            row["gap_mpca_std"] = round(g_mpca["std"], 4)
        rows.append(row)
    return rows


def build_t1_errors(
    baseline_metrics: dict[str, dict[str, Any]],
    predictions_dir: Path,
    seed: int = 1,
) -> list[dict[str, Any]]:
    """Đối chiếu chuyển lỗi K=1 vs K=16 (seed=1) cho các cặp (dataset, method)."""
    by_key = {
        (r["dataset"], r["method"], r["k_shot"], r["seed"]): r
        for r in baseline_metrics.values()
    }
    datasets = sorted({r["dataset"] for r in baseline_metrics.values()})
    rows: list[dict[str, Any]] = []
    for ds in datasets:
        for method in ("linear_probe", "tip_adapter"):
            r1 = by_key[(ds, method, 1, seed)]
            r16 = by_key[(ds, method, 16, seed)]
            ids1, yt1, yp1 = load_prediction_csv(predictions_dir / f"{r1['run_id']}.csv")
            ids16, yt16, yp16 = load_prediction_csv(predictions_dir / f"{r16['run_id']}.csv")
            if ids1 != ids16 or yt1 != yt16:
                raise ValueError(f"Lệch tập test T1 giữa K=1 và K=16 trên {ds}/{method}")
            tr = analyze_t1_transitions(ids1, yt1, yp1, yp16)
            rows.append({
                "dataset": ds,
                "method": method,
                "seed": seed,
                "wrong_to_right_count": tr["counts"]["wrong_to_right"],
                "right_to_wrong_count": tr["counts"]["right_to_wrong"],
                "wrong_to_wrong_count": tr["counts"]["wrong_to_wrong"],
                "wrong_to_right_examples": ";".join(tr["examples"]["wrong_to_right"]),
                "right_to_wrong_examples": ";".join(tr["examples"]["right_to_wrong"]),
                "wrong_to_wrong_examples": ";".join(tr["examples"]["wrong_to_wrong"]),
                "top_confused_pairs_k16": json.dumps(tr["top_confused_pairs_k16"], ensure_ascii=False),
            })
    return rows


def build_t2_errors(
    challenge_metrics: dict[str, dict[str, Any]],
    predictions_dir: Path,
    k_shot: int = 16,
    seed: int = 1,
) -> list[dict[str, Any]]:
    """Trích tối đa 5 image_id lỗi đầu tiên ở K=16, seed=1 (và Zero-shot) cùng 2 lớp tụt mạnh nhất."""
    target_runs = [
        r for r in challenge_metrics.values()
        if r["challenge_id"] == "T2"
        and ((r["method"] == "zero_shot") or (r["k_shot"] == k_shot and r["seed"] == seed))
    ]
    rows: list[dict[str, Any]] = []
    for ood in sorted(target_runs, key=lambda r: (r["method"], r["k_shot"], r["seed"])):
        src_id = ood["source_run_id"]
        _, yt_id, yp_id = load_prediction_csv(predictions_dir / f"{src_id}.csv")
        ids_ood, yt_ood, yp_ood = load_prediction_csv(predictions_dir / f"{ood['run_id']}.csv")
        err_ids = [img_id for img_id, yt, yp in zip(ids_ood, yt_ood, yp_ood) if yt != yp][:5]
        analysis = analyze_t2_ood_per_class(yt_id, yp_id, yt_ood, yp_ood, top_n_drops=2)
        rows.append({
            "run_id": ood["run_id"],
            "source_run_id": src_id,
            "method": ood["method"],
            "k_shot": ood["k_shot"],
            "seed": ood["seed"],
            "overall_acc_id": round(analysis["overall_acc_id"], 4),
            "overall_acc_ood": round(analysis["overall_acc_ood"], 4),
            "overall_gap_pp": round(analysis["overall_gap_pp"], 4),
            "error_image_ids": ";".join(err_ids),
            "largest_drop_classes": json.dumps(analysis["largest_drop_classes"], ensure_ascii=False),
        })
    return rows


_LABEL_PAIRS = (("true_class_id", "pred_class_id"), ("y_true", "y_pred"))


def load_named_prediction(path: Path, level: str, hierarchy: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """Đọc predictions/<run_id>.csv của một cấp T3 và trả (image_id, tên thật, tên dự đoán) theo TÊN lớp.

    Ưu tiên: cặp true_class_name/pred_class_name khi cả hai cột đủ và khác rỗng. Nếu không, thử cặp
    true_class_id/pred_class_id rồi y_true/y_pred: giá trị là tên lớp thì giữ nguyên (CSV ba cột cũ), là số
    thì ánh xạ tất định qua hierarchy['levels'][level]['classes'][int(idx)] sau khi kiểm tra miền ID.
    """
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Tệp dự đoán rỗng: {path}")
    classes = hierarchy["levels"][level]["classes"]
    known = set(classes)
    image_ids = [r["image_id"] for r in rows]

    def column(key: str) -> list[str] | None:
        """Cột đủ và khác rỗng ở mọi dòng, ngược lại None."""
        values = [(r.get(key) or "").strip() for r in rows]
        return values if all(values) else None

    def check_names(values: list[str]) -> list[str]:
        unknown = sorted({v for v in values if v not in known})
        if unknown:
            raise ValueError(f"{path.name}: tên lớp ngoài cây cấp {level}: {unknown[:3]}")
        return values

    true_names, pred_names = column("true_class_name"), column("pred_class_name")
    if true_names is not None and pred_names is not None:
        return image_ids, check_names(true_names), check_names(pred_names)

    for true_key, pred_key in _LABEL_PAIRS:
        true_raw, pred_raw = column(true_key), column(pred_key)
        if true_raw is None or pred_raw is None:
            continue
        values = true_raw + pred_raw
        if all(v in known for v in values):
            return image_ids, true_raw, pred_raw
        if all(_ID_RE.fullmatch(v) for v in values):
            out_of_range = sorted({int(v) for v in values if int(v) >= len(classes)})
            if out_of_range:
                raise ValueError(
                    f"{path.name}: ID ngoài miền cấp {level} (0..{len(classes) - 1}): {out_of_range[:3]}"
                )
            return image_ids, [classes[int(v)] for v in true_raw], [classes[int(v)] for v in pred_raw]
        raise ValueError(f"{path.name}: nhãn cột {true_key}/{pred_key} không phải tên lớp hay ID số của cấp {level}")
    raise ValueError(f"{path.name}: không có cặp cột nhãn đầy đủ (tên, ID hoặc y_true/y_pred) cho cấp {level}")


def build_hierarchy_metrics(
    baseline_metrics: dict[str, dict[str, Any]],
    challenge_metrics: dict[str, dict[str, Any]],
    predictions_dir: Path,
    hierarchy_json: Path,
) -> list[dict[str, Any]]:
    """Ghép 19 bộ ba (Manufacturer, Family, Variant) của T3 và tính 4 độ đo phân cấp."""
    hierarchy = json.loads(hierarchy_json.read_text(encoding="utf-8"))
    v2f, f2m = load_aircraft_hierarchy_maps(hierarchy_json)
    by_src: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in challenge_metrics.values():
        if rec["challenge_id"] == "T3":
            by_src[(rec["source_run_id"], rec["label_level"])] = rec

    variant_ids = sorted({src_id for src_id, _lvl in by_src})
    rows: list[dict[str, Any]] = []
    for vid in variant_ids:
        v_rec = baseline_metrics[vid]
        f_rec = by_src[(vid, "family")]
        m_rec = by_src[(vid, "manufacturer")]
        ids_v, yt_v, yp_v = load_named_prediction(predictions_dir / f"{vid}.csv", "variant", hierarchy)
        ids_f, yt_f, yp_f = load_named_prediction(predictions_dir / f"{f_rec['run_id']}.csv", "family", hierarchy)
        ids_m, yt_m, yp_m = load_named_prediction(
            predictions_dir / f"{m_rec['run_id']}.csv", "manufacturer", hierarchy
        )

        hm = compute_hierarchical_metrics(
            ids_v, yt_v, yp_v,
            ids_f, yt_f, yp_f,
            ids_m, yt_m, yp_m,
            variant_to_family=v2f,
            family_to_manufacturer=f2m,
        )
        eb = hm["error_breakdown"]
        rows.append({
            "method": v_rec["method"],
            "k_shot": v_rec["k_shot"],
            "seed": v_rec["seed"],
            "variant_run_id": vid,
            "family_run_id": f_rec["run_id"],
            "manufacturer_run_id": m_rec["run_id"],
            "num_samples": hm["num_samples"],
            "level_acc_manufacturer": round(hm["level_acc_manufacturer"], 4),
            "level_acc_family": round(hm["level_acc_family"], 4),
            "level_acc_variant": round(hm["level_acc_variant"], 4),
            "mean_per_class_manufacturer": round(hm["mean_per_class_manufacturer"], 4),
            "mean_per_class_family": round(hm["mean_per_class_family"], 4),
            "mean_per_class_variant": round(hm["mean_per_class_variant"], 4),
            "exact_path_acc": round(hm["exact_path_acc"], 4),
            "consistency_rate": round(hm["consistency_rate"], 4),
            "ancestor_acc_family": round(hm["ancestor_acc_family"], 4),
            "ancestor_acc_manufacturer": round(hm["ancestor_acc_manufacturer"], 4),
            "wrong_variant_right_parent_count": eb["wrong_variant_right_parent_count"],
            "wrong_parent_count": eb["wrong_parent_count"],
            "hierarchy_violation_count": eb["hierarchy_violation_count"],
        })
    return sorted(rows, key=lambda r: (r["method"], r["k_shot"], r["seed"]))


def run_aggregation(
    results_dir: Path,
    predictions_dir: Path,
    out_dir: Path | None = None,
    hierarchy_json: Path | None = None,
    strict_existing: bool = False,
    *,
    splits_dir: Path | None,
) -> dict[str, Path]:
    """Chạy trọn bộ kiểm chứng độc lập 181 dòng và xuất các bảng tổng hợp P7.

    splits_dir là tham số bắt buộc để người gọi phải chọn rõ: đường dẫn splits/ = kiểm chứng thực nghiệm chuẩn (đối
    chiếu từng tệp dự đoán với split test); None = fixture tổng hợp, đầu ra KHÔNG phải kết quả thật.
    """
    out_dir = out_dir or results_dir
    manifest_rows = read_csv_rows(results_dir / "manifest.csv")
    challenge_rows = read_csv_rows(results_dir / "challenge_manifest.csv")

    baseline_metrics = verify_runs(
        manifest_rows,
        predictions_dir,
        existing_results_path=results_dir / "results.csv",
        require_existing=strict_existing,
        splits_dir=splits_dir,
    )
    challenge_metrics = verify_runs(
        challenge_rows,
        predictions_dir,
        existing_results_path=results_dir / "challenge_results.csv",
        require_existing=strict_existing,
        splits_dir=splits_dir,
    )

    verify_t2_gap_pp(challenge_metrics, baseline_metrics, results_dir / "challenge_results.csv")

    summary_rows = build_baseline_summary(baseline_metrics)
    ood_gap_rows = build_ood_gap(challenge_metrics, baseline_metrics)
    challenge_summary_rows = build_challenge_summary(challenge_metrics, ood_gap_rows)
    t1_err_rows = build_t1_errors(baseline_metrics, predictions_dir)
    t2_err_rows = build_t2_errors(challenge_metrics, predictions_dir)

    outputs = {
        "summary": write_csv_rows(out_dir / "summary.csv", SUMMARY_FIELDS, summary_rows),
        "challenge_summary": write_csv_rows(
            out_dir / "challenge_summary.csv", CHALLENGE_SUMMARY_FIELDS, challenge_summary_rows
        ),
        "ood_gap": write_csv_rows(out_dir / "ood_gap.csv", OOD_GAP_FIELDS, ood_gap_rows),
        "t1_errors": write_csv_rows(out_dir / "t1_errors.csv", T1_ERROR_FIELDS, t1_err_rows),
        "t2_errors": write_csv_rows(out_dir / "t2_errors.csv", T2_ERROR_FIELDS, t2_err_rows),
    }

    if hierarchy_json is not None and hierarchy_json.exists():
        hm_rows = build_hierarchy_metrics(baseline_metrics, challenge_metrics, predictions_dir, hierarchy_json)
        outputs["hierarchy_metrics"] = write_csv_rows(
            out_dir / "hierarchy_metrics.csv", HIERARCHY_FIELDS, hm_rows
        )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm chứng độc lập 181 lượt chạy và xuất bảng P7.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--predictions-dir", type=Path, default=None, help="Mặc định: <results-dir>/predictions, nơi run.py ghi")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--hierarchy-json",
        type=Path,
        default=Path("splits/fgvc_aircraft/aircraft_hierarchy.json"),
    )
    parser.add_argument("--strict-existing", action="store_true")
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"),
                        help="Thư mục splits/ chứa test chuẩn để đối chiếu từng tệp dự đoán")
    parser.add_argument("--fixture-mode", action="store_true",
                        help="Bỏ đối chiếu test chuẩn: chỉ dùng cho dữ liệu tổng hợp, KHÔNG phải kết quả thật")
    args = parser.parse_args()
    if args.fixture_mode:
        print("[CẢNH BÁO] --fixture-mode: không đối chiếu test chuẩn, đầu ra không phải kết quả thực nghiệm.",
              file=sys.stderr)

    try:
        outputs = run_aggregation(
            results_dir=args.results_dir,
            predictions_dir=args.predictions_dir or args.results_dir / "predictions",
            out_dir=args.out_dir,
            hierarchy_json=args.hierarchy_json,
            strict_existing=args.strict_existing,
            splits_dir=None if args.fixture_mode else args.splits_dir,
        )
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"[LỖI] {exc}")  # mã thoát 1 để CI và gate nghiệm thu bắt được
    for name, path in outputs.items():
        print(f"[OK] {name}: {path}")


if __name__ == "__main__":
    main()
