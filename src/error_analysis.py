"""Phân tích lỗi P7 (Mục 4.3 & 4.7) từ thư mục predictions/ theo schema 10 cột chuẩn F1.

Tận dụng trực tiếp các hàm chuẩn trong src/evaluate.py:
  - load_prediction_csv
  - analyze_t1_transitions
  - analyze_t2_ood_per_class
  - compute_hierarchical_metrics
  - load_aircraft_hierarchy_maps

Xuất 6 tệp sạch cho báo cáo trong --out-dir:
  1. confusion_pairs.csv    : Top cặp lớp nhầm lẫn theo từng lượt chạy
  2. method_comparison.csv  : Đối chiếu chéo 3 phương pháp (ZS đúng LP sai, Tip sửa ZS/LP, cả 3 sai)
  3. errors.csv             : Bảng mẫu lỗi chi tiết theo từng nhóm đối chiếu 3 phương pháp
  4. t1_transitions.json    : Chuyển trạng thái K=1 -> K=16 (T1)
  5. t2_ood_per_class.csv   : Sụt giảm theo từng lớp ID (cifar10) vs OOD (cifar10_1_v6) (T2)
  6. t3_hierarchy_errors.json: Phân rã lỗi phân cấp 3 tầng FGVC-Aircraft (T3)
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evaluate import (  # noqa: E402
    analyze_t1_transitions,
    analyze_t2_ood_per_class,
    compute_hierarchical_metrics,
    load_aircraft_hierarchy_maps,
    load_prediction_csv,
)

RUN_ID_RE = re.compile(
    r"^(?P<prefix>base|t2|t3)__(?P<dataset>[a-z0-9_]+)__(?P<label_level>[a-z0-9_]+)"
    r"__(?P<method>zero_shot|linear_probe|tip_adapter)__k(?P<k_shot>\d+)__s(?P<seed>\d+)$"
)

CONFUSION_PAIR_FIELDS = [
    "run_id",
    "prefix",
    "dataset",
    "label_level",
    "method",
    "k_shot",
    "seed",
    "rank",
    "true_label",
    "pred_label",
    "count",
    "total_errors",
    "num_samples",
]

METHOD_COMPARISON_FIELDS = [
    "prefix",
    "dataset",
    "label_level",
    "k_shot",
    "seed",
    "num_samples",
    "zs_right_lp_wrong_count",
    "tip_fixes_zs_count",
    "tip_fixes_lp_count",
    "all_three_wrong_count",
    "all_three_right_count",
    "zs_right_lp_wrong_examples",
    "tip_fixes_zs_examples",
    "tip_fixes_lp_examples",
    "all_three_wrong_examples",
]

ERROR_SAMPLE_FIELDS = [
    "prefix",
    "dataset",
    "label_level",
    "k_shot",
    "seed",
    "category",
    "image_id",
    "y_true",
    "zs_pred",
    "lp_pred",
    "tip_pred",
]

T2_PER_CLASS_FIELDS = [
    "run_id",
    "source_run_id",
    "method",
    "k_shot",
    "seed",
    "class_name",
    "acc_id",
    "acc_ood",
    "gap_pp",
    "overall_acc_id",
    "overall_acc_ood",
    "overall_gap_pp",
]


def parse_run_id(run_id: str) -> dict[str, Any] | None:
    m = RUN_ID_RE.match(run_id)
    if not m:
        return None
    return {
        "run_id": run_id,
        "prefix": m.group("prefix"),
        "dataset": m.group("dataset"),
        "label_level": m.group("label_level"),
        "method": m.group("method"),
        "k_shot": int(m.group("k_shot")),
        "seed": int(m.group("seed")),
    }


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def discover_prediction_runs(
    predictions_dir: Path,
    datasets: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    if not predictions_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục predictions: {predictions_dir}")
    ds_filter = set(datasets) if datasets else None
    runs: list[dict[str, Any]] = []
    for csv_path in sorted(predictions_dir.glob("*.csv")):
        meta = parse_run_id(csv_path.stem)
        if meta is None:
            continue
        if ds_filter is not None and meta["dataset"] not in ds_filter:
            continue
        meta["path"] = csv_path
        runs.append(meta)
    return runs


def build_confusion_pairs(
    runs: Sequence[dict[str, Any]],
    top_k_pairs: int = 5,
) -> list[dict[str, Any]]:
    """Trích Top-K cặp lớp nhầm lẫn cho từng lượt chạy."""
    rows: list[dict[str, Any]] = []
    for meta in runs:
        ids, y_true, y_pred = load_prediction_csv(meta["path"], prefer_class_names=True)
        counter: Counter[tuple[str, str]] = Counter()
        total_errors = 0
        for yt, yp in zip(y_true, y_pred):
            if yt != yp:
                total_errors += 1
                counter[(yt, yp)] += 1
        for rank, ((t_lbl, p_lbl), cnt) in enumerate(counter.most_common(top_k_pairs), start=1):
            rows.append({
                "run_id": meta["run_id"],
                "prefix": meta["prefix"],
                "dataset": meta["dataset"],
                "label_level": meta["label_level"],
                "method": meta["method"],
                "k_shot": meta["k_shot"],
                "seed": meta["seed"],
                "rank": rank,
                "true_label": t_lbl,
                "pred_label": p_lbl,
                "count": int(cnt),
                "total_errors": int(total_errors),
                "num_samples": int(len(ids)),
            })
    return rows


def build_method_comparison(
    runs: Sequence[dict[str, Any]],
    max_examples: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Đối chiếu chéo 3 phương pháp (Zero-shot, Linear Probe, Tip-Adapter) cùng (prefix, dataset, level, K, seed)."""
    by_key = {
        (r["prefix"], r["dataset"], r["label_level"], r["method"], r["k_shot"], r["seed"]): r
        for r in runs
    }
    combos = sorted(
        {
            (r["prefix"], r["dataset"], r["label_level"], r["k_shot"], r["seed"])
            for r in runs
            if r["method"] in ("linear_probe", "tip_adapter")
        }
    )

    comp_rows: list[dict[str, Any]] = []
    err_rows: list[dict[str, Any]] = []

    for prefix, ds, lvl, k, seed in combos:
        zs_meta = by_key.get((prefix, ds, lvl, "zero_shot", 0, 0))
        lp_meta = by_key.get((prefix, ds, lvl, "linear_probe", k, seed))
        tip_meta = by_key.get((prefix, ds, lvl, "tip_adapter", k, seed))
        if not (zs_meta and lp_meta and tip_meta):
            continue

        ids_zs, yt_zs, yp_zs = load_prediction_csv(zs_meta["path"], prefer_class_names=True)
        ids_lp, yt_lp, yp_lp = load_prediction_csv(lp_meta["path"], prefer_class_names=True)
        ids_tip, yt_tip, yp_tip = load_prediction_csv(tip_meta["path"], prefer_class_names=True)

        if not (ids_zs == ids_lp == ids_tip and yt_zs == yt_lp == yt_tip):
            raise ValueError(f"Lệch image_id/y_true giữa 3 phương pháp tại {prefix}/{ds}/{lvl}/k{k}/s{seed}")

        zs_right_lp_wrong: list[tuple[str, str, str, str, str]] = []
        tip_fixes_zs: list[tuple[str, str, str, str, str]] = []
        tip_fixes_lp: list[tuple[str, str, str, str, str]] = []
        all_three_wrong: list[tuple[str, str, str, str, str]] = []
        all_three_right = 0

        for iid, yt, p_zs, p_lp, p_tip in zip(ids_zs, yt_zs, yp_zs, yp_lp, yp_tip):
            ok_zs = p_zs == yt
            ok_lp = p_lp == yt
            ok_tip = p_tip == yt
            rec = (iid, yt, p_zs, p_lp, p_tip)
            if ok_zs and not ok_lp:
                zs_right_lp_wrong.append(rec)
            if (not ok_zs) and ok_tip:
                tip_fixes_zs.append(rec)
            if (not ok_lp) and ok_tip:
                tip_fixes_lp.append(rec)
            if (not ok_zs) and (not ok_lp) and (not ok_tip):
                all_three_wrong.append(rec)
            if ok_zs and ok_lp and ok_tip:
                all_three_right += 1

        comp_rows.append({
            "prefix": prefix,
            "dataset": ds,
            "label_level": lvl,
            "k_shot": k,
            "seed": seed,
            "num_samples": len(ids_zs),
            "zs_right_lp_wrong_count": len(zs_right_lp_wrong),
            "tip_fixes_zs_count": len(tip_fixes_zs),
            "tip_fixes_lp_count": len(tip_fixes_lp),
            "all_three_wrong_count": len(all_three_wrong),
            "all_three_right_count": all_three_right,
            "zs_right_lp_wrong_examples": ";".join(x[0] for x in zs_right_lp_wrong[:max_examples]),
            "tip_fixes_zs_examples": ";".join(x[0] for x in tip_fixes_zs[:max_examples]),
            "tip_fixes_lp_examples": ";".join(x[0] for x in tip_fixes_lp[:max_examples]),
            "all_three_wrong_examples": ";".join(x[0] for x in all_three_wrong[:max_examples]),
        })

        for cat, items in (
            ("zs_right_lp_wrong", zs_right_lp_wrong),
            ("tip_fixes_zs", tip_fixes_zs),
            ("tip_fixes_lp", tip_fixes_lp),
            ("all_three_wrong", all_three_wrong),
        ):
            for iid, yt, p_zs, p_lp, p_tip in items[:max_examples]:
                err_rows.append({
                    "prefix": prefix,
                    "dataset": ds,
                    "label_level": lvl,
                    "k_shot": k,
                    "seed": seed,
                    "category": cat,
                    "image_id": iid,
                    "y_true": yt,
                    "zs_pred": p_zs,
                    "lp_pred": p_lp,
                    "tip_pred": p_tip,
                })

    return comp_rows, err_rows


def build_t1_transitions_report(
    runs: Sequence[dict[str, Any]],
    max_examples: int = 5,
    top_k_pairs: int = 5,
) -> list[dict[str, Any]]:
    """Phân tích chuyển trạng thái K=1 -> K=16 cho nhánh baseline T1."""
    by_key = {
        (r["dataset"], r["label_level"], r["method"], r["k_shot"], r["seed"]): r
        for r in runs
        if r["prefix"] == "base"
    }
    combos = sorted(
        {
            (r["dataset"], r["label_level"], r["method"], r["seed"])
            for r in runs
            if r["prefix"] == "base" and r["method"] in ("linear_probe", "tip_adapter")
        }
    )

    out: list[dict[str, Any]] = []
    for ds, lvl, method, seed in combos:
        r1 = by_key.get((ds, lvl, method, 1, seed))
        r16 = by_key.get((ds, lvl, method, 16, seed))
        if not (r1 and r16):
            continue
        ids1, yt1, yp1 = load_prediction_csv(r1["path"], prefer_class_names=True)
        ids16, yt16, yp16 = load_prediction_csv(r16["path"], prefer_class_names=True)
        if ids1 != ids16 or yt1 != yt16:
            raise ValueError(f"Lệch tập test T1 giữa K=1 và K=16 trên {ds}/{lvl}/{method}/s{seed}")
        tr = analyze_t1_transitions(
            ids1,
            yt1,
            yp1,
            yp16,
            max_examples=max_examples,
            top_n_pairs=top_k_pairs,
        )
        out.append({
            "dataset": ds,
            "label_level": lvl,
            "method": method,
            "seed": seed,
            "k1_run_id": r1["run_id"],
            "k16_run_id": r16["run_id"],
            **tr,
        })
    return out


def build_t2_ood_per_class_report(
    runs: Sequence[dict[str, Any]],
    top_k_pairs: int = 5,
) -> list[dict[str, Any]]:
    """Phân tích sụt giảm Accuracy theo từng lớp T2 OOD (cifar10 -> cifar10_1_v6)."""
    base_c10 = {
        (r["method"], r["k_shot"], r["seed"]): r
        for r in runs
        if r["prefix"] == "base" and r["dataset"] == "cifar10" and r["label_level"] == "default"
    }
    t2_runs = [r for r in runs if r["prefix"] == "t2" and r["dataset"] == "cifar10_1_v6"]

    rows: list[dict[str, Any]] = []
    for ood in sorted(t2_runs, key=lambda r: (r["method"], r["k_shot"], r["seed"])):
        src = base_c10.get((ood["method"], ood["k_shot"], ood["seed"]))
        if src is None:
            continue
        _, yt_id, yp_id = load_prediction_csv(src["path"], prefer_class_names=True)
        _, yt_ood, yp_ood = load_prediction_csv(ood["path"], prefer_class_names=True)
        analysis = analyze_t2_ood_per_class(yt_id, yp_id, yt_ood, yp_ood, top_n_drops=top_k_pairs)
        for cls_rec in analysis["per_class"]:
            rows.append({
                "run_id": ood["run_id"],
                "source_run_id": src["run_id"],
                "method": ood["method"],
                "k_shot": ood["k_shot"],
                "seed": ood["seed"],
                "class_name": cls_rec["class_name"],
                "acc_id": round(float(cls_rec["acc_id"]), 4),
                "acc_ood": round(float(cls_rec["acc_ood"]), 4),
                "gap_pp": round(float(cls_rec["gap_pp"]), 4),
                "overall_acc_id": round(float(analysis["overall_acc_id"]), 4),
                "overall_acc_ood": round(float(analysis["overall_acc_ood"]), 4),
                "overall_gap_pp": round(float(analysis["overall_gap_pp"]), 4),
            })
    return rows


def build_t3_hierarchy_errors_report(
    runs: Sequence[dict[str, Any]],
    hierarchy_json: Path,
    max_examples: int = 5,
) -> list[dict[str, Any]]:
    """Phân rã lỗi phân cấp 3 tầng FGVC-Aircraft (wrong_variant_right_parent, wrong_parent, hierarchy_violation)."""
    if not hierarchy_json.is_file():
        return []
    v2f, f2m = load_aircraft_hierarchy_maps(hierarchy_json)

    ac_runs = [r for r in runs if r["dataset"] == "fgvc_aircraft"]
    by_key = {(r["label_level"], r["method"], r["k_shot"], r["seed"]): r for r in ac_runs}
    combos = sorted({(r["method"], r["k_shot"], r["seed"]) for r in ac_runs})

    out: list[dict[str, Any]] = []
    for method, k, seed in combos:
        rv = by_key.get(("variant", method, k, seed))
        rf = by_key.get(("family", method, k, seed))
        rm = by_key.get(("manufacturer", method, k, seed))
        if not (rv and rf and rm):
            continue

        ids_v, yt_v, yp_v = load_prediction_csv(
            rv["path"], prefer_class_names=True, level="variant", hierarchy_json=hierarchy_json
        )
        ids_f, yt_f, yp_f = load_prediction_csv(
            rf["path"], prefer_class_names=True, level="family", hierarchy_json=hierarchy_json
        )
        ids_m, yt_m, yp_m = load_prediction_csv(
            rm["path"], prefer_class_names=True, level="manufacturer", hierarchy_json=hierarchy_json
        )
        hm = compute_hierarchical_metrics(
            ids_v, yt_v, yp_v,
            ids_f, yt_f, yp_f,
            ids_m, yt_m, yp_m,
            variant_to_family=v2f,
            family_to_manufacturer=f2m,
            max_error_examples=max_examples,
        )
        out.append({
            "method": method,
            "k_shot": k,
            "seed": seed,
            "variant_run_id": rv["run_id"],
            "family_run_id": rf["run_id"],
            "manufacturer_run_id": rm["run_id"],
            **hm,
        })
    return out


def run_error_analysis(
    predictions_dir: Path,
    out_dir: Path,
    *,
    hierarchy_json: Path | None = None,
    datasets: Sequence[str] | None = None,
    top_k_pairs: int = 5,
    max_examples: int = 5,
) -> dict[str, Path]:
    """Chạy trọn bộ phân tích lỗi P7 và xuất đầy đủ các tệp CSV/JSON vào out_dir."""
    runs = discover_prediction_runs(predictions_dir, datasets=datasets)
    out_dir.mkdir(parents=True, exist_ok=True)

    confusion_rows = build_confusion_pairs(runs, top_k_pairs=top_k_pairs)
    comp_rows, err_rows = build_method_comparison(runs, max_examples=max_examples)
    t1_report = build_t1_transitions_report(runs, max_examples=max_examples, top_k_pairs=top_k_pairs)
    t2_rows = build_t2_ood_per_class_report(runs, top_k_pairs=top_k_pairs)
    hier_path = hierarchy_json or (ROOT / "splits" / "fgvc_aircraft" / "aircraft_hierarchy.json")
    t3_report = build_t3_hierarchy_errors_report(runs, hier_path, max_examples=max_examples)

    return {
        "confusion_pairs": _write_csv(out_dir / "confusion_pairs.csv", CONFUSION_PAIR_FIELDS, confusion_rows),
        "method_comparison": _write_csv(out_dir / "method_comparison.csv", METHOD_COMPARISON_FIELDS, comp_rows),
        "errors": _write_csv(out_dir / "errors.csv", ERROR_SAMPLE_FIELDS, err_rows),
        "t1_transitions": _write_json(out_dir / "t1_transitions.json", t1_report),
        "t2_ood_per_class": _write_csv(out_dir / "t2_ood_per_class.csv", T2_PER_CLASS_FIELDS, t2_rows),
        "t3_hierarchy_errors": _write_json(out_dir / "t3_hierarchy_errors.json", t3_report),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phân tích lỗi P7 (Mục 4.3 & 4.7) từ results/predictions/.")
    parser.add_argument("--predictions-dir", type=Path, default=ROOT / "results" / "predictions")
    parser.add_argument(
        "--hierarchy-json",
        type=Path,
        default=ROOT / "splits" / "fgvc_aircraft" / "aircraft_hierarchy.json",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "error_analysis")
    parser.add_argument("--datasets", nargs="+", default=None, help="Lọc theo danh sách dataset")
    parser.add_argument("--top-k-pairs", type=int, default=5, help="Số cặp lớp nhầm lẫn nhiều nhất mỗi lượt")
    parser.add_argument("--max-examples", type=int, default=5, help="Số image_id ví dụ tối đa mỗi nhóm lỗi")
    args = parser.parse_args(argv)

    outputs = run_error_analysis(
        predictions_dir=args.predictions_dir,
        out_dir=args.out_dir,
        hierarchy_json=args.hierarchy_json,
        datasets=args.datasets,
        top_k_pairs=args.top_k_pairs,
        max_examples=args.max_examples,
    )
    for name, path in outputs.items():
        print(f"[OK] {name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
