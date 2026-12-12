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


def verify_runs(
    manifest_rows: list[dict[str, str]],
    predictions_dir: Path,
    existing_results_path: Path | None = None,
    require_existing: bool = False,
    tol: float = 1e-4,
) -> dict[str, dict[str, Any]]:
    """Tính lại độc lập Top-1 và MPCA từ predictions/<run_id>.csv; đối soát nếu có file results."""
    existing = _read_existing_results(existing_results_path)
    if require_existing and not existing:
        raise FileNotFoundError(f"Không tìm thấy tệp kết quả để đối soát: {existing_results_path}")

    verified: dict[str, dict[str, Any]] = {}
    for row in manifest_rows:
        rid = row["run_id"]
        if rid in verified:
            raise ValueError(f"Manifest chứa run_id trùng lặp: {rid}")
        pred_path = predictions_dir / f"{rid}.csv"
        if not pred_path.exists():
            raise FileNotFoundError(f"Thiếu tệp dự đoán cho {rid}: {pred_path}")

        ids, y_true, y_pred = load_prediction_csv(pred_path)
        metrics = compute_classification_metrics(y_true, y_pred, image_ids=ids)

        if rid in existing:
            ex = existing[rid]
            for key in ("top1_acc", "mean_per_class_acc"):
                if key in ex and ex[key] != "":
                    diff = abs(float(ex[key]) - metrics[key])
                    if diff > tol:
                        raise ValueError(
                            f"Sai lệch đối soát độc lập tại {rid} ({key}): "
                            f"bảng={float(ex[key]):.6f} vs tính lại={metrics[key]:.6f}"
                        )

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


def build_hierarchy_metrics(
    baseline_metrics: dict[str, dict[str, Any]],
    challenge_metrics: dict[str, dict[str, Any]],
    predictions_dir: Path,
    hierarchy_json: Path,
) -> list[dict[str, Any]]:
    """Ghép 19 bộ ba (Manufacturer, Family, Variant) của T3 và tính 4 độ đo phân cấp."""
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
        ids_v, yt_v, yp_v = load_prediction_csv(predictions_dir / f"{vid}.csv")
        ids_f, yt_f, yp_f = load_prediction_csv(predictions_dir / f"{f_rec['run_id']}.csv")
        ids_m, yt_m, yp_m = load_prediction_csv(predictions_dir / f"{m_rec['run_id']}.csv")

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
) -> dict[str, Path]:
    """Chạy trọn bộ kiểm chứng độc lập 181 dòng và xuất các bảng tổng hợp P7."""
    out_dir = out_dir or results_dir
    manifest_rows = read_csv_rows(results_dir / "manifest.csv")
    challenge_rows = read_csv_rows(results_dir / "challenge_manifest.csv")

    baseline_metrics = verify_runs(
        manifest_rows,
        predictions_dir,
        existing_results_path=results_dir / "results.csv",
        require_existing=strict_existing,
    )
    challenge_metrics = verify_runs(
        challenge_rows,
        predictions_dir,
        existing_results_path=results_dir / "challenge_results.csv",
        require_existing=strict_existing,
    )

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
    parser.add_argument("--predictions-dir", type=Path, default=Path("predictions"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--hierarchy-json",
        type=Path,
        default=Path("splits/fgvc_aircraft/aircraft_hierarchy.json"),
    )
    parser.add_argument("--strict-existing", action="store_true")
    args = parser.parse_args()

    outputs = run_aggregation(
        results_dir=args.results_dir,
        predictions_dir=args.predictions_dir,
        out_dir=args.out_dir,
        hierarchy_json=args.hierarchy_json,
        strict_existing=args.strict_existing,
    )
    for name, path in outputs.items():
        print(f"[OK] {name}: {path}")


if __name__ == "__main__":
    main()
