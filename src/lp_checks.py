"""Kiểm chứng và phân tích Linear Probe cho P7 (Mục 4.4, RQ4) - Trần Phan Gia Hiển (24127161).

Sinh lại từ mã nguồn (không gõ tay) ba bảng và hai hình đã nộp trong results/:
  rerun_check_lp.csv       chạy lại 4 cấu hình Linear Probe đại diện (K=16, seed 1) qua src/run.py vào thư mục tạm,
                           so từng ảnh dự đoán với kết quả chính thức (không ghi đè results/)
  lp_c_sensitivity_val.csv độ nhạy Validation Top-1 theo C_lp, hội tụ, số lần mỗi C được chọn (từ results/tuning/)
  timing_summary_rq4.csv   tổng hợp results/timing_same_machine.csv theo (pha, phương pháp, tập, thiết bị)
  figures/lp_c_sensitivity.png, figures/rq4_cost_comparison.png

Chạy từ thư mục gốc dự án:
  python src/lp_checks.py all                       # cả ba bảng và hai hình vào results/
  python src/lp_checks.py timing --out-dir /tmp/x   # chỉ bảng thời gian, ghi chỗ khác
Chỉ `rerun` cần features/ (gitignore); `sensitivity` và `timing` chỉ đọc results/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evaluate import compute_classification_metrics  # noqa: E402

DEFAULT_RERUN_IDS = (
    "base__cifar10__default__linear_probe__k16__s1",
    "base__caltech101__default__linear_probe__k16__s1",
    "base__flowers102__default__linear_probe__k16__s1",
    "base__fgvc_aircraft__variant__linear_probe__k16__s1",
)
SENSITIVITY_KS = (1, 4, 16)
# timing.csv ghi lúc ba thành viên chạy riêng phần của mình, không so được với nhau; tệp này đo lại cả 181 lượt trên một máy
TIMING_FILE = "timing_same_machine.csv"
METHODS = ("zero_shot", "linear_probe", "tip_adapter")
# số lớp từng tập x 4 ảnh/lớp = số ảnh Selected Val (protocol: 4 ảnh/lớp, seed 2026)
VAL_CLASSES = {"cifar10": 10, "caltech101": 100, "flowers102": 102, "fgvc_aircraft": 100}
DATASET_LABEL = {"cifar10": "CIFAR-10", "cifar10_1_v6": "CIFAR-10.1 (OOD)", "caltech101": "Caltech-101",
                 "flowers102": "Flowers102", "fgvc_aircraft": "FGVC-Aircraft"}  # thứ tự hiển thị của hình và Bảng 4.4

RERUN_FIELDS = ["run_id", "dataset", "label_level", "num_samples", "official_top1_acc", "rerun_top1_acc", "delta_top1_pp",
                "official_mpca", "rerun_mpca", "delta_mpca_pp", "pred_match_count", "pred_mismatch_count",
                "pred_match_rate_pct", "max_prob_abs_diff"]
SENS_FIELDS = ["dataset", "label_level", "k_shot", "C", "n_seeds", "val_top1_mean", "val_top1_std", "mean_n_iter",
               "max_n_iter", "all_converged", "chosen_count"]
TIMING_FIELDS = ["phase", "method", "dataset", "device", "n_measurements", "mean_seconds", "std_seconds",
                 "min_seconds", "max_seconds", "mean_ms"]


def _read(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write(path: Path, fields: Sequence[str], rows: Sequence[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    return path


def _f6(v: float) -> str:
    """6 chữ số thập phân, không in '-0.000000' khi hiệu hai số bằng nhau chỉ lệch sai số làm tròn."""
    return f"{round(v, 6) + 0.0:.6f}"


def _std(values: Sequence[float]) -> float:
    """Độ lệch chuẩn mẫu (ddof=1); 0 khi chỉ có một giá trị, cùng quy ước với evaluate.summarize_across_seeds."""
    return statistics.stdev(values) if len(values) > 1 else 0.0


# ───────────────────────── 1. chạy lại và so khớp ─────────────────────────
def compare_predictions(official: Path, rerun: Path) -> dict[str, Any]:
    """So hai tệp dự đoán cùng run_id theo image_id: số ảnh khớp y_pred, lệch xác suất lớn nhất, metric tính lại."""
    a = {r["image_id"]: r for r in _read(official)}
    b = {r["image_id"]: r for r in _read(rerun)}
    if set(a) != set(b):
        raise ValueError(f"Tập image_id khác nhau giữa {official.name} và {rerun.name}")
    ids = sorted(a)
    match = sum(a[i]["y_pred"] == b[i]["y_pred"] for i in ids)
    prob_diff = max(abs(float(a[i]["top1_prob"]) - float(b[i]["top1_prob"])) for i in ids)
    ma = compute_classification_metrics([a[i]["y_true"] for i in ids], [a[i]["y_pred"] for i in ids])
    mb = compute_classification_metrics([b[i]["y_true"] for i in ids], [b[i]["y_pred"] for i in ids])
    return {"n": len(ids), "match": match, "prob_diff": prob_diff, "official": ma, "rerun": mb}


def rerun_check_lp(root: Path, out_csv: Path, run_ids: Sequence[str] = DEFAULT_RERUN_IDS) -> Path:
    """Chạy lại các run_id qua run.run_experiments vào thư mục tạm rồi đối chiếu với kết quả chính thức."""
    import run as run_module  # nạp muộn: run.py kéo theo nhiều phụ thuộc, các hàm khác không cần

    root = root.resolve()
    res_dir = root / "results"
    manifest = {r["run_id"]: r for f in ("manifest.csv", "challenge_manifest.csv") for r in _read(res_dir / f)}
    official = {r["run_id"]: r for r in _read(res_dir / "results.csv")}
    rows = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "results"
        tmp.mkdir()
        for f in ("manifest.csv", "challenge_manifest.csv"):
            shutil.copy2(res_dir / f, tmp / f)
        summary = run_module.run_experiments(root=root, results_dir=tmp, run_ids=list(run_ids), split="test")
        if summary["failed"] or len(summary["executed"]) != len(run_ids):
            raise RuntimeError(f"Chạy lại thất bại: {summary['failed']}")
        for rid in run_ids:
            cmp = compare_predictions(res_dir / "predictions" / f"{rid}.csv", tmp / "predictions" / f"{rid}.csv")
            rec = official[rid]
            o_top1, o_mpca = float(rec["top1_acc"]), float(rec["mean_per_class_acc"])
            r_top1, r_mpca = cmp["rerun"]["top1_acc"], cmp["rerun"]["mean_per_class_acc"]
            rows.append({
                "run_id": rid, "dataset": manifest[rid]["dataset"], "label_level": manifest[rid]["label_level"],
                "num_samples": cmp["n"],
                "official_top1_acc": _f6(o_top1), "rerun_top1_acc": _f6(r_top1), "delta_top1_pp": _f6(r_top1 - o_top1),
                "official_mpca": _f6(o_mpca), "rerun_mpca": _f6(r_mpca), "delta_mpca_pp": _f6(r_mpca - o_mpca),
                "pred_match_count": cmp["match"], "pred_mismatch_count": cmp["n"] - cmp["match"],
                "pred_match_rate_pct": f"{100.0 * cmp['match'] / cmp['n']:.4f}", "max_prob_abs_diff": f"{cmp['prob_diff']:.2e}",
            })
    return _write(out_csv, RERUN_FIELDS, rows)


# ───────────────────────── 2. độ nhạy C_lp ─────────────────────────
def c_sensitivity(root: Path, out_csv: Path, out_png: Path | None = None, ks: Sequence[int] = SENSITIVITY_KS) -> Path:
    """Gộp log tuning của các lượt Linear Probe nền theo (tập, K, C): trung bình/độ lệch chuẩn Val Top-1 qua seed."""
    res_dir = root / "results"
    runs = [r for r in _read(res_dir / "results.csv") if r["method"] == "linear_probe" and int(r["k_shot"]) in ks]
    groups: dict[tuple, list[dict[str, str]]] = defaultdict(list)
    chosen: dict[tuple, int] = defaultdict(int)
    for r in runs:
        key = (r["dataset"], r["label_level"], int(r["k_shot"]))
        best_c = float(json.loads(r["best_hparams"])["C"])
        for x in _read(res_dir / "tuning" / f"{r['run_id']}_log.csv"):
            groups[key + (float(x["C"]),)].append(x)
        chosen[key + (best_c,)] += 1
    rows = []
    order = {d: i for i, d in enumerate(VAL_CLASSES)}  # thứ tự tập như trong báo cáo, không theo bảng chữ cái
    for (ds, lv, k, c), xs in sorted(groups.items(), key=lambda kv: (order.get(kv[0][0], len(order)), kv[0])):
        vals = [float(x["val_top1"]) for x in xs]
        rows.append({
            "dataset": ds, "label_level": lv, "k_shot": k, "C": f"{c:g}", "n_seeds": len(xs),
            "val_top1_mean": f"{statistics.mean(vals):.4f}", "val_top1_std": f"{_std(vals):.4f}",
            "mean_n_iter": f"{statistics.mean(int(x['n_iter']) for x in xs):.2f}",
            "max_n_iter": max(int(x["n_iter"]) for x in xs),
            "all_converged": all(x["converged"] == "True" for x in xs), "chosen_count": chosen[(ds, lv, k, c)],
        })
    out = _write(out_csv, SENS_FIELDS, rows)
    if out_png is not None:
        _plot_sensitivity(rows, out_png)
    return out


def _plot_sensitivity(rows: Sequence[dict[str, Any]], out_png: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    datasets = [d for d in VAL_CLASSES if any(r["dataset"] == d for r in rows)]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), sharex=True)
    styles = {1: ("#94a3b8", "o", "--"), 4: ("#0284c7", "s", "-."), 16: ("#1d4ed8", "^", "-")}
    for ax, ds in zip(axes.ravel(), datasets):
        for k in sorted({int(r["k_shot"]) for r in rows}):
            sel = sorted((r for r in rows if r["dataset"] == ds and int(r["k_shot"]) == k), key=lambda r: float(r["C"]))
            col, mk, ls = styles.get(k, ("#475569", "o", "-"))
            xs = range(len(sel))
            ax.errorbar(xs, [float(r["val_top1_mean"]) for r in sel], yerr=[float(r["val_top1_std"]) for r in sel],
                        color=col, marker=mk, linestyle=ls, linewidth=2, capsize=3, label=f"K = {k}")
        ax.set_xticks(range(len(sel)))
        ax.set_xticklabels([f"{float(r['C']):g}" for r in sel])
        lv = next(r["label_level"] for r in rows if r["dataset"] == ds)
        ax.set_title(f"{DATASET_LABEL[ds]}{' ' + lv.capitalize() if lv != 'default' else ''} ({4 * VAL_CLASSES[ds]} ảnh val)", fontweight="bold")
        ax.set_ylabel("Validation Top-1 (%)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel(r"Hệ số điều chuẩn ngược $C_{\mathrm{lp}}$")
    fig.suptitle(r"Độ nhạy Validation Top-1 của Linear Probe theo $C_{\mathrm{lp}}$ (Mean ± Std qua 3 seed)", fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_png


# ───────────────────────── 3. tổng hợp thời gian RQ4 ─────────────────────────
def _method_of(run_id: str) -> str | None:
    return next((m for m in METHODS if f"__{m}__" in run_id), None)


def timing_summary(root: Path, out_csv: Path, out_png: Path | None = None) -> Path:
    """Gộp results/timing_same_machine.csv theo (pha, phương pháp, tập, thiết bị); encode_shared dùng chung nên method = 'shared'."""
    groups: dict[tuple, list[float]] = defaultdict(list)
    for r in _read(root / "results" / TIMING_FILE):
        if r["phase"] == "encode_shared":
            key = (r["phase"], "shared", r["feature_task_id"].split("__")[0], r["device"])
        else:
            method = _method_of(r["run_id"])
            if method is None:
                raise ValueError(f"Không nhận ra phương pháp của run_id: {r['run_id']}")
            key = (r["phase"], method, r["run_id"].split("__")[1], r["device"])
        groups[key].append(float(r["seconds"]))
    rows = []
    for (phase, method, ds, dev), v in sorted(groups.items()):
        m = statistics.mean(v)
        rows.append({"phase": phase, "method": method, "dataset": ds, "device": dev, "n_measurements": len(v),
                     "mean_seconds": f"{m:.6f}", "std_seconds": f"{_std(v):.6f}", "min_seconds": f"{min(v):.6f}",
                     "max_seconds": f"{max(v):.6f}", "mean_ms": f"{m * 1000:.3f}"})
    out = _write(out_csv, TIMING_FIELDS, rows)
    if out_png is not None:
        _plot_timing(rows, out_png)
    return out


def _plot_timing(rows: Sequence[dict[str, Any]], out_png: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    mean = {(r["phase"], r["method"], r["dataset"]): float(r["mean_seconds"]) for r in rows}
    colors = {"zero_shot": "#059669", "linear_probe": "#2563eb", "tip_adapter": "#d97706"}
    names = {"zero_shot": "Zero-shot", "linear_probe": "Linear Probe", "tip_adapter": "Tip-Adapter"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(14.5, 5.6))
    ds_prep = [d for d in DATASET_LABEL if ("prepare", "linear_probe", d) in mean]
    x = np.arange(len(ds_prep)); w = 0.36
    for off, m, lab in ((-w / 2, "linear_probe", "Linear Probe (quét 6 mức C)"), (w / 2, "tip_adapter", "Tip-Adapter (dựng cache + quét 25 cặp)")):
        vals = [mean[("prepare", m, d)] for d in ds_prep]
        bars = a.bar(x + off, vals, w, color=colors[m], label=lab)
        for bar, v in zip(bars, vals):
            a.annotate(f"{v:.3f}s" if v >= 1 or m == "linear_probe" and v >= 0.05 else f"{v * 1000:.1f}ms",
                       (bar.get_x() + bar.get_width() / 2, v), ha="center", va="bottom", fontsize=9, xytext=(0, 3), textcoords="offset points")
    a.set_yscale("log"); a.set_xticks(x); a.set_xticklabels([DATASET_LABEL[d] for d in ds_prep])
    a.set_ylabel("Thời gian chuẩn bị trung bình (giây, log)"); a.set_title("(a) Pha chuẩn bị (prepare) trên CPU", fontweight="bold")
    a.legend(loc="upper left"); a.grid(True, axis="y", which="major", linestyle="--", alpha=0.4); a.set_ylim(top=a.get_ylim()[1] * 3)
    ds_inf = [d for d in DATASET_LABEL if ("infer", "linear_probe", d) in mean]
    x = np.arange(len(ds_inf)); w = 0.26
    for i, m in enumerate(METHODS):
        vals = [mean.get(("infer", m, d), float("nan")) * 1000 for d in ds_inf]
        bars = b.bar(x + (i - 1) * w, vals, w, color=colors[m], label=names[m])
        for bar, v in zip(bars, vals):
            if not math.isnan(v):
                b.annotate(f"{v:.1f}", (bar.get_x() + bar.get_width() / 2, v), ha="center", va="bottom", fontsize=9, xytext=(0, 3), textcoords="offset points")
    b.set_xticks(x); b.set_xticklabels([DATASET_LABEL[d].replace(" (OOD)", "\n(OOD)") for d in ds_inf])
    b.set_ylabel("Thời gian suy luận trung bình (ms / tập test)"); b.set_title("(b) Pha suy luận (infer) trên CPU", fontweight="bold")
    b.legend(loc="upper left"); b.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.suptitle("So sánh chi phí thời gian pha chuẩn bị và suy luận giữa ba phương pháp (CPU)", fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_png


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Kiểm chứng Linear Probe và tổng hợp chi phí RQ4 (P7).")
    p.add_argument("what", choices=["rerun", "sensitivity", "timing", "all"])
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out-dir", type=Path, default=None, help="Thư mục ghi CSV (mặc định results/error_analysis)")
    p.add_argument("--fig-dir", type=Path, default=None, help="Thư mục ghi hình (mặc định results/figures)")
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args(argv)
    out_dir = a.out_dir or a.root / "results" / "error_analysis"
    fig_dir = a.fig_dir or a.root / "results" / "figures"
    if a.what in ("rerun", "all"):
        print("[OK]", rerun_check_lp(a.root, out_dir / "rerun_check_lp.csv"))
    if a.what in ("sensitivity", "all"):
        print("[OK]", c_sensitivity(a.root, out_dir / "lp_c_sensitivity_val.csv", None if a.no_figures else fig_dir / "lp_c_sensitivity.png"))
    if a.what in ("timing", "all"):
        print("[OK]", timing_summary(a.root, out_dir / "timing_summary_rq4.csv", None if a.no_figures else fig_dir / "rq4_cost_comparison.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
