"""Kiểm thử src/lp_checks.py: số học trên dữ liệu giả, và bảng đã nộp phải sinh lại được từ results/ (P7, Hiển)."""

from __future__ import annotations

import csv
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import lp_checks as lc  # noqa: E402


def _write(path: Path, fields, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def _read(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class TestTimingSummary(unittest.TestCase):
    def test_groups_stats_and_order(self) -> None:
        fields = ["feature_task_id", "run_id", "phase", "repeat", "seconds", "peak_mem_mb", "device"]
        rows = [
            {"feature_task_id": "cifar10__test", "run_id": "", "phase": "encode_shared", "repeat": 1, "seconds": 30.0, "peak_mem_mb": 993.3, "device": "cuda"},
        ]
        lp = "base__cifar10__default__linear_probe__k1__s1"
        tip = "base__cifar10__default__tip_adapter__k1__s1"
        for rid, secs in ((lp, (0.1, 0.2, 0.3)), (tip, (0.002, 0.004, 0.006))):
            for i, v in enumerate(secs, 1):
                rows.append({"feature_task_id": "cifar10__train", "run_id": rid, "phase": "prepare", "repeat": i, "seconds": v, "peak_mem_mb": "", "device": "cpu"})
        rows.append({"feature_task_id": "cifar10_1_v6__test", "run_id": "t2__cifar10_1_v6__default__zero_shot__k0__s0", "phase": "infer", "repeat": 1, "seconds": 0.001, "peak_mem_mb": "", "device": "cpu"})
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(root / "results" / lc.TIMING_FILE, fields, rows)
            out = lc.timing_summary(root, root / "out.csv")
            got = _read(out)
        self.assertEqual([(r["phase"], r["method"], r["dataset"]) for r in got],
                         [("encode_shared", "shared", "cifar10"), ("infer", "zero_shot", "cifar10_1_v6"),
                          ("prepare", "linear_probe", "cifar10"), ("prepare", "tip_adapter", "cifar10")])
        lp_row = got[2]
        self.assertEqual(lp_row["n_measurements"], "3")
        self.assertAlmostEqual(float(lp_row["mean_seconds"]), 0.2, places=6)
        self.assertAlmostEqual(float(lp_row["std_seconds"]), statistics.stdev((0.1, 0.2, 0.3)), places=6)  # ddof=1
        self.assertEqual(lp_row["mean_ms"], "200.000")
        self.assertEqual(got[0]["std_seconds"], "0.000000")  # một phép đo: độ lệch chuẩn 0, không lỗi
        self.assertEqual(got[0]["device"], "cuda")

    def test_unknown_run_id_raises(self) -> None:
        fields = ["feature_task_id", "run_id", "phase", "repeat", "seconds", "peak_mem_mb", "device"]
        row = {"feature_task_id": "x__y", "run_id": "base__cifar10__default__mystery__k1__s1", "phase": "prepare", "repeat": 1, "seconds": 1, "peak_mem_mb": "", "device": "cpu"}
        with tempfile.TemporaryDirectory() as td:
            _write(Path(td) / "results" / lc.TIMING_FILE, fields, [row])
            with self.assertRaises(ValueError):
                lc.timing_summary(Path(td), Path(td) / "out.csv")


class TestSensitivity(unittest.TestCase):
    def test_aggregates_over_seeds(self) -> None:
        res_fields = ["run_id", "dataset", "label_level", "method", "k_shot", "best_hparams"]
        log_fields = ["C", "val_top1", "val_mpca", "n_iter", "converged"]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs = []
            for seed, (v01, v1, conv, best) in enumerate([(50.0, 60.0, True, 1.0), (70.0, 60.0, False, 0.1)], 1):
                rid = f"base__cifar10__default__linear_probe__k4__s{seed}"
                runs.append({"run_id": rid, "dataset": "cifar10", "label_level": "default", "method": "linear_probe", "k_shot": 4, "best_hparams": f'{{"C": {best}}}'})
                _write(root / "results" / "tuning" / f"{rid}_log.csv", log_fields, [
                    {"C": 0.1, "val_top1": v01, "val_mpca": v01, "n_iter": 4, "converged": True},
                    {"C": 1.0, "val_top1": v1, "val_mpca": v1, "n_iter": 8 + seed, "converged": conv}])
            runs.append({"run_id": "base__cifar10__default__tip_adapter__k4__s1", "dataset": "cifar10", "label_level": "default", "method": "tip_adapter", "k_shot": 4, "best_hparams": "{}"})
            _write(root / "results" / "results.csv", res_fields, runs)
            rows = _read(lc.c_sensitivity(root, root / "sens.csv"))
        self.assertEqual(len(rows), 2)  # chỉ Linear Probe; Tip-Adapter bị bỏ qua
        r01, r1 = rows
        self.assertEqual((r01["C"], r01["n_seeds"], r01["val_top1_mean"], r01["chosen_count"]), ("0.1", "2", "60.0000", "1"))
        self.assertAlmostEqual(float(r01["val_top1_std"]), statistics.stdev((50.0, 70.0)), places=4)
        self.assertEqual((r1["C"], r1["chosen_count"], r1["all_converged"], r1["max_n_iter"], r1["mean_n_iter"]), ("1", "1", "False", "10", "9.50"))


class TestComparePredictions(unittest.TestCase):
    def test_counts_mismatch_and_prob_diff(self) -> None:
        fields = ["image_id", "y_true", "y_pred", "top1_prob"]
        a = [{"image_id": f"i{i}", "y_true": "a" if i < 2 else "b", "y_pred": p, "top1_prob": 0.5} for i, p in enumerate(["a", "b", "b", "b"])]
        b = [dict(r) for r in a]
        b[3]["y_pred"] = "a"
        b[1]["top1_prob"] = 0.75
        with tempfile.TemporaryDirectory() as td:
            _write(Path(td) / "a.csv", fields, a)
            _write(Path(td) / "b.csv", fields, b)
            got = lc.compare_predictions(Path(td) / "a.csv", Path(td) / "b.csv")
            self.assertEqual((got["n"], got["match"]), (4, 3))
            self.assertAlmostEqual(got["prob_diff"], 0.25)
            self.assertAlmostEqual(got["official"]["top1_acc"], 75.0)
            self.assertAlmostEqual(got["rerun"]["top1_acc"], 50.0)
            _write(Path(td) / "c.csv", fields, b[:3])
            with self.assertRaises(ValueError):  # tập image_id khác nhau
                lc.compare_predictions(Path(td) / "a.csv", Path(td) / "c.csv")


@unittest.skipUnless((REPO_ROOT / "results" / "error_analysis" / "timing_summary_rq4.csv").exists(), "chưa có bảng P7 đã nộp")
class TestSubmittedTablesAreReproducible(unittest.TestCase):
    """Bảng đã nộp phải đúng từng byte khi sinh lại từ results/; lệch nghĩa là nguồn đã đổi mà bảng chưa được sinh lại."""

    def _same(self, name: str, out: Path) -> None:
        self.assertEqual((REPO_ROOT / "results" / "error_analysis" / name).read_bytes().replace(b"\r\n", b"\n"),
                         out.read_bytes().replace(b"\r\n", b"\n"), f"{name} lệch so với nguồn results/; chạy: python src/lp_checks.py all")

    def test_timing_summary_and_figure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = lc.timing_summary(REPO_ROOT, Path(td) / "t.csv", Path(td) / "t.png")
            self._same("timing_summary_rq4.csv", out)
            self.assertGreater((Path(td) / "t.png").stat().st_size, 10_000)

    def test_c_sensitivity_and_figure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = lc.c_sensitivity(REPO_ROOT, Path(td) / "s.csv", Path(td) / "s.png")
            self._same("lp_c_sensitivity_val.csv", out)
            self.assertGreater((Path(td) / "s.png").stat().st_size, 10_000)


@unittest.skipUnless((REPO_ROOT / "features" / "cifar10" / "test.npz").exists(), "cần features/ (gitignore); bỏ qua khi không có")
class TestRerunOnRealFeatures(unittest.TestCase):
    def test_cifar10_rerun_matches_official(self) -> None:
        rid = "base__cifar10__default__linear_probe__k16__s1"
        with tempfile.TemporaryDirectory() as td:
            row = _read(lc.rerun_check_lp(REPO_ROOT, Path(td) / "r.csv", run_ids=(rid,)))[0]
        self.assertEqual(row["pred_mismatch_count"], "0")
        self.assertEqual(row["delta_top1_pp"], "0.000000")
        self.assertEqual(row["pred_match_rate_pct"], "100.0000")


if __name__ == "__main__":
    unittest.main(verbosity=2)
