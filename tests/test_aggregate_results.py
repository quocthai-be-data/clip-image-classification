"""Kiểm thử độc lập cho src/aggregate_results.py trên đủ 181 lượt chạy giả lập."""

from __future__ import annotations

import csv
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import aggregate_results
from aggregate_results import (
    load_ground_truth,
    load_named_prediction,
    read_csv_rows,
    run_aggregation,
    verify_runs,
    verify_t2_gap_pp,
    write_csv_rows,
)
from evaluate import compute_classification_metrics, compute_hierarchical_metrics
from zero_shot import save_predictions_csv

RESULT_FIELDS = ["run_id", "top1_acc", "mean_per_class_acc", "n_test"]
CHALLENGE_RESULT_FIELDS = RESULT_FIELDS + ["gap_pp"]
SPLITS_DIR = REPO_ROOT / "splits"
HIERARCHY_PATH = SPLITS_DIR / "fgvc_aircraft" / "aircraft_hierarchy.json"


def _write_pred(path: Path, image_ids: list[str], y_true: list[str], y_pred: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "y_true", "y_pred"])
        w.writeheader()
        for img_id, yt, yp in zip(image_ids, y_true, y_pred):
            w.writerow({"image_id": img_id, "y_true": yt, "y_pred": yp})


class TestAggregateResults(unittest.TestCase):
    """Fixture tổng hợp (4 ảnh giả mỗi run): chạy ở chế độ fixture, KHÔNG đối chiếu test chuẩn, không phải 181 run thật."""

    def _build_synthetic_workspace(self, tmp: Path) -> tuple[Path, Path, Path]:
        res_dir = tmp / "results"
        pred_dir = tmp / "predictions"
        res_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "results" / "manifest.csv", res_dir / "manifest.csv")
        shutil.copy2(REPO_ROOT / "results" / "challenge_manifest.csv", res_dir / "challenge_manifest.csv")

        hierarchy_path = REPO_ROOT / "splits" / "fgvc_aircraft" / "aircraft_hierarchy.json"
        h_data = json.loads(hierarchy_path.read_text(encoding="utf-8"))
        v2f = h_data["parent_map_name"]["variant_to_family"]
        f2m = h_data["parent_map_name"]["family_to_manufacturer"]
        variants = sorted(v2f.keys())[:4]  # 4 biến thể hợp lệ trong cây thật
        families = [v2f[v] for v in variants]
        manufs = [f2m[f] for f in families]

        manifest_rows = read_csv_rows(res_dir / "manifest.csv")
        challenge_rows = read_csv_rows(res_dir / "challenge_manifest.csv")

        # 4 mẫu/tập để kiểm tra tính tay dễ dàng (25%, 50%, 75%, 100%)
        img_ids = ["img_0", "img_1", "img_2", "img_3"]
        results_rows = []
        for row in manifest_rows:
            rid = row["run_id"]
            ds = row["dataset"]
            method = row["method"]
            k = int(row["k_shot"])
            seed = int(row["seed"])

            if ds == "fgvc_aircraft":
                yt = variants
                # 1 mẫu đúng cho zero_shot (25%), 3 mẫu đúng cho K=16 (75%), 2 mẫu đúng (50%) cho còn lại
                n_ok = 1 if method == "zero_shot" else (3 if k == 16 else 2)
                yp = [yt[i] if i < n_ok else variants[(i + 1) % 4] for i in range(4)]
            else:
                yt = ["c0", "c1", "c2", "c3"]
                if method == "zero_shot":
                    n_ok = 2  # 50%
                elif method == "linear_probe":
                    # K=1 -> [25%, 50%, 50%] (mean 41.67% -> gain âm), K=16 -> [75%, 100%, 75%] (mean 83.33%)
                    if k == 1:
                        n_ok = 1 if seed == 1 else 2
                    elif k == 4:
                        n_ok = 3
                    elif k == 16:
                        n_ok = 4 if seed == 2 else 3
                    else:
                        n_ok = 2
                else:  # tip_adapter: K=2 dương nhẹ (3/4/2 -> 75%), K=16 = 100%
                    n_ok = 3 if k >= 2 else 2
                    if k == 16:
                        n_ok = 4
                yp = [yt[i] if i < n_ok else yt[(i + 1) % 4] for i in range(4)]

            _write_pred(pred_dir / f"{rid}.csv", img_ids, yt, yp)
            m = compute_classification_metrics(yt, yp)
            results_rows.append({
                "run_id": rid,
                "top1_acc": f"{m['top1_acc']:.6f}",
                "mean_per_class_acc": f"{m['mean_per_class_acc']:.6f}",
                "n_test": len(img_ids),
            })

        base_top1 = {r["run_id"]: float(r["top1_acc"]) for r in results_rows}
        challenge_results_rows = []
        for row in challenge_rows:
            rid = row["run_id"]
            cid = row["challenge_id"]
            lvl = row["label_level"]
            method = row["method"]
            k = int(row["k_shot"])

            if cid == "T2":
                yt = ["c0", "c1", "c2", "c3"]
                # OOD tụt còn 1 mẫu đúng (25%) với LP, 2 mẫu đúng (50%) với ZS/Tip
                n_ok = 1 if method == "linear_probe" else 2
                yp = [yt[i] if i < n_ok else yt[(i + 1) % 4] for i in range(4)]
            else:
                yt = families if lvl == "family" else manufs
                # Tất cả đúng mẫu 0..2, riêng mẫu 3 cố tình giữ khớp/lệch nhẹ để test consistency
                n_ok = 3 if k >= 4 else 2
                yp = [yt[i] if i < n_ok else yt[(i + 1) % len(yt)] for i in range(4)]

            _write_pred(pred_dir / f"{rid}.csv", img_ids, yt, yp)
            m = compute_classification_metrics(yt, yp)
            challenge_results_rows.append({
                "run_id": rid,
                "top1_acc": f"{m['top1_acc']:.6f}",
                "mean_per_class_acc": f"{m['mean_per_class_acc']:.6f}",
                "n_test": len(img_ids),
                "gap_pp": f"{base_top1[row['source_run_id']] - m['top1_acc']:.6f}" if cid == "T2" else "",
            })

        write_csv_rows(res_dir / "results.csv", RESULT_FIELDS, results_rows)
        write_csv_rows(res_dir / "challenge_results.csv", CHALLENGE_RESULT_FIELDS, challenge_results_rows)
        return res_dir, pred_dir, hierarchy_path

    def test_full_181_verification_and_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res_dir, pred_dir, hierarchy_path = self._build_synthetic_workspace(tmp)
            outputs = run_aggregation(
                results_dir=res_dir,
                predictions_dir=pred_dir,
                out_dir=res_dir,
                hierarchy_json=hierarchy_path,
                strict_existing=True,
                splits_dir=None,
            )

            summary = read_csv_rows(outputs["summary"])
            ch_summary = read_csv_rows(outputs["challenge_summary"])
            ood_gap = read_csv_rows(outputs["ood_gap"])
            t1_err = read_csv_rows(outputs["t1_errors"])
            t2_err = read_csv_rows(outputs["t2_errors"])
            hm = read_csv_rows(outputs["hierarchy_metrics"])

            self.assertEqual(len(summary), 44)
            self.assertEqual(len(ch_summary), 21)
            self.assertEqual(len(ood_gap), 19)
            self.assertEqual(len(hm), 19)
            self.assertEqual(len(t1_err), 8)
            self.assertEqual(len(t2_err), 3)

            # Kiểm tra tính tay CIFAR-10 LP K=1 (seeds: 25, 50, 50 -> mean 41.6667, std 14.4338, gain -8.3333)
            c10_lp_k1 = next(
                r for r in summary
                if r["dataset"] == "cifar10" and r["method"] == "linear_probe" and r["k_shot"] == "1"
            )
            self.assertAlmostEqual(float(c10_lp_k1["top1_mean"]), 41.6667, places=3)
            expected_std = math.sqrt(((25 - 41.6666667) ** 2 + 2 * (50 - 41.6666667) ** 2) / 2)
            self.assertAlmostEqual(float(c10_lp_k1["top1_std"]), expected_std, places=3)
            self.assertAlmostEqual(float(c10_lp_k1["gain_top1_pp"]), -8.3333, places=3)
            # K=4 đạt 75% > 50% (K=1 âm, K=2 hòa 50% nên min_k_positive_gain = 4)
            self.assertEqual(c10_lp_k1["min_k_positive_gain"], "4")

            # Kiểm tra OOD Gap tại LP K=16 s=1: ID=75%, OOD=25% -> Gap = +50.0 pp
            lp16_s1 = next(
                r for r in ood_gap
                if r["method"] == "linear_probe" and r["k_shot"] == "16" and r["seed"] == "1"
            )
            self.assertAlmostEqual(float(lp16_s1["gap_top1_pp"]), 50.0, places=4)

            # Kiểm tra T1 transitions cho CIFAR-10 LP (K=1: 1/4 đúng -> K=16: 3/4 đúng => 2 wrong->right)
            c10_t1 = next(r for r in t1_err if r["dataset"] == "cifar10" and r["method"] == "linear_probe")
            self.assertEqual(int(c10_t1["wrong_to_right_count"]), 2)
            self.assertEqual(int(c10_t1["right_to_wrong_count"]), 0)
            self.assertEqual(int(c10_t1["wrong_to_wrong_count"]), 1)

    def test_tampered_results_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res_dir, pred_dir, hierarchy_path = self._build_synthetic_workspace(tmp)
            rows = read_csv_rows(res_dir / "results.csv")
            rows[0]["top1_acc"] = "99.900000"
            write_csv_rows(res_dir / "results.csv", RESULT_FIELDS, rows)

            with self.assertRaises(ValueError):
                run_aggregation(
                    results_dir=res_dir,
                    predictions_dir=pred_dir,
                    out_dir=res_dir,
                    hierarchy_json=hierarchy_path,
                    strict_existing=True,
                    splits_dir=None,
                )


    # ---- F3: --strict chặt ----
    def _strict_error(self, mutate, results_name="results.csv", fields=RESULT_FIELDS) -> str:
        """Dựng workspace hợp lệ, sửa bảng kết quả bằng mutate(rows), chạy strict; trả thông điệp ValueError."""
        with tempfile.TemporaryDirectory() as td:
            res_dir, pred_dir, hierarchy_path = self._build_synthetic_workspace(Path(td))
            rows = read_csv_rows(res_dir / results_name)
            rows = mutate(rows)
            write_csv_rows(res_dir / results_name, fields, rows)
            with self.assertRaises(ValueError) as ctx:
                run_aggregation(res_dir, pred_dir, res_dir, hierarchy_path, strict_existing=True, splits_dir=None)
            return str(ctx.exception)

    def test_strict_missing_run_raises(self) -> None:
        self.assertIn("Thiếu 1/124", self._strict_error(lambda rows: rows[1:]))

    def test_strict_unrelated_only_table_raises(self) -> None:
        msg = self._strict_error(lambda rows: [{**rows[0], "run_id": "unrelated"}])
        self.assertIn("Thiếu 124/124", msg)

    def test_strict_extra_run_raises(self) -> None:
        msg = self._strict_error(lambda rows: rows + [{**rows[0], "run_id": "unrelated"}])
        self.assertIn("Thừa 1", msg)

    def test_strict_empty_or_absent_metric_raises(self) -> None:
        def blank(rows):
            rows[0]["top1_acc"] = ""
            return rows
        self.assertIn("rỗng hoặc thiếu", self._strict_error(blank))

    def test_strict_nan_and_inf_raise(self) -> None:
        for bad in ("nan", "NaN", "inf", "-inf"):
            def poison(rows, bad=bad):
                rows[0]["mean_per_class_acc"] = bad
                return rows
            self.assertIn("không hữu hạn", self._strict_error(poison), bad)

    def test_strict_missing_sample_count_column_raises(self) -> None:
        def drop_col(rows):
            return [{k: v for k, v in r.items() if k != "n_test"} for r in rows]
        self.assertIn("thiếu cột số mẫu", self._strict_error(drop_col, fields=["run_id", "top1_acc", "mean_per_class_acc"]))

    def test_strict_sample_count_mismatch_raises(self) -> None:
        def wrong(rows):
            rows[0]["n_test"] = "5"
            return rows
        self.assertIn("Số mẫu không khớp", self._strict_error(wrong))

    def test_strict_t2_gap_must_be_finite(self) -> None:
        def poison(rows):
            t2 = next(r for r in rows if r["run_id"].startswith("t2__"))
            t2["gap_pp"] = ""
            return rows
        msg = self._strict_error(poison, "challenge_results.csv", CHALLENGE_RESULT_FIELDS)
        self.assertIn("gap_pp", msg)

    # ---- F3 (đợt 2): gap_pp của T2 phải khớp Acc_ID - Acc_OOD tính lại ----
    ZS_T2 = "t2__cifar10_1_v6__default__zero_shot__k0__s0"

    def test_strict_t2_gap_finite_but_wrong_raises(self) -> None:
        """Tái hiện review: gap_pp của run Zero-shot T2 đổi từ 0 thành 999, predictions giữ nguyên."""
        def tamper(rows):
            row = next(r for r in rows if r["run_id"] == self.ZS_T2)
            self.assertAlmostEqual(float(row["gap_pp"]), 0.0)  # fixture: ID 50% và OOD 50%
            row["gap_pp"] = "999"
            return rows
        msg = self._strict_error(tamper, "challenge_results.csv", CHALLENGE_RESULT_FIELDS)
        self.assertIn("gap_pp", msg)
        self.assertIn(self.ZS_T2, msg)

    def test_every_t2_gap_is_reconciled_not_only_the_first(self) -> None:
        for victim in ("t2__cifar10_1_v6__default__linear_probe__k16__s1", "t2__cifar10_1_v6__default__tip_adapter__k4__s2"):
            def tamper(rows, victim=victim):
                next(r for r in rows if r["run_id"] == victim)["gap_pp"] = "-7.5"
                return rows
            self.assertIn(victim, self._strict_error(tamper, "challenge_results.csv", CHALLENGE_RESULT_FIELDS))

    def test_valid_fixture_gaps_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res_dir, pred_dir, hierarchy_path = self._build_synthetic_workspace(Path(td))
            run_aggregation(res_dir, pred_dir, res_dir, hierarchy_path, strict_existing=True, splits_dir=None)

    def test_non_strict_wrong_gap_raises_and_blank_gap_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res_dir, pred_dir, hierarchy_path = self._build_synthetic_workspace(Path(td))
            rows = read_csv_rows(res_dir / "challenge_results.csv")
            next(r for r in rows if r["run_id"] == self.ZS_T2)["gap_pp"] = ""
            write_csv_rows(res_dir / "challenge_results.csv", CHALLENGE_RESULT_FIELDS, rows)
            run_aggregation(res_dir, pred_dir, res_dir, hierarchy_path, strict_existing=False, splits_dir=None)
            next(r for r in rows if r["run_id"] == self.ZS_T2)["gap_pp"] = "999"
            write_csv_rows(res_dir / "challenge_results.csv", CHALLENGE_RESULT_FIELDS, rows)
            with self.assertRaisesRegex(ValueError, "gap_pp"):
                run_aggregation(res_dir, pred_dir, res_dir, hierarchy_path, strict_existing=False, splits_dir=None)

    def test_cli_exits_nonzero_on_wrong_gap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res_dir, pred_dir, _ = self._build_synthetic_workspace(Path(td))
            rows = read_csv_rows(res_dir / "challenge_results.csv")
            next(r for r in rows if r["run_id"] == self.ZS_T2)["gap_pp"] = "999"
            write_csv_rows(res_dir / "challenge_results.csv", CHALLENGE_RESULT_FIELDS, rows)
            argv = ["aggregate_results.py", "--results-dir", str(res_dir), "--predictions-dir", str(pred_dir),
                    "--hierarchy-json", str(HIERARCHY_PATH), "--strict-existing", "--fixture-mode"]
            old = sys.argv
            sys.argv = argv
            try:
                with self.assertRaises(SystemExit) as ctx:
                    aggregate_results.main()
            finally:
                sys.argv = old
            self.assertNotEqual(ctx.exception.code, 0)
            self.assertIn("gap_pp", str(ctx.exception.code))

    def _gap_check(self, table_gap: str, id_acc: float, ood_acc: float, tol: float = 1e-4, src_id: str = "src") -> int:
        base = {"src": {"top1_acc": id_acc}}
        chal = {"t2": {"challenge_id": "T2", "source_run_id": src_id, "top1_acc": ood_acc}}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "challenge_results.csv"
            write_csv_rows(path, ["run_id", "gap_pp"], [{"run_id": "t2", "gap_pp": table_gap}])
            return verify_t2_gap_pp(chal, base, path, tol=tol)

    def test_gap_reconciliation_positive_negative_and_zero(self) -> None:
        self.assertEqual(self._gap_check("10", 80.0, 70.0), 1)      # ID cao hơn OOD
        self.assertEqual(self._gap_check("-10", 70.0, 80.0), 1)     # gap âm hợp lệ: OOD cao hơn ID
        self.assertEqual(self._gap_check("0", 55.5, 55.5), 1)
        with self.assertRaisesRegex(ValueError, "gap_pp"):
            self._gap_check("10", 70.0, 80.0)                        # sai dấu

    def test_gap_tolerance_boundary(self) -> None:
        self.assertEqual(self._gap_check("10.00005", 80.0, 70.0), 1)             # lệch 5e-5, dưới ngưỡng mặc định 1e-4
        with self.assertRaises(ValueError):
            self._gap_check("10.0002", 80.0, 70.0)                               # lệch 2e-4 > 1e-4
        self.assertEqual(self._gap_check("10.25", 80.0, 70.0, tol=0.25), 1)      # đúng biên: lệch = tol thì nhận
        with self.assertRaises(ValueError):
            self._gap_check("10.5", 80.0, 70.0, tol=0.25)                        # vượt biên

    def test_gap_reconciliation_rejects_unknown_source_and_non_finite(self) -> None:
        with self.assertRaisesRegex(ValueError, "source_run_id"):
            self._gap_check("10", 80.0, 70.0, src_id="missing_source")
        for bad in ("nan", "inf"):
            with self.assertRaisesRegex(ValueError, "hữu hạn"):
                self._gap_check(bad, 80.0, 70.0)

    def test_non_strict_rejects_nan_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res_dir, pred_dir, hierarchy_path = self._build_synthetic_workspace(Path(td))
            rows = read_csv_rows(res_dir / "results.csv")
            rows[0]["top1_acc"] = "nan"
            write_csv_rows(res_dir / "results.csv", RESULT_FIELDS, rows)
            with self.assertRaises(ValueError):
                run_aggregation(res_dir, pred_dir, res_dir, hierarchy_path, strict_existing=False, splits_dir=None)

    def test_cli_exits_nonzero_on_strict_violation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res_dir, pred_dir, _ = self._build_synthetic_workspace(Path(td))
            rows = read_csv_rows(res_dir / "results.csv")[1:]
            write_csv_rows(res_dir / "results.csv", RESULT_FIELDS, rows)
            argv = ["aggregate_results.py", "--results-dir", str(res_dir), "--predictions-dir", str(pred_dir),
                    "--hierarchy-json", str(HIERARCHY_PATH), "--strict-existing", "--fixture-mode"]
            old = sys.argv
            sys.argv = argv
            try:
                with self.assertRaises(SystemExit) as ctx:
                    aggregate_results.main()
            finally:
                sys.argv = old
            self.assertNotEqual(ctx.exception.code, 0)


class TestT3LabelFormats(unittest.TestCase):
    """F1: reader T3 nhận tên và ID; chuỗi writer -> reader -> compute_hierarchical_metrics cho cả hai."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.h = json.loads(HIERARCHY_PATH.read_text(encoding="utf-8"))
        v2f = cls.h["parent_map_name"]["variant_to_family"]
        f2m = cls.h["parent_map_name"]["family_to_manufacturer"]
        cls.v2f, cls.f2m = v2f, f2m
        by_fam: dict[str, list[str]] = {}
        for v, f in v2f.items():
            by_fam.setdefault(f, []).append(v)
        fam = next(f for f, vs in by_fam.items() if len(vs) >= 2)
        va, vb = sorted(by_fam[fam])[:2]  # cùng họ, cùng hãng
        other = next(v for v in sorted(v2f) if f2m[v2f[v]] != f2m[fam])  # khác hãng
        # mẫu 0: đúng cả 3 tầng; mẫu 1: sai variant (vb->va) nhưng đúng cha; mẫu 2: variant dự đoán thuộc hãng khác
        # trong khi họ và hãng dự đoán vẫn là cha của nhãn thật: vi phạm cây
        cls.image_ids = ["i0", "i1", "i2"]
        cls.true_v = [va, vb, va]
        cls.pred_v = [va, va, other]

    def _paths(self, variant_names_true, variant_names_pred):
        v2f, f2m = self.v2f, self.f2m
        tf = [v2f[v] for v in variant_names_true]
        tm = [f2m[f] for f in tf]
        pf = tf[:]  # họ và hãng dự đoán đều đúng ở cả ba mẫu
        pm = tm[:]
        return {
            "variant": (variant_names_true, variant_names_pred),
            "family": (tf, pf),
            "manufacturer": (tm, pm),
        }

    def _write(self, path: Path, level: str, true_names, pred_names, fmt: str) -> None:
        """names3/ids3: CSV ba cột cũ tự viết; ten_col_*: ghi bằng zero_shot.save_predictions_csv thật."""
        classes = self.h["levels"][level]["classes"]
        ti = [classes.index(t) for t in true_names]
        pi = [classes.index(p) for p in pred_names]
        if fmt == "ten_col_noname":  # writer thật không có classnames: cột tên rỗng, chỉ còn ID
            zeros = [0.0] * len(ti)
            save_predictions_csv(path, self.image_ids, ti, pi, zeros, zeros, classnames=None, label_format="id")
            return
        if fmt.startswith("ten_col_"):
            zeros = [0.0] * len(ti)
            save_predictions_csv(path, self.image_ids, ti, pi, zeros, zeros, classnames=classes,
                                 label_format=fmt.removeprefix("ten_col_"), require_classnames=True)
            return
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, ["image_id", "y_true", "y_pred"])
            w.writeheader()
            for iid, t, p, a, b in zip(self.image_ids, true_names, pred_names, ti, pi):
                w.writerow({"image_id": iid, "y_true": t if fmt == "names3" else a,
                            "y_pred": p if fmt == "names3" else b})

    def _run(self, fmt: str) -> dict:
        with tempfile.TemporaryDirectory() as td:
            out = {}
            for level, (t, p) in self._paths(self.true_v, self.pred_v).items():
                path = Path(td) / f"{level}.csv"
                self._write(path, level, t, p, fmt)
                out[level] = load_named_prediction(path, level, self.h)
            (iv, tv, pv), (i_f, tf, pf), (im, tm, pm) = out["variant"], out["family"], out["manufacturer"]
            return compute_hierarchical_metrics(iv, tv, pv, i_f, tf, pf, im, tm, pm, self.v2f, self.f2m)

    def test_names_and_ids_give_identical_t3_metrics(self) -> None:
        results = {fmt: self._run(fmt) for fmt in ("names3", "ids3", "ten_col_id", "ten_col_name", "ten_col_noname")}
        for fmt, hm in results.items():
            self.assertAlmostEqual(hm["exact_path_acc"], 100 / 3, places=6, msg=fmt)        # chỉ mẫu 0 đúng cả 3 tầng
            self.assertAlmostEqual(hm["consistency_rate"], 200 / 3, places=6, msg=fmt)      # mẫu 2 vi phạm cây
            eb = hm["error_breakdown"]
            self.assertEqual(eb["wrong_variant_right_parent_count"], 2, fmt)                # mẫu 1 và 2
            self.assertEqual(eb["wrong_parent_count"], 0, fmt)
            self.assertEqual(eb["hierarchy_violation_count"], 1, fmt)
        self.assertEqual(len({json.dumps(r, sort_keys=True) for r in results.values()}), 1)

    def test_real_writer_without_classnames_falls_back_to_ids(self) -> None:
        classes = self.h["levels"]["variant"]["classes"]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "v.csv"
            save_predictions_csv(path, ["i0", "i1"], [3, 4], [3, 7], [0.0, 0.0], [0.0, 0.0], classnames=None)
            _, t, p = load_named_prediction(path, "variant", self.h)
            self.assertEqual((t, p), ([classes[3], classes[4]], [classes[3], classes[7]]))

    def test_hierarchy_class_order_matches_ids_in_splits(self) -> None:
        """classes[idx] chỉ đúng nếu thứ tự trong hierarchy trùng ID mà encode/labels_all.csv dùng."""
        d = REPO_ROOT / "splits" / "fgvc_aircraft"
        for level in ("manufacturer", "family", "variant"):
            names = json.loads((d / f"classnames_{level}.json").read_text(encoding="utf-8"))["classes"]
            self.assertEqual(self.h["levels"][level]["classes"], names, level)
        hier = {lv: self.h["levels"][lv]["classes"] for lv in ("manufacturer", "family", "variant")}
        with (d / "labels_all.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                for lv in hier:
                    self.assertEqual(hier[lv][int(row[f"{lv}_id"])], row[f"{lv}_name"], (row["image_id"], lv))

    def test_empty_name_columns_fall_back_to_ids(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "v.csv"
            classes = self.h["levels"]["variant"]["classes"]
            with path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, ["image_id", "y_true", "y_pred", "true_class_name", "pred_class_name"])
                w.writeheader()
                w.writerow({"image_id": "i0", "y_true": 0, "y_pred": 1, "true_class_name": "", "pred_class_name": ""})
            _, t, p = load_named_prediction(path, "variant", self.h)
            self.assertEqual((t, p), ([classes[0]], [classes[1]]))

    def test_id_out_of_range_and_unknown_label_raise(self) -> None:
        n = len(self.h["levels"]["manufacturer"]["classes"])
        with tempfile.TemporaryDirectory() as td:
            for body, expect in (("i0,0,%d\n" % n, "ngoài miền"), ("i0,0,not_a_class\n", "không phải tên lớp")):
                path = Path(td) / "m.csv"
                path.write_text("image_id,y_true,y_pred\n" + body, encoding="utf-8")
                with self.assertRaises(ValueError) as ctx:
                    load_named_prediction(path, "manufacturer", self.h)
                self.assertIn(expect, str(ctx.exception))


class TestGroundTruthVerification(unittest.TestCase):
    """F4: predictions phải khớp split test chuẩn (image_id, y_true, miền nhãn), không chỉ tự nhất quán."""

    KEYS = (("cifar10", "default"), ("cifar10_1_v6", "default"), ("flowers102", "default"), ("fgvc_aircraft", "family"))

    @classmethod
    def setUpClass(cls) -> None:
        cls.gt = {k: load_ground_truth(SPLITS_DIR, *k) for k in cls.KEYS}

    def _verify(self, key, ids, y_true, y_pred):
        row = {"run_id": "r", "dataset": key[0], "label_level": key[1], "k_shot": "1", "seed": "1"}
        with tempfile.TemporaryDirectory() as td:
            _write_pred(Path(td) / "r.csv", ids, y_true, y_pred)
            return verify_runs([row], Path(td), splits_dir=SPLITS_DIR)["r"]

    def _perfect(self, key, as_names=False):
        gt = self.gt[key]
        ids = sorted(gt.test_labels)
        id_to_name = {v: k for k, v in gt.name_to_id.items()}
        lab = [id_to_name[gt.test_labels[i]] if as_names else str(gt.test_labels[i]) for i in ids]
        return ids, lab

    def test_exact_test_set_passes_with_ids_and_names(self) -> None:
        for key in self.KEYS:
            for as_names in (False, True):
                ids, lab = self._perfect(key, as_names)
                out = self._verify(key, ids, lab, lab)
                self.assertEqual(out["num_samples"], len(self.gt[key].test_labels), (key, as_names))
                self.assertAlmostEqual(out["top1_acc"], 100.0)

    def test_test_sizes_match_split_files(self) -> None:
        self.assertEqual(len(self.gt[("cifar10", "default")].test_labels), 10000)
        self.assertEqual(len(self.gt[("cifar10_1_v6", "default")].test_labels), 2000)
        self.assertEqual(len(self.gt[("flowers102", "default")].test_labels), 2463)
        self.assertEqual(len(self.gt[("fgvc_aircraft", "family")].test_labels), 3333)

    def test_fabricated_single_row_is_rejected(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            self._verify(("cifar10", "default"), ["fabricated_id"], ["0"], ["0"])
        self.assertIn("khác test chuẩn", str(ctx.exception))

    def test_missing_extra_and_duplicate_images_are_rejected(self) -> None:
        key = ("cifar10", "default")
        ids, lab = self._perfect(key)
        with self.assertRaisesRegex(ValueError, "thiếu 1, thừa 0"):
            self._verify(key, ids[1:], lab[1:], lab[1:])
        with self.assertRaisesRegex(ValueError, "thiếu 0, thừa 1"):
            self._verify(key, ids + ["extra_img"], lab + ["0"], lab + ["0"])
        with self.assertRaisesRegex(ValueError, "trùng"):
            self._verify(key, ids + ids[:1], lab + lab[:1], lab + lab[:1])

    def test_wrong_ground_truth_is_rejected(self) -> None:
        key = ("cifar10", "default")
        ids, lab = self._perfect(key)
        bad = lab[:]
        bad[0] = str((int(bad[0]) + 1) % 10)
        with self.assertRaisesRegex(ValueError, "sai nhãn chuẩn ở 1/10000"):
            self._verify(key, ids, bad, lab)

    def test_out_of_domain_labels_are_rejected(self) -> None:
        key = ("cifar10", "default")
        ids, lab = self._perfect(key)
        for bad_pred in ("10", "not_a_class"):
            pred = lab[:]
            pred[0] = bad_pred
            with self.assertRaisesRegex(ValueError, "ngoài miền"):
                self._verify(key, ids, lab, pred)

    def test_wrong_level_labels_are_rejected(self) -> None:
        key = ("fgvc_aircraft", "family")
        ids, _ = self._perfect(key)
        variant_names = load_ground_truth(SPLITS_DIR, "fgvc_aircraft", "variant")
        v_lab = [{v: k for k, v in variant_names.name_to_id.items()}[variant_names.test_labels[i]] for i in ids]
        with self.assertRaisesRegex(ValueError, "ngoài miền"):
            self._verify(key, ids, v_lab, v_lab)

    def test_unknown_dataset_and_level_raise(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_ground_truth(SPLITS_DIR, "no_such_dataset", "default")
        with self.assertRaises(ValueError):
            load_ground_truth(SPLITS_DIR, "fgvc_aircraft", "default")

    def test_library_callers_must_choose_splits_dir_explicitly(self) -> None:
        """Không có mặc định: gọi thiếu splits_dir là TypeError, không im lặng bỏ qua đối chiếu test chuẩn."""
        with self.assertRaises(TypeError):
            run_aggregation(Path("results"), Path("predictions"))
        with self.assertRaises(TypeError):
            verify_runs([], Path("predictions"))

    def test_cli_default_predictions_dir_is_inside_results_dir(self) -> None:
        """run.py ghi vào <results-dir>/predictions; CLI không có --predictions-dir phải đọc đúng chỗ đó."""
        with tempfile.TemporaryDirectory() as td:
            res_dir, pred_dir, _ = TestAggregateResults()._build_synthetic_workspace(Path(td))
            shutil.move(str(pred_dir), str(res_dir / "predictions"))
            old = sys.argv
            sys.argv = ["aggregate_results.py", "--results-dir", str(res_dir), "--hierarchy-json", str(HIERARCHY_PATH),
                        "--strict-existing", "--fixture-mode"]
            try:
                aggregate_results.main()
            finally:
                sys.argv = old
            self.assertTrue((res_dir / "summary.csv").exists())

    def test_default_cli_mode_rejects_the_synthetic_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res_dir, pred_dir, _ = TestAggregateResults()._build_synthetic_workspace(Path(td))
            argv = ["aggregate_results.py", "--results-dir", str(res_dir), "--predictions-dir", str(pred_dir),
                    "--hierarchy-json", str(HIERARCHY_PATH), "--splits-dir", str(SPLITS_DIR)]
            old = sys.argv
            sys.argv = argv
            try:
                with self.assertRaises(SystemExit) as ctx:
                    aggregate_results.main()
            finally:
                sys.argv = old
            self.assertNotEqual(ctx.exception.code, 0)
            self.assertIn("test chuẩn", str(ctx.exception.code))


if __name__ == "__main__":
    unittest.main(verbosity=2)
