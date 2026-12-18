"""Unit tests cho src/check_manifest.py (Gate P6)."""

from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import check_manifest as cm  # noqa: E402


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _write_valid_prediction(path: Path, is_aircraft: bool = False) -> None:
    rows = [
        {
            "image_id": "img_0",
            "y_true": "737-200" if is_aircraft else "0",
            "y_pred": "737-200" if is_aircraft else "0",
            "true_class_id": "0",
            "pred_class_id": "0",
            "true_class_name": "737-200" if is_aircraft else "airplane",
            "pred_class_name": "737-200" if is_aircraft else "airplane",
            "top1_logit": "25.123456",
            "top1_prob": "0.950000",
            "correct": "1",
        },
        {
            "image_id": "img_1",
            "y_true": "A320" if is_aircraft else "1",
            "y_pred": "737-200" if is_aircraft else "0",
            "true_class_id": "1",
            "pred_class_id": "0",
            "true_class_name": "A320" if is_aircraft else "automobile",
            "pred_class_name": "737-200" if is_aircraft else "airplane",
            "top1_logit": "19.500000",
            "top1_prob": "0.600000",
            "correct": "0",
        },
    ]
    _write_csv(path, list(cm.PREDICTION_REQUIRED_COLUMNS), rows)


class TestCheckManifest(unittest.TestCase):
    def test_repo_manifests_default_pass_and_require_all_done_fail(self) -> None:
        report = cm.check_manifests(ROOT / "results", require_all_done=False)
        self.assertTrue(report["passed"], msg=f"Unexpected errors: {report['errors']}")
        self.assertEqual(report["summary"]["total_runs"], 181)
        self.assertEqual(report["summary"]["baseline_total"], 124)
        self.assertEqual(report["summary"]["baseline_coarse"], 62)
        self.assertEqual(report["summary"]["baseline_fine"], 62)
        self.assertEqual(report["summary"]["challenge_total"], 57)
        self.assertEqual(report["summary"]["challenge_t2"], 19)
        self.assertEqual(report["summary"]["challenge_t3"], 38)
        summary = report["summary"]
        # P6 chuyển dần todo -> done nên không cố định 181 todo; chỉ cấm run lỗi hoặc đang chạy dở
        self.assertEqual(summary["todo"] + summary["done"], 181)
        self.assertEqual(summary["failed"] + summary["running"], 0)

        with tempfile.TemporaryDirectory() as td:
            json_out = Path(td) / "report.json"
            rc_ok = cm.main(["--root", str(ROOT), "--json-out", str(json_out)])
            self.assertEqual(rc_ok, 0)
            self.assertTrue(json_out.is_file())
            parsed = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertTrue(parsed["passed"])

            rc_all_done = cm.main(["--root", str(ROOT), "--require-all-done"])
            if summary["done"] == 181:  # P6 hoàn tất: cổng --require-all-done phải đạt
                self.assertEqual(rc_all_done, 0)
            else:
                self.assertNotEqual(rc_all_done, 0)

    def _copy_manifests_to_temp(self, td: Path) -> Path:
        res_dir = td / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "results" / "manifest.csv", res_dir / "manifest.csv")
        shutil.copy2(ROOT / "results" / "challenge_manifest.csv", res_dir / "challenge_manifest.csv")
        return res_dir

    def test_detect_duplicate_run_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res_dir = self._copy_manifests_to_temp(Path(td))
            cols, rows = cm._read_csv_with_header(res_dir / "manifest.csv")
            rows[1]["run_id"] = rows[0]["run_id"]
            _write_csv(res_dir / "manifest.csv", cols, rows)

            report = cm.check_manifests(res_dir)
            self.assertFalse(report["passed"])
            codes = {e["code"] for e in report["errors"]}
            self.assertIn("DUPLICATE_RUN_ID", codes)

    def test_detect_broken_source_run_id_t2_and_t3(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res_dir = self._copy_manifests_to_temp(Path(td))
            cols, rows = cm._read_csv_with_header(res_dir / "challenge_manifest.csv")
            # Phá T2 source_run_id
            t2_idx = next(i for i, r in enumerate(rows) if r["challenge_id"] == "T2")
            rows[t2_idx]["source_run_id"] = "base__nonexistent__default__zero_shot__k0__s0"
            # Phá T3 source_run_id trỏ nhầm dataset
            t3_idx = next(i for i, r in enumerate(rows) if r["challenge_id"] == "T3")
            rows[t3_idx]["source_run_id"] = "base__cifar10__default__zero_shot__k0__s0"
            _write_csv(res_dir / "challenge_manifest.csv", cols, rows)

            report = cm.check_manifests(res_dir)
            self.assertFalse(report["passed"])
            codes = {e["code"] for e in report["errors"]}
            self.assertIn("BROKEN_SOURCE_RUN_ID", codes)
            self.assertIn("T3_SOURCE_DATASET_MISMATCH", codes)

    def test_detect_done_run_missing_results_or_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res_dir = self._copy_manifests_to_temp(Path(td))
            cols, rows = cm._read_csv_with_header(res_dir / "manifest.csv")
            rows[0]["status"] = "done"  # zero_shot
            rows[1]["status"] = "done"  # linear_probe k=1 s=1
            _write_csv(res_dir / "manifest.csv", cols, rows)

            # Thiếu hoàn toàn results.csv, predictions, configs, tuning
            report = cm.check_manifests(res_dir)
            self.assertFalse(report["passed"])
            codes = {e["code"] for e in report["errors"]}
            self.assertIn("MISSING_RESULTS_CSV", codes)
            self.assertIn("MISSING_RESULT_ROW", codes)
            self.assertIn("MISSING_PREDICTION_FILE", codes)
            self.assertIn("MISSING_CONFIG_FILE", codes)
            self.assertIn("MISSING_TUNING_FILE", codes)

            # Tạo results.csv chỉ có dòng 0, thiếu dòng 1; prediction dòng 0 chứa NaN
            _write_csv(
                res_dir / "results.csv",
                ["run_id", "top1_acc", "mean_per_class_acc", "num_samples"],
                [{"run_id": rows[0]["run_id"], "top1_acc": "50.0", "mean_per_class_acc": "50.0", "num_samples": "2"}],
            )
            _write_csv(
                res_dir / "predictions" / f"{rows[0]['run_id']}.csv",
                list(cm.PREDICTION_REQUIRED_COLUMNS),
                [
                    {
                        "image_id": "img_0",
                        "y_true": "0",
                        "y_pred": "0",
                        "true_class_id": "0",
                        "pred_class_id": "0",
                        "true_class_name": "airplane",
                        "pred_class_name": "airplane",
                        "top1_logit": "nan",
                        "top1_prob": "0.9",
                        "correct": "1",
                    }
                ],
            )
            report2 = cm.check_manifests(res_dir)
            self.assertFalse(report2["passed"])
            codes2 = {e["code"] for e in report2["errors"]}
            self.assertIn("PREDICTION_NON_FINITE", codes2)
            self.assertIn("MISSING_RESULT_ROW", codes2)

    def test_valid_complete_subset_passes_require_all_done(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res_dir = Path(td) / "results"
            base_rows = [
                {
                    "run_id": "base__cifar10__default__zero_shot__k0__s0",
                    "suite": "baseline",
                    "challenge_id": "T1",
                    "group": "coarse",
                    "dataset": "cifar10",
                    "label_level": "default",
                    "method": "zero_shot",
                    "k_shot": "0",
                    "seed": "0",
                    "source_run_id": "",
                    "status": "done",
                },
                {
                    "run_id": "base__cifar10__default__linear_probe__k1__s1",
                    "suite": "baseline",
                    "challenge_id": "T1",
                    "group": "coarse",
                    "dataset": "cifar10",
                    "label_level": "default",
                    "method": "linear_probe",
                    "k_shot": "1",
                    "seed": "1",
                    "source_run_id": "",
                    "status": "done",
                },
                {
                    "run_id": "base__fgvc_aircraft__variant__zero_shot__k0__s0",
                    "suite": "baseline",
                    "challenge_id": "T1",
                    "group": "fine",
                    "dataset": "fgvc_aircraft",
                    "label_level": "variant",
                    "method": "zero_shot",
                    "k_shot": "0",
                    "seed": "0",
                    "source_run_id": "",
                    "status": "done",
                },
            ]
            chal_rows = [
                {
                    "run_id": "t2__cifar10_1_v6__default__linear_probe__k1__s1",
                    "suite": "challenge_t2_ood",
                    "challenge_id": "T2",
                    "group": "ood",
                    "dataset": "cifar10_1_v6",
                    "label_level": "default",
                    "method": "linear_probe",
                    "k_shot": "1",
                    "seed": "1",
                    "source_run_id": "base__cifar10__default__linear_probe__k1__s1",
                    "status": "done",
                },
                {
                    "run_id": "t3__fgvc_aircraft__family__zero_shot__k0__s0",
                    "suite": "challenge_t3_hierarchy",
                    "challenge_id": "T3",
                    "group": "fine",
                    "dataset": "fgvc_aircraft",
                    "label_level": "family",
                    "method": "zero_shot",
                    "k_shot": "0",
                    "seed": "0",
                    "source_run_id": "base__fgvc_aircraft__variant__zero_shot__k0__s0",
                    "status": "done",
                },
            ]
            _write_csv(res_dir / "manifest.csv", list(cm.MANIFEST_REQUIRED_COLUMNS), base_rows)
            _write_csv(res_dir / "challenge_manifest.csv", list(cm.MANIFEST_REQUIRED_COLUMNS), chal_rows)

            _write_csv(
                res_dir / "results.csv",
                ["run_id", "top1_acc", "mean_per_class_acc", "num_samples"],
                [
                    {"run_id": r["run_id"], "top1_acc": "50.000000", "mean_per_class_acc": "50.000000", "num_samples": "2"}
                    for r in base_rows
                ],
            )
            _write_csv(
                res_dir / "challenge_results.csv",
                ["run_id", "top1_acc", "mean_per_class_acc", "num_samples", "gap_pp"],
                [
                    {
                        "run_id": chal_rows[0]["run_id"],
                        "top1_acc": "45.000000",
                        "mean_per_class_acc": "45.000000",
                        "num_samples": "2",
                        "gap_pp": "5.000000",
                    },
                    {
                        "run_id": chal_rows[1]["run_id"],
                        "top1_acc": "50.000000",
                        "mean_per_class_acc": "50.000000",
                        "num_samples": "2",
                        "gap_pp": "",
                    },
                ],
            )

            for r in base_rows + chal_rows:
                rid = r["run_id"]
                _write_valid_prediction(
                    res_dir / "predictions" / f"{rid}.csv",
                    is_aircraft=(r["dataset"] == "fgvc_aircraft"),
                )
                cfg_path = res_dir / "configs" / f"{rid}.json"
                cfg_path.parent.mkdir(parents=True, exist_ok=True)
                cfg_path.write_text(json.dumps({"run_id": rid}), encoding="utf-8")
                if int(r["k_shot"]) > 0:
                    t_path = res_dir / "tuning" / f"{rid}.json"
                    t_path.parent.mkdir(parents=True, exist_ok=True)
                    t_path.write_text(json.dumps({"run_id": rid, "best_C": 1.0}), encoding="utf-8")

            report = cm.check_manifests(
                res_dir,
                verify_outputs=True,
                require_all_done=True,
                enforce_standard_counts=False,
            )
            self.assertTrue(report["passed"], msg=f"Unexpected errors: {report['errors']}")
            self.assertEqual(report["summary"]["done"], 5)


if __name__ == "__main__":
    unittest.main()
