"""Unit test và kiểm thử hồi quy F1 cho src/zero_shot.py."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import zero_shot as zs


class TestZeroShot(unittest.TestCase):
    def test_validate_rejects_empty_and_non_unit_norm(self) -> None:
        with self.assertRaises(ValueError):
            zs._validate_l2_array(np.empty((0, 512), dtype=np.float32), expected_dim=512)
        with self.assertRaises(ValueError):
            zs._validate_l2_array(np.ones((2, 512), dtype=np.float32), expected_dim=512)
        with self.assertRaises(ValueError):
            bad = np.zeros((1, 512), dtype=np.float32)
            bad[0, 0] = np.nan
            zs._validate_l2_array(bad, expected_dim=512)

    def test_predict_zero_shot_and_tip_adapter_parity(self) -> None:
        rng = np.random.default_rng(42)
        W = rng.normal(size=(5, 512)).astype(np.float32)
        W /= np.linalg.norm(W, axis=1, keepdims=True)
        X = np.vstack([W[0], W[3], W[4]]).astype(np.float32)

        out = zs.predict_zero_shot(X, W, logit_scale=100.0, validate=True)
        self.assertEqual(out["y_pred"].tolist(), [0, 3, 4])
        self.assertTrue(np.allclose(out["top1_logit"], 100.0, atol=1e-3))
        self.assertTrue(np.allclose(np.sum(out["probs"], axis=1), 1.0, atol=1e-5))

        try:
            from tip_adapter import zero_shot_logits as tip_zs_logits

            diff = float(np.max(np.abs(out["logits"] - tip_zs_logits(X, W, logit_scale=100.0))))
            self.assertLessEqual(diff, 1e-6)
        except ImportError:
            pass

    def test_f1_t3_writer_reader_hierarchy_regression(self) -> None:
        """Kiểm thử hồi quy F1: ghi CSV 3 tầng Aircraft bằng zero_shot.py rồi đọc chấm T3."""
        v_names = ["737-200", "737-300", "A320"]
        f_names = ["Boeing 737", "A320"]
        m_names = ["Boeing", "Airbus"]
        v2f = {"737-200": "Boeing 737", "737-300": "Boeing 737", "A320": "A320"}
        f2m = {"Boeing 737": "Boeing", "A320": "Airbus"}

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            p_v, p_f, p_m = td_path / "v.csv", td_path / "f.csv", td_path / "m.csv"
            fmt = zs.resolve_effective_label_format("fgvc_aircraft", "auto")
            self.assertEqual(fmt, "name")

            zs.save_predictions_csv(
                p_v,
                ["img0", "img1", "img2", "img3"],
                [0, 1, 0, 2],
                [0, 0, 2, 2],
                [90.0, 80.0, 75.0, 88.0],
                [0.9, 0.8, 0.75, 0.88],
                classnames=v_names,
                label_format=fmt,
                require_classnames=True,
            )
            zs.save_predictions_csv(
                p_f,
                ["img0", "img1", "img2", "img3"],
                [0, 0, 0, 1],
                [0, 0, 1, 0],
                [91.0, 85.0, 78.0, 65.0],
                [0.91, 0.85, 0.78, 0.65],
                classnames=f_names,
                label_format=fmt,
                require_classnames=True,
            )
            zs.save_predictions_csv(
                p_m,
                ["img0", "img1", "img2", "img3"],
                [0, 0, 0, 1],
                [0, 0, 1, 1],
                [95.0, 92.0, 80.0, 90.0],
                [0.95, 0.92, 0.80, 0.90],
                classnames=m_names,
                label_format=fmt,
                require_classnames=True,
            )

            with p_v.open("r", encoding="utf-8") as f:
                rows_v = list(csv.DictReader(f))
            self.assertEqual(tuple(rows_v[0].keys()), zs.PREDICTION_CSV_FIELDS)
            self.assertEqual(rows_v[0]["y_true"], "737-200")
            self.assertEqual(rows_v[0]["true_class_id"], "0")
            self.assertEqual(rows_v[0]["true_class_name"], "737-200")

            try:
                from evaluate import compute_hierarchical_metrics, load_prediction_csv

                ids_v, yt_v, yp_v = load_prediction_csv(p_v)
                ids_f, yt_f, yp_f = load_prediction_csv(p_f)
                ids_m, yt_m, yp_m = load_prediction_csv(p_m)
                h = compute_hierarchical_metrics(
                    image_ids_variant=ids_v,
                    y_true_variant=yt_v,
                    y_pred_variant=yp_v,
                    image_ids_family=ids_f,
                    y_true_family=yt_f,
                    y_pred_family=yp_f,
                    image_ids_manufacturer=ids_m,
                    y_true_manufacturer=yt_m,
                    y_pred_manufacturer=yp_m,
                    variant_to_family=v2f,
                    family_to_manufacturer=f2m,
                )
                self.assertAlmostEqual(h["exact_path_acc"], 25.0, places=4)
                self.assertAlmostEqual(h["consistency_rate"], 75.0, places=4)
                self.assertAlmostEqual(h["ancestor_acc_family"], 75.0, places=4)
                self.assertAlmostEqual(h["ancestor_acc_manufacturer"], 75.0, places=4)
            except ImportError:
                pass

    def test_require_classnames_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                zs.save_predictions_csv(
                    Path(td) / "bad.csv",
                    ["img0"],
                    [0],
                    [0],
                    [10.0],
                    [0.9],
                    classnames=None,
                    label_format="name",
                    require_classnames=True,
                )


if __name__ == "__main__":
    unittest.main()
