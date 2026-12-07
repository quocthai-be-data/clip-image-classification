"""
Bộ unit tests bắt buộc nghiệm thu P4 (CV-12 - Trần Đăng Khoa):
1. Kiểm thử tính tay 6 mẫu giả mất cân bằng lớp:
   - Top-1 Accuracy = 50.0%
   - Mean Per-class Accuracy = 37.5%
2. Kiểm thử tính tay 4 mẫu cây phân cấp giả (T3):
   - Exact-path Accuracy = 50.0%
   - Consistency Rate = 75.0%
   - Ancestor Accuracy & Level Accuracy khớp tính tay 100%
3. Tự động báo lỗi nếu thiếu / trùng / ghép sai image_id giữa 3 cấp nhãn.
4. Kiểm thử OOD Gap_pp, T1 chuyển trạng thái lỗi và kiểm định tensor float32 D=512 L2 <= 1e-4.

Chạy:
    python -m unittest discover -s tests -p "test_evaluate.py" -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate import (
    analyze_t1_transitions,
    compute_classification_metrics,
    compute_gain_pp,
    compute_hierarchical_metrics,
    compute_ood_gap_pp,
    summarize_across_seeds,
    validate_feature_array,
)


class TestEvaluateMetrics(unittest.TestCase):
    def test_hand_computed_6_imbalanced_samples(self) -> None:
        # Lớp A có 4 mẫu (đúng 3/4 = 75%), lớp B có 2 mẫu (đúng 0/2 = 0%)
        # Top-1 = 3/6 = 50.0%; Mean Per-class = (75% + 0%) / 2 = 37.5%
        image_ids = ["img1", "img2", "img3", "img4", "img5", "img6"]
        y_true = ["A", "A", "A", "A", "B", "B"]
        y_pred = ["A", "A", "A", "B", "A", "A"]

        res = compute_classification_metrics(y_true, y_pred, image_ids=image_ids)
        self.assertAlmostEqual(res["top1_acc"], 50.0, places=6)
        self.assertAlmostEqual(res["mean_per_class_acc"], 37.5, places=6)
        self.assertEqual(res["num_samples"], 6)

    def test_hand_computed_4_hierarchy_samples(self) -> None:
        # Cây giả: Boeing -> Boeing 737 -> (737-700, 737-800); Airbus -> A320 -> (A320, A321)
        v2f = {
            "737-700": "Boeing 737",
            "737-800": "Boeing 737",
            "A320": "A320",
            "A321": "A320",
        }
        f2m = {
            "Boeing 737": "Boeing",
            "A320": "Airbus",
        }
        ids = ["a1", "a2", "a3", "a4"]
        tv = ["737-700", "737-800", "A320", "A321"]
        tf = ["Boeing 737", "Boeing 737", "A320", "A320"]
        tm = ["Boeing", "Boeing", "Airbus", "Airbus"]

        # Mẫu a1: đúng cả 3 (Boeing, Boeing 737, 737-700) -> Exact=1, Consistent=1, AncF=1, AncM=1
        # Mẫu a2: đúng cả 3 (Boeing, Boeing 737, 737-800) -> Exact=1, Consistent=1, AncF=1, AncM=1
        # Mẫu a3: sai Variant (A321 thay A320) nhưng cùng họ A320/Airbus -> Exact=0, Consistent=1, AncF=1, AncM=1
        # Mẫu a4: mâu thuẫn cây (M=Boeing, F=Boeing 737, V=A321) -> Exact=0, Consistent=0, AncF=1, AncM=1
        pv = ["737-700", "737-800", "A321", "A321"]
        pf = ["Boeing 737", "Boeing 737", "A320", "Boeing 737"]
        pm = ["Boeing", "Boeing", "Airbus", "Boeing"]

        res = compute_hierarchical_metrics(
            ids, tv, pv, ids, tf, pf, ids, tm, pm, v2f, f2m
        )
        self.assertAlmostEqual(res["exact_path_acc"], 50.0, places=6)
        self.assertAlmostEqual(res["consistency_rate"], 75.0, places=6)
        self.assertAlmostEqual(res["level_acc_variant"], 75.0, places=6)
        self.assertAlmostEqual(res["level_acc_family"], 75.0, places=6)
        self.assertAlmostEqual(res["level_acc_manufacturer"], 75.0, places=6)
        self.assertAlmostEqual(res["ancestor_acc_family"], 100.0, places=6)
        self.assertAlmostEqual(res["ancestor_acc_manufacturer"], 100.0, places=6)
        self.assertEqual(res["error_breakdown"]["hierarchy_violation_count"], 1)
        self.assertEqual(res["error_breakdown"]["examples"]["hierarchy_violation"], ["a4"])

    def test_hierarchy_rejects_mismatched_or_duplicate_image_ids(self) -> None:
        v2f = {"737-700": "Boeing 737", "A320": "A320"}
        f2m = {"Boeing 737": "Boeing", "A320": "Airbus"}
        with self.assertRaises(ValueError):
            compute_hierarchical_metrics(
                ["a1", "a2"],
                ["737-700", "A320"],
                ["737-700", "A320"],
                ["a1", "a3"],  # sai image_id ở cấp Family
                ["Boeing 737", "A320"],
                ["Boeing 737", "A320"],
                ["a1", "a2"],
                ["Boeing", "Airbus"],
                ["Boeing", "Airbus"],
                v2f,
                f2m,
            )

        with self.assertRaises(ValueError):
            compute_classification_metrics(["A", "B"], ["A", "B"], image_ids=["dup", "dup"])

    def test_gain_ood_summary_and_t1_transitions(self) -> None:
        self.assertAlmostEqual(compute_gain_pp(72.5, 60.0), 12.5)
        self.assertAlmostEqual(compute_ood_gap_pp(88.0, 81.5), 6.5)

        summ = summarize_across_seeds([70.0, 72.0, 74.0])
        self.assertAlmostEqual(summ["mean"], 72.0)
        self.assertAlmostEqual(summ["std"], 2.0)

        trans = analyze_t1_transitions(
            ["i1", "i2", "i3", "i4"],
            [0, 0, 1, 1],
            [1, 0, 0, 1],  # i1 sai, i2 đúng, i3 sai, i4 đúng
            [0, 1, 0, 1],  # i1 đúng (w2r), i2 sai (r2w), i3 sai (w2w), i4 đúng
        )
        self.assertEqual(trans["counts"]["wrong_to_right"], 1)
        self.assertEqual(trans["counts"]["right_to_wrong"], 1)
        self.assertEqual(trans["counts"]["wrong_to_wrong"], 1)
        self.assertEqual(trans["examples"]["wrong_to_right"], ["i1"])

    def test_validate_feature_array(self) -> None:
        rng = np.random.default_rng(2026)
        raw = rng.normal(size=(8, 512)).astype(np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        normed = (raw / norms).astype(np.float32)

        rep = validate_feature_array(normed, expected_dim=512, l2_tolerance=1e-4)
        self.assertEqual(rep["num_samples"], 8)
        self.assertLessEqual(rep["max_l2_error"], 1e-4)

        with self.assertRaises(ValueError):
            validate_feature_array(normed.astype(np.float64))
        with self.assertRaises(ValueError):
            validate_feature_array(raw)  # chưa chuẩn hóa L2


if __name__ == "__main__":
    unittest.main()
