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

import csv
import json
import subprocess
import sys
import tempfile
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
    load_aircraft_hierarchy_maps,
    load_prediction_csv,
    summarize_across_seeds,
    validate_feature_array,
    validate_feature_npz,
    validate_features_dir,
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

    def test_validate_features_dir_accepts_npy_and_aircraft_npz(self) -> None:
        rng = np.random.default_rng(7)
        raw = rng.normal(size=(4, 512)).astype(np.float32)
        normed = (raw / np.linalg.norm(raw, axis=1, keepdims=True)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            fdir = Path(tmp)
            np.save(fdir / "text_variant.npy", normed)
            np.savez(
                fdir / "test.npz",
                X=normed,
                y=np.array([0, 1, 2, 3], dtype=np.int64),
                image_id=np.array(["img_0", "img_1", "img_2", "img_3"]),
                y_variant=np.array([0, 1, 2, 3], dtype=np.int64),
                y_family=np.array([0, 0, 1, 1], dtype=np.int64),
                y_manufacturer=np.array([0, 0, 0, 1], dtype=np.int64),
            )
            reports = validate_features_dir(fdir, expected_dim=512, l2_tolerance=1e-4)
            self.assertEqual(len(reports), 2)
            formats = {Path(r["name"]).name: r["format"] for r in reports}
            self.assertEqual(formats, {"test.npz": "npz", "text_variant.npy": "npy"})

    def test_validate_features_dir_and_cli_reject_bad_npz_even_with_valid_npy(self) -> None:
        rng = np.random.default_rng(11)
        raw = rng.normal(size=(4, 512)).astype(np.float32)
        normed = (raw / np.linalg.norm(raw, axis=1, keepdims=True)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            fdir = Path(tmp)
            np.save(fdir / "text_valid.npy", normed)

            # 1) NPZ chứa NaN cùng thư mục có text .npy hợp lệ -> phải fail cả API lẫn CLI
            nan_x = normed.copy()
            nan_x[2, 10] = np.nan
            bad_npz = fdir / "test.npz"
            np.savez(
                bad_npz,
                X=nan_x,
                y=np.array([0, 1, 2, 3], dtype=np.int64),
                image_id=np.array(["a", "b", "c", "d"]),
            )
            with self.assertRaises(ValueError):
                validate_features_dir(fdir)

            proc = subprocess.run(
                [sys.executable, str(ROOT / "src" / "evaluate.py"), "--check-features", str(fdir)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)

            # 2) Sai dtype, sai L2, lệch số hàng, trùng image_id, thiếu key
            np.savez(
                bad_npz,
                X=normed.astype(np.float64),
                y=np.array([0, 1, 2, 3], dtype=np.int64),
                image_id=np.array(["a", "b", "c", "d"]),
            )
            with self.assertRaises(ValueError):
                validate_feature_npz(bad_npz)

            np.savez(
                bad_npz,
                X=(normed * 2.0).astype(np.float32),
                y=np.array([0, 1, 2, 3], dtype=np.int64),
                image_id=np.array(["a", "b", "c", "d"]),
            )
            with self.assertRaises(ValueError):
                validate_feature_npz(bad_npz)

            np.savez(
                bad_npz,
                X=normed,
                y=np.array([0, 1, 2], dtype=np.int64),
                image_id=np.array(["a", "b", "c", "d"]),
            )
            with self.assertRaises(ValueError):
                validate_feature_npz(bad_npz)

            np.savez(
                bad_npz,
                X=normed,
                y=np.array([0, 1, 2, 3], dtype=np.int64),
                image_id=np.array(["a", "b", "c", "d"]),
                y_family=np.array([0, 0, 1], dtype=np.int64),
            )
            with self.assertRaises(ValueError):
                validate_feature_npz(bad_npz)

            np.savez(
                bad_npz,
                X=normed,
                y=np.array([0, 1, 2, 3], dtype=np.int64),
                image_id=np.array(["a", "a", "c", "d"]),
            )
            with self.assertRaises(ValueError):
                validate_feature_npz(bad_npz)

            np.savez(bad_npz, X=normed, y=np.array([0, 1, 2, 3], dtype=np.int64))
            with self.assertRaises(ValueError):
                validate_feature_npz(bad_npz)

    def test_load_prediction_csv_three_col_and_ten_col_t3_mapping(self) -> None:
        hier_path = ROOT / "splits" / "fgvc_aircraft" / "aircraft_hierarchy.json"
        hier = json.loads(hier_path.read_text(encoding="utf-8"))
        v2f, f2m = load_aircraft_hierarchy_maps(hier_path)

        v_name = hier["levels"]["variant"]["classes"][0]
        f_name = v2f[v_name]
        m_name = f2m[f_name]
        v_id = hier["levels"]["variant"]["class_to_id"][v_name]
        f_id = hier["levels"]["family"]["class_to_id"][f_name]
        m_id = hier["levels"]["manufacturer"]["class_to_id"][m_name]

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)

            # 1) CSV 3 cột chuẩn cũ
            csv3 = tdir / "pred3.csv"
            with csv3.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image_id", "y_true", "y_pred"])
                w.writerow(["img1", v_name, v_name])
            ids3, yt3, yp3 = load_prediction_csv(csv3)
            self.assertEqual((ids3, yt3, yp3), (["img1"], [v_name], [v_name]))

            # 2) CSV 10 cột có đầy đủ class_name -> prefer_class_names=True ưu tiên cột tên
            csv10_names = tdir / "pred10_names.csv"
            with csv10_names.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "image_id",
                        "y_true",
                        "y_pred",
                        "true_class_id",
                        "pred_class_id",
                        "true_class_name",
                        "pred_class_name",
                        "top1_logit",
                        "top1_prob",
                        "correct",
                    ]
                )
                w.writerow(["img1", str(v_id), str(v_id), str(v_id), str(v_id), v_name, v_name, "25.0", "0.9", "1"])

            self.assertEqual(
                load_prediction_csv(csv10_names, prefer_class_names=False),
                (["img1"], [str(v_id)], [str(v_id)]),
            )
            self.assertEqual(
                load_prediction_csv(csv10_names, prefer_class_names=True),
                (["img1"], [v_name], [v_name]),
            )

            # 3) CSV 10 cột thiếu class_name, chỉ có ID -> không âm thầm đổi số thành tên nếu thiếu ngữ cảnh
            csv10_ids_v = tdir / "pred10_ids_v.csv"
            csv10_ids_f = tdir / "pred10_ids_f.csv"
            csv10_ids_m = tdir / "pred10_ids_m.csv"
            for out_p, cid in [(csv10_ids_v, v_id), (csv10_ids_f, f_id), (csv10_ids_m, m_id)]:
                with out_p.open("w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(
                        [
                            "image_id",
                            "y_true",
                            "y_pred",
                            "true_class_id",
                            "pred_class_id",
                            "true_class_name",
                            "pred_class_name",
                            "top1_logit",
                            "top1_prob",
                            "correct",
                        ]
                    )
                    w.writerow(["img1", str(cid), str(cid), str(cid), str(cid), "", "", "20.0", "0.8", "1"])

            self.assertEqual(
                load_prediction_csv(csv10_ids_v, prefer_class_names=True),
                (["img1"], [str(v_id)], [str(v_id)]),
            )

            # Có đầy đủ ngữ cảnh level + hierarchy_json -> ánh xạ xác định và chạy T3 thành công
            iv, tv, pv = load_prediction_csv(
                csv10_ids_v, prefer_class_names=True, level="variant", hierarchy_json=hier_path
            )
            i_f, tf, pf = load_prediction_csv(
                csv10_ids_f, prefer_class_names=True, level="family", hierarchy_json=hier_path
            )
            im, tm, pm = load_prediction_csv(
                csv10_ids_m, prefer_class_names=True, level="manufacturer", hierarchy_json=hier_path
            )
            t3 = compute_hierarchical_metrics(iv, tv, pv, i_f, tf, pf, im, tm, pm, v2f, f2m)
            self.assertAlmostEqual(t3["exact_path_acc"], 100.0)
            self.assertAlmostEqual(t3["consistency_rate"], 100.0)

            with self.assertRaises(ValueError):
                load_prediction_csv(csv10_ids_v, prefer_class_names=True, level="variant")


if __name__ == "__main__":
    unittest.main()
