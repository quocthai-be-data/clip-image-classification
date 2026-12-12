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

from aggregate_results import read_csv_rows, run_aggregation, write_csv_rows
from evaluate import compute_classification_metrics


def _write_pred(path: Path, image_ids: list[str], y_true: list[str], y_pred: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "y_true", "y_pred"])
        w.writeheader()
        for img_id, yt, yp in zip(image_ids, y_true, y_pred):
            w.writerow({"image_id": img_id, "y_true": yt, "y_pred": yp})


class TestAggregateResults(unittest.TestCase):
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
            })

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
            })

        write_csv_rows(res_dir / "results.csv", ["run_id", "top1_acc", "mean_per_class_acc"], results_rows)
        write_csv_rows(
            res_dir / "challenge_results.csv",
            ["run_id", "top1_acc", "mean_per_class_acc"],
            challenge_results_rows,
        )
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
            write_csv_rows(res_dir / "results.csv", ["run_id", "top1_acc", "mean_per_class_acc"], rows)

            with self.assertRaises(ValueError):
                run_aggregation(
                    results_dir=res_dir,
                    predictions_dir=pred_dir,
                    out_dir=res_dir,
                    hierarchy_json=hierarchy_path,
                    strict_existing=True,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
