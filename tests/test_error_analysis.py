"""Unit tests cho src/error_analysis.py (P7 - Mục 4.3 & 4.7)."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import error_analysis as ea  # noqa: E402
from zero_shot import PREDICTION_CSV_FIELDS  # noqa: E402


def _write_pred_csv(
    path: Path,
    image_ids: list[str],
    y_true_ids: list[int],
    y_pred_ids: list[int],
    classnames: list[str],
    use_names: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(PREDICTION_CSV_FIELDS))
        w.writeheader()
        for iid, yt, yp in zip(image_ids, y_true_ids, y_pred_ids):
            t_name = classnames[yt]
            p_name = classnames[yp]
            w.writerow({
                "image_id": iid,
                "y_true": t_name if use_names else yt,
                "y_pred": p_name if use_names else yp,
                "true_class_id": yt,
                "pred_class_id": yp,
                "true_class_name": t_name,
                "pred_class_name": p_name,
                "top1_logit": "20.000000",
                "top1_prob": "0.850000",
                "correct": int(yt == yp),
            })


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class TestErrorAnalysis(unittest.TestCase):
    def test_all_five_error_analysis_outputs_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            preds_dir = td_path / "predictions"
            out_dir = td_path / "out"

            # --- 1. CIFAR-10 (T1 baseline: ZS, LP k1/k16, Tip k1/k16) ---
            c10_names = ["airplane", "automobile", "bird"]
            c10_ids = ["c0", "c1", "c2", "c3", "c4", "c5"]
            c10_true = [0, 0, 1, 1, 2, 2]
            # ZS: đúng c0,c1,c2,c4; sai c3(1->0), c5(2->1)
            _write_pred_csv(preds_dir / "base__cifar10__default__zero_shot__k0__s0.csv", c10_ids, c10_true, [0, 0, 1, 0, 2, 1], c10_names)
            # LP k1: đúng c0,c2,c4; sai c1(0->1), c3(1->0), c5(2->1)
            _write_pred_csv(preds_dir / "base__cifar10__default__linear_probe__k1__s1.csv", c10_ids, c10_true, [0, 1, 1, 0, 2, 1], c10_names)
            # LP k16: đúng c0,c1,c3,c4; sai c2(1->0: right->wrong), c5(2->1: wrong->wrong); c1,c3 wrong->right
            _write_pred_csv(preds_dir / "base__cifar10__default__linear_probe__k16__s1.csv", c10_ids, c10_true, [0, 0, 0, 1, 2, 1], c10_names)
            # Tip k1: sửa đúng c3(1), sai c5(2->1)
            _write_pred_csv(preds_dir / "base__cifar10__default__tip_adapter__k1__s1.csv", c10_ids, c10_true, [0, 0, 1, 1, 2, 1], c10_names)
            # Tip k16: sửa đúng c3 và c2, vẫn sai c5
            _write_pred_csv(preds_dir / "base__cifar10__default__tip_adapter__k16__s1.csv", c10_ids, c10_true, [0, 0, 1, 1, 2, 1], c10_names)

            # --- 2. CIFAR-10.1 v6 (T2 OOD: ZS & LP k16) ---
            ood_ids = ["o0", "o1", "o2", "o3", "o4", "o5"]
            ood_true = [0, 0, 1, 1, 2, 2]
            _write_pred_csv(preds_dir / "t2__cifar10_1_v6__default__zero_shot__k0__s0.csv", ood_ids, ood_true, [0, 1, 1, 0, 2, 0], c10_names)
            _write_pred_csv(preds_dir / "t2__cifar10_1_v6__default__linear_probe__k16__s1.csv", ood_ids, ood_true, [0, 1, 0, 0, 2, 0], c10_names)

            # --- 3. FGVC-Aircraft (T3 3 tầng: variant, family, manufacturer) ---
            v_names = ["737-200", "737-300", "A320"]
            f_names = ["Boeing 737", "A320"]
            m_names = ["Boeing", "Airbus"]
            hier_path = td_path / "aircraft_hierarchy.json"
            hier_path.write_text(
                json.dumps(
                    {
                        "levels": {
                            "variant": {"classes": v_names},
                            "family": {"classes": f_names},
                            "manufacturer": {"classes": m_names},
                        },
                        "parent_map_name": {
                            "variant_to_family": {"737-200": "Boeing 737", "737-300": "Boeing 737", "A320": "A320"},
                            "family_to_manufacturer": {"Boeing 737": "Boeing", "A320": "Airbus"},
                        },
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            ac_ids = ["a0", "a1", "a2"]
            # a0: đúng cả 3; a1: sai variant (737-300->737-200) nhưng đúng cha; a2: vi phạm cây + sai cha (v=A320, f=Boeing 737, m=Airbus)
            _write_pred_csv(preds_dir / "base__fgvc_aircraft__variant__zero_shot__k0__s0.csv", ac_ids, [0, 1, 2], [0, 0, 2], v_names, use_names=True)
            _write_pred_csv(preds_dir / "t3__fgvc_aircraft__family__zero_shot__k0__s0.csv", ac_ids, [0, 0, 1], [0, 0, 0], f_names, use_names=True)
            _write_pred_csv(preds_dir / "t3__fgvc_aircraft__manufacturer__zero_shot__k0__s0.csv", ac_ids, [0, 0, 1], [0, 0, 1], m_names, use_names=True)

            rc = ea.main([
                "--predictions-dir", str(preds_dir),
                "--hierarchy-json", str(hier_path),
                "--out-dir", str(out_dir),
                "--top-k-pairs", "3",
                "--max-examples", "5",
            ])
            self.assertEqual(rc, 0)

            # 1. confusion_pairs.csv
            conf_rows = _read_csv(out_dir / "confusion_pairs.csv")
            self.assertTrue(len(conf_rows) > 0)
            zs_c10_conf = [r for r in conf_rows if r["run_id"] == "base__cifar10__default__zero_shot__k0__s0"]
            self.assertEqual(len(zs_c10_conf), 2)

            # 2. method_comparison.csv & errors.csv
            comp_rows = _read_csv(out_dir / "method_comparison.csv")
            k1_comp = next(r for r in comp_rows if r["dataset"] == "cifar10" and r["k_shot"] == "1")
            self.assertEqual(int(k1_comp["zs_right_lp_wrong_count"]), 1)  # c1
            self.assertEqual(k1_comp["zs_right_lp_wrong_examples"], "c1")
            self.assertEqual(int(k1_comp["tip_fixes_zs_count"]), 1)  # c3
            self.assertEqual(int(k1_comp["tip_fixes_lp_count"]), 2)  # c1, c3
            self.assertEqual(int(k1_comp["all_three_wrong_count"]), 1)  # c5
            err_rows = _read_csv(out_dir / "errors.csv")
            self.assertTrue(any(r["category"] == "all_three_wrong" and r["image_id"] == "c5" for r in err_rows))

            # 3. t1_transitions.json
            t1 = json.loads((out_dir / "t1_transitions.json").read_text(encoding="utf-8"))
            lp_tr = next(item for item in t1 if item["method"] == "linear_probe")
            self.assertEqual(lp_tr["counts"]["wrong_to_right"], 2)  # c1, c3
            self.assertEqual(lp_tr["counts"]["right_to_wrong"], 1)  # c2
            self.assertEqual(lp_tr["counts"]["wrong_to_wrong"], 1)  # c5

            # 4. t2_ood_per_class.csv
            t2_rows = _read_csv(out_dir / "t2_ood_per_class.csv")
            self.assertEqual(len(t2_rows), 6)  # 2 runs * 3 classes
            zs_air = next(r for r in t2_rows if r["method"] == "zero_shot" and r["class_name"] == "airplane")
            self.assertAlmostEqual(float(zs_air["acc_id"]), 100.0)
            self.assertAlmostEqual(float(zs_air["acc_ood"]), 50.0)
            self.assertAlmostEqual(float(zs_air["gap_pp"]), 50.0)

            # 5. t3_hierarchy_errors.json
            t3 = json.loads((out_dir / "t3_hierarchy_errors.json").read_text(encoding="utf-8"))
            self.assertEqual(len(t3), 1)
            eb = t3[0]["error_breakdown"]
            self.assertEqual(eb["wrong_variant_right_parent_count"], 1)
            self.assertEqual(eb["examples"]["wrong_variant_right_parent"], ["a1"])
            self.assertEqual(eb["wrong_parent_count"], 1)
            self.assertEqual(eb["hierarchy_violation_count"], 1)
            self.assertEqual(eb["examples"]["hierarchy_violation"], ["a2"])


if __name__ == "__main__":
    unittest.main()
