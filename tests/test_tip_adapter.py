"""
Bộ unit tests nghiệm thu P5 (CV-15 - Trần Đăng Khoa):
1. Kiểm chứng biên alpha = 0.0 khớp tuyệt đối Zero-shot (sai số <= 1e-5).
2. Kiểm chứng quy tắc phá hòa khi duyệt lưới (alpha, beta): hòa Top-1 -> Mean Per-class -> alpha nhỏ -> beta nhỏ.
3. Kiểm chứng lưu/nạp cache dùng chung (cho OOD T2) cho kết quả dự đoán giống hệt 100%.
4. Thử nghiệm 3 đầu phân lớp độc lập T3 (Variant, Family, Manufacturer) trên cùng tập ảnh support & val giả lập.

Chạy:
    python -m unittest discover -s tests -p "test_tip_adapter.py" -v
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluate import compute_hierarchical_metrics
from tip_adapter import (
    TipAdapterCache,
    build_cache,
    run_tip_adapter_experiment,
    tip_adapter_logits,
    tune_tip_adapter,
    verify_alpha_zero_boundary,
    zero_shot_logits,
)


def _l2_norm(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / norms).astype(np.float32)


class TestTipAdapter(unittest.TestCase):
    def _make_synthetic_dataset(self, seed: int = 2026, num_classes: int = 5, dim: int = 512):
        rng = np.random.default_rng(seed)
        centers = _l2_norm(rng.normal(size=(num_classes, dim)))
        text_weights = _l2_norm(centers + 0.15 * rng.normal(size=(num_classes, dim)))

        def sample_split(n_per_class: int, noise: float):
            feats, labels = [], []
            for c in range(num_classes):
                pts = centers[c] + noise * rng.normal(size=(n_per_class, dim))
                feats.append(_l2_norm(pts))
                labels.extend([c] * n_per_class)
            return np.vstack(feats), labels

        sup_f, sup_y = sample_split(4, 0.12)
        val_f, val_y = sample_split(4, 0.12)
        test_f, test_y = sample_split(10, 0.15)
        return sup_f, sup_y, val_f, val_y, test_f, test_y, text_weights

    def test_alpha_zero_matches_zero_shot_exactly(self) -> None:
        sup_f, sup_y, val_f, _, test_f, _, tw = self._make_synthetic_dataset()
        cache = build_cache(sup_f, sup_y, num_classes=5)
        diff = verify_alpha_zero_boundary(test_f, cache, tw, beta=8.0, logit_scale=100.0)
        self.assertLessEqual(diff, 1e-5)

        zs = zero_shot_logits(val_f, tw, logit_scale=100.0)
        tip0 = tip_adapter_logits(val_f, cache, tw, alpha=0.0, beta=16.0, logit_scale=100.0)
        self.assertTrue(np.allclose(zs, tip0, atol=1e-6))

    def test_tie_breaker_prefers_smaller_alpha_then_smaller_beta(self) -> None:
        # Tạo bài toán dễ 100% ở mọi (alpha, beta) -> phải chọn alpha=0.0, beta=1.0
        sup_f, sup_y, val_f, val_y, _, _, tw = self._make_synthetic_dataset(seed=7, num_classes=3)
        cache = build_cache(sup_f, sup_y, num_classes=3)
        res = tune_tip_adapter(val_f, val_y, cache, tw)
        self.assertEqual(res["best_alpha"], 0.0)
        self.assertEqual(res["best_beta"], 1.0)
        self.assertEqual(len(res["grid_results"]), 25)

    def test_cache_save_load_and_three_tier_hierarchy_simulation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            hier = json.loads((ROOT / "splits/fgvc_aircraft/aircraft_hierarchy.json").read_text(encoding="utf-8"))
            v2f = hier["parent_map_name"]["variant_to_family"]
            f2m = hier["parent_map_name"]["family_to_manufacturer"]
            variants = hier["levels"]["variant"]["classes"]
            families = hier["levels"]["family"]["classes"]
            manufacturers = hier["levels"]["manufacturer"]["classes"]
            f2id = hier["levels"]["family"]["class_to_id"]
            m2id = hier["levels"]["manufacturer"]["class_to_id"]

            rng = np.random.default_rng(123)
            dim = 512
            v_centers = _l2_norm(rng.normal(size=(100, dim)))

            # Dùng đúng cùng danh sách ảnh cho 3 đầu phân lớp
            def make_shared_images(n_per_var: int):
                feats, v_ids, f_ids, m_ids, img_ids = [], [], [], [], []
                idx = 0
                for vid, vname in enumerate(variants):
                    fname = v2f[vname]
                    mname = f2m[fname]
                    pts = _l2_norm(v_centers[vid] + 0.1 * rng.normal(size=(n_per_var, dim)))
                    feats.append(pts)
                    for _ in range(n_per_var):
                        v_ids.append(vid)
                        f_ids.append(f2id[fname])
                        m_ids.append(m2id[mname])
                        img_ids.append(f"sim_{idx:05d}")
                        idx += 1
                return np.vstack(feats), v_ids, f_ids, m_ids, img_ids

            sup_x, sup_v, sup_f, sup_m, _ = make_shared_images(2)
            val_x, val_v, val_f, val_m, _ = make_shared_images(4)
            test_x, test_v, test_f, test_m, test_ids = make_shared_images(2)

            tw_v = v_centers
            tw_f = _l2_norm(rng.normal(size=(70, dim)))
            tw_m = _l2_norm(rng.normal(size=(30, dim)))

            res_v = run_tip_adapter_experiment(
                sup_x, sup_v, val_x, val_v, test_x, test_v, tw_v, 100,
                save_cache_path=tmp_dir / "cache_v.npz",
                save_tuning_path=tmp_dir / "tune_v.json",
            )
            res_f = run_tip_adapter_experiment(sup_x, sup_f, val_x, val_f, test_x, test_f, tw_f, 70)
            res_m = run_tip_adapter_experiment(sup_x, sup_m, val_x, val_m, test_x, test_m, tw_m, 30)

            loaded = TipAdapterCache.load(tmp_dir / "cache_v.npz")
            recomputed = tip_adapter_logits(test_x, loaded, tw_v, res_v["best_alpha"], res_v["best_beta"])
            self.assertTrue(np.allclose(recomputed, res_v["test_logits"], atol=1e-6))

            h_metrics = compute_hierarchical_metrics(
                test_ids, [variants[i] for i in test_v], [variants[i] for i in res_v["test_preds"]],
                test_ids, [families[i] for i in test_f], [families[i] for i in res_f["test_preds"]],
                test_ids, [manufacturers[i] for i in test_m], [manufacturers[i] for i in res_m["test_preds"]],
                v2f, f2m,
            )
            self.assertEqual(h_metrics["num_samples"], 200)
            self.assertGreaterEqual(h_metrics["level_acc_variant"], 90.0)

    def test_package_import_from_repo_root_and_tie_decimals_sync_with_protocol(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "from src.tip_adapter import tune_tip_adapter, run_tip_adapter_experiment, TIE_DECIMALS; print(TIE_DECIMALS)",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        tie_decimals = int(proc.stdout.strip())

        proto = yaml.safe_load((ROOT / "configs" / "protocol.yaml").read_text(encoding="utf-8"))
        lp = proto["methods"]["linear_probe"]
        tip = proto["methods"]["tip_adapter"]
        self.assertEqual(tie_decimals, 9)
        self.assertEqual(lp["tie_round_decimals"], tie_decimals)
        self.assertEqual(tip["tie_round_decimals"], tie_decimals)
        self.assertEqual(
            lp["selection_order"],
            ["top1_val", "mean_per_class_val", "smaller_c"],
        )
        self.assertEqual(
            tip["selection_order"],
            ["top1_val", "mean_per_class_val", "smaller_alpha", "smaller_beta"],
        )

    def test_tie_breaker_prefers_higher_mpca_over_smaller_alpha_on_imbalanced_val(self) -> None:
        dim = 512
        e0 = np.zeros(dim, dtype=np.float32)
        e0[0] = 1.0
        e1 = np.zeros(dim, dtype=np.float32)
        e1[1] = 1.0

        def unit(vec: np.ndarray) -> np.ndarray:
            return (vec / np.linalg.norm(vec)).astype(np.float32)

        x0_flip = np.zeros(dim, dtype=np.float32)
        x0_flip[0], x0_flip[1], x0_flip[2] = 0.52, 0.48, 0.70710677
        x0_flip = unit(x0_flip)

        x1_fix = np.zeros(dim, dtype=np.float32)
        x1_fix[0], x1_fix[1], x1_fix[3] = 0.51, 0.49, 0.70710677
        x1_fix = unit(x1_fix)

        tw = np.vstack([e0, e1]).astype(np.float32)
        sup_x = np.vstack([e0, x0_flip, x1_fix]).astype(np.float32)
        sup_y = [0, 1, 1]
        cache = build_cache(sup_x, sup_y, num_classes=2)

        # Val: 4 lớp 0 (e0,e0,e0,x0_flip) + 2 lớp 1 (e0, x1_fix)
        # alpha=0 -> Top-1 = 4/6, MPCA = (4/4 + 0/2)/2 = 50.0%
        # alpha=5 -> Top-1 = 4/6, MPCA = (3/4 + 1/2)/2 = 62.5% -> phải chọn alpha=5.0
        val_x = np.vstack([e0, e0, e0, x0_flip, e0, x1_fix]).astype(np.float32)
        val_y = [0, 0, 0, 0, 1, 1]

        res = tune_tip_adapter(val_x, val_y, cache, tw, alpha_grid=(0.0, 5.0), beta_grid=(2.0,))
        self.assertEqual(res["best_alpha"], 5.0)
        self.assertAlmostEqual(res["best_val_top1_acc"], 400.0 / 6.0, places=5)
        self.assertAlmostEqual(res["best_val_mean_per_class_acc"], 62.5, places=5)

    def test_build_cache_rejects_float64_and_invalid_grid(self) -> None:
        sup_f, sup_y, val_f, val_y, _, _, tw = self._make_synthetic_dataset(seed=9, num_classes=3)
        with self.assertRaises(ValueError):
            build_cache(sup_f.astype(np.float64), sup_y, num_classes=3)

        cache = build_cache(sup_f, sup_y, num_classes=3)
        with self.assertRaises(ValueError):
            tune_tip_adapter(val_f, val_y, cache, tw, alpha_grid=(0.0, 1.0), beta_grid=(0.0,))


if __name__ == "__main__":
    unittest.main()
