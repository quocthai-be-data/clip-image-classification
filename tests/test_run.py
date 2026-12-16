"""End-to-end unit tests cho src/run.py và luồng run.py -> check_manifest.py -> aggregate_results.py --strict."""

from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import aggregate_results as agg  # noqa: E402
import check_manifest as cm  # noqa: E402
import run as runner  # noqa: E402


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.clip(norms, 1e-12, None)).astype(np.float32)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _make_class_features(rng: np.random.Generator, prototypes: np.ndarray, labels: list[int], noise: float = 0.15) -> np.ndarray:
    base = prototypes[np.asarray(labels, dtype=np.int64)]
    noisy = base + rng.normal(scale=noise, size=base.shape).astype(np.float32)
    return _l2_normalize(noisy)


def _build_synthetic_workspace(td: Path) -> dict[str, Path]:
    """Dựng workspace giả lập đầy đủ cho cifar10 (T1), cifar10_1_v6 (T2) và fgvc_aircraft (T3)."""
    rng = np.random.default_rng(2026)
    dim = 512

    configs_dir = td / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "configs" / "prompts.yaml", configs_dir / "prompts.yaml")
    shutil.copy2(ROOT / "configs" / "protocol.yaml", configs_dir / "protocol.yaml")

    splits_dir = td / "splits"
    supports_dir = td / "supports"
    features_dir = td / "features"
    results_dir = td / "results"

    # --- 1. CIFAR-10 (10 lớp) & CIFAR-10.1 v6 (OOD, test only) ---
    c10_names = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    ]
    c10_protos = _l2_normalize(rng.normal(size=(10, dim)).astype(np.float32))
    np.save(features_dir / "cifar10" / "text_p_coarse_default.npy" if False else (features_dir / "cifar10").mkdir(parents=True, exist_ok=True) or (features_dir / "cifar10" / "text_p_coarse_default.npy"), c10_protos)

    c10_split_rows: list[dict] = []
    c10_train_ids, c10_train_y = [], []
    c10_val_ids, c10_val_y = [], []
    c10_test_ids, c10_test_y = [], []

    for cid, cname in enumerate(c10_names):
        for j in range(16):
            iid = f"cifar10/train/{cid}_{j}"
            c10_train_ids.append(iid)
            c10_train_y.append(cid)
            c10_split_rows.append({"image_id": iid, "path": iid, "label": cid, "class_name": cname, "split": "train"})
        for j in range(4):
            iid = f"cifar10/val/{cid}_{j}"
            c10_val_ids.append(iid)
            c10_val_y.append(cid)
            c10_split_rows.append({"image_id": iid, "path": iid, "label": cid, "class_name": cname, "split": "val"})
        for j in range(4):
            iid = f"cifar10/test/{cid}_{j}"
            c10_test_ids.append(iid)
            c10_test_y.append(cid)
            c10_split_rows.append({"image_id": iid, "path": iid, "label": cid, "class_name": cname, "split": "test"})

    _write_csv(splits_dir / "cifar10.csv", ["image_id", "path", "label", "class_name", "split"], c10_split_rows)

    np.savez(
        features_dir / "cifar10" / "train.npz",
        X=_make_class_features(rng, c10_protos, c10_train_y, noise=0.12),
        y=np.asarray(c10_train_y, dtype=np.int64),
        image_id=np.asarray(c10_train_ids),
    )
    np.savez(
        features_dir / "cifar10" / "val.npz",
        X=_make_class_features(rng, c10_protos, c10_val_y, noise=0.18),
        y=np.asarray(c10_val_y, dtype=np.int64),
        image_id=np.asarray(c10_val_ids),
    )
    np.savez(
        features_dir / "cifar10" / "test.npz",
        X=_make_class_features(rng, c10_protos, c10_test_y, noise=0.20),
        y=np.asarray(c10_test_y, dtype=np.int64),
        image_id=np.asarray(c10_test_ids),
    )

    for k in (1, 16):
        sup_rows = []
        for cid, cname in enumerate(c10_names):
            for j in range(k):
                sup_rows.append({"image_id": f"cifar10/train/{cid}_{j}", "label": cid, "class_name": cname})
        _write_csv(supports_dir / f"cifar10_seed1_K{k}.csv", ["image_id", "label", "class_name"], sup_rows)

    # CIFAR-10.1 v6 (OOD: test only, nhiễu lớn hơn để có OOD gap thực tế)
    ood_rows, ood_ids, ood_y = [], [], []
    for cid, cname in enumerate(c10_names):
        for j in range(4):
            iid = f"cifar10_1_v6/test/{cid}_{j}"
            ood_ids.append(iid)
            ood_y.append(cid)
            ood_rows.append({"image_id": iid, "path": iid, "label": cid, "class_name": cname, "split": "test"})
    _write_csv(splits_dir / "cifar10_1_v6.csv", ["image_id", "path", "label", "class_name", "split"], ood_rows)
    (features_dir / "cifar10_1_v6").mkdir(parents=True, exist_ok=True)
    np.savez(
        features_dir / "cifar10_1_v6" / "test.npz",
        X=_make_class_features(rng, c10_protos, ood_y, noise=0.45),
        y=np.asarray(ood_y, dtype=np.int64),
        image_id=np.asarray(ood_ids),
    )

    # --- 2. FGVC-Aircraft (4 variant -> 3 family -> 3 manufacturer) ---
    v_names = ["737-200", "737-300", "A320", "CRJ-200"]
    f_names = ["Boeing 737", "A320", "CRJ"]
    m_names = ["Boeing", "Airbus", "Bombardier"]
    v2f_idx = [0, 0, 1, 2]
    f2m_idx = [0, 1, 2]
    v2f_name = {v_names[i]: f_names[v2f_idx[i]] for i in range(len(v_names))}
    f2m_name = {f_names[i]: m_names[f2m_idx[i]] for i in range(len(f_names))}

    ac_splits = splits_dir / "fgvc_aircraft"
    ac_splits.mkdir(parents=True, exist_ok=True)
    hierarchy = {
        "levels": {
            "variant": {"classes": v_names},
            "family": {"classes": f_names},
            "manufacturer": {"classes": m_names},
        },
        "parent_map_name": {
            "variant_to_family": v2f_name,
            "family_to_manufacturer": f2m_name,
        },
        "parent_map_id": {
            "variant_to_family": v2f_idx,
            "family_to_manufacturer": f2m_idx,
        },
    }
    hier_path = ac_splits / "aircraft_hierarchy.json"
    hier_path.write_text(json.dumps(hierarchy, indent=2), encoding="utf-8")

    v_protos = _l2_normalize(rng.normal(size=(len(v_names), dim)).astype(np.float32))
    f_protos = _l2_normalize(rng.normal(size=(len(f_names), dim)).astype(np.float32))
    m_protos = _l2_normalize(rng.normal(size=(len(m_names), dim)).astype(np.float32))

    ac_feat = features_dir / "fgvc_aircraft"
    ac_feat.mkdir(parents=True, exist_ok=True)
    np.save(ac_feat / "text_variant_p_aircraft_variant.npy", v_protos)
    np.save(ac_feat / "text_family_p_aircraft_family.npy", f_protos)
    np.save(ac_feat / "text_manufacturer_p_aircraft_manufacturer.npy", m_protos)

    ac_fields = [
        "image_id", "rel_path", "variant_id", "variant_name",
        "family_id", "family_name", "manufacturer_id", "manufacturer_name",
    ]
    for sp, count_per_v, noise in (("train", 16, 0.12), ("val", 4, 0.18), ("test", 4, 0.22)):
        sp_rows = []
        ids, yv, yf, ym = [], [], [], []
        for vid, vname in enumerate(v_names):
            fid = v2f_idx[vid]
            mid = f2m_idx[fid]
            for j in range(count_per_v):
                iid = f"ac_{sp}_{vid}_{j}"
                ids.append(iid)
                yv.append(vid)
                yf.append(fid)
                ym.append(mid)
                sp_rows.append({
                    "image_id": iid,
                    "rel_path": f"{iid}.jpg",
                    "variant_id": vid,
                    "variant_name": vname,
                    "family_id": fid,
                    "family_name": f_names[fid],
                    "manufacturer_id": mid,
                    "manufacturer_name": m_names[mid],
                })
        _write_csv(ac_splits / f"{sp}.csv", ac_fields, sp_rows)
        np.savez(
            ac_feat / f"{sp}.npz",
            X=_make_class_features(rng, v_protos, yv, noise=noise),
            y=np.asarray(yv, dtype=np.int64),
            y_variant=np.asarray(yv, dtype=np.int64),
            y_family=np.asarray(yf, dtype=np.int64),
            y_manufacturer=np.asarray(ym, dtype=np.int64),
            image_id=np.asarray(ids),
        )

    for k in (1, 16):
        sup_rows = []
        for vid, vname in enumerate(v_names):
            fid = v2f_idx[vid]
            mid = f2m_idx[fid]
            for j in range(k):
                iid = f"ac_train_{vid}_{j}"
                sup_rows.append({
                    "image_id": iid,
                    "rel_path": f"{iid}.jpg",
                    "k_shot": k,
                    "seed": 1,
                    "shot_idx": j,
                    "variant_id": vid,
                    "variant_name": vname,
                    "family_id": fid,
                    "family_name": f_names[fid],
                    "manufacturer_id": mid,
                    "manufacturer_name": m_names[mid],
                })
        _write_csv(
            supports_dir / "fgvc_aircraft" / f"support_k{k}_s1.csv",
            [
                "image_id", "rel_path", "k_shot", "seed", "shot_idx",
                "variant_id", "variant_name", "family_id", "family_name",
                "manufacturer_id", "manufacturer_name",
            ],
            sup_rows,
        )

    # --- 3. Manifest tập con đầy đủ T1 (cifar10 + fgvc_aircraft) + T2 + T3 ---
    base_rows: list[dict] = []
    for grp, ds, lvl in (("coarse", "cifar10", "default"), ("fine", "fgvc_aircraft", "variant")):
        base_rows.append({
            "run_id": f"base__{ds}__{lvl}__zero_shot__k0__s0",
            "suite": "baseline",
            "challenge_id": "T1",
            "group": grp,
            "dataset": ds,
            "label_level": lvl,
            "method": "zero_shot",
            "k_shot": 0,
            "seed": 0,
            "source_run_id": "",
            "status": "todo",
        })
        for method in ("linear_probe", "tip_adapter"):
            for k in (1, 16):
                base_rows.append({
                    "run_id": f"base__{ds}__{lvl}__{method}__k{k}__s1",
                    "suite": "baseline",
                    "challenge_id": "T1",
                    "group": grp,
                    "dataset": ds,
                    "label_level": lvl,
                    "method": method,
                    "k_shot": k,
                    "seed": 1,
                    "source_run_id": "",
                    "status": "todo",
                })

    chal_rows: list[dict] = [
        {
            "run_id": "t2__cifar10_1_v6__default__zero_shot__k0__s0",
            "suite": "challenge_t2_ood",
            "challenge_id": "T2",
            "group": "ood",
            "dataset": "cifar10_1_v6",
            "label_level": "default",
            "method": "zero_shot",
            "k_shot": 0,
            "seed": 0,
            "source_run_id": "base__cifar10__default__zero_shot__k0__s0",
            "status": "todo",
        },
    ]
    for method in ("linear_probe", "tip_adapter"):
        for k in (1, 16):
            chal_rows.append({
                "run_id": f"t2__cifar10_1_v6__default__{method}__k{k}__s1",
                "suite": "challenge_t2_ood",
                "challenge_id": "T2",
                "group": "ood",
                "dataset": "cifar10_1_v6",
                "label_level": "default",
                "method": method,
                "k_shot": k,
                "seed": 1,
                "source_run_id": f"base__cifar10__default__{method}__k{k}__s1",
                "status": "todo",
            })

    for lvl in ("family", "manufacturer"):
        chal_rows.append({
            "run_id": f"t3__fgvc_aircraft__{lvl}__zero_shot__k0__s0",
            "suite": "challenge_t3_hierarchy",
            "challenge_id": "T3",
            "group": "fine",
            "dataset": "fgvc_aircraft",
            "label_level": lvl,
            "method": "zero_shot",
            "k_shot": 0,
            "seed": 0,
            "source_run_id": "base__fgvc_aircraft__variant__zero_shot__k0__s0",
            "status": "todo",
        })
        for method in ("linear_probe", "tip_adapter"):
            for k in (1, 16):
                chal_rows.append({
                    "run_id": f"t3__fgvc_aircraft__{lvl}__{method}__k{k}__s1",
                    "suite": "challenge_t3_hierarchy",
                    "challenge_id": "T3",
                    "group": "fine",
                    "dataset": "fgvc_aircraft",
                    "label_level": lvl,
                    "method": method,
                    "k_shot": k,
                    "seed": 1,
                    "source_run_id": f"base__fgvc_aircraft__variant__{method}__k{k}__s1",
                    "status": "todo",
                })

    _write_csv(results_dir / "manifest.csv", list(cm.MANIFEST_REQUIRED_COLUMNS), base_rows)
    _write_csv(results_dir / "challenge_manifest.csv", list(cm.MANIFEST_REQUIRED_COLUMNS), chal_rows)

    return {
        "root": td,
        "features": features_dir,
        "splits": splits_dir,
        "supports": supports_dir,
        "results": results_dir,
        "hierarchy_json": hier_path,
    }


class TestRunEndToEnd(unittest.TestCase):
    def test_pilot_mode_does_not_modify_official_manifests_or_results(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = _build_synthetic_workspace(Path(td))
            before_manifest = (ws["results"] / "manifest.csv").read_text(encoding="utf-8")

            summary = runner.run_experiments(
                root=ws["root"],
                suite="baseline",
                datasets=["cifar10"],
                k_shots=[0, 1],
                pilot=True,
                warmup=0,
                repeats=1,
            )
            self.assertEqual(len(summary["failed"]), 0, msg=summary["failed"])
            self.assertEqual(len(summary["executed"]), 3)  # zero_shot + linear_probe k=1 + tip_adapter k=1

            # Manifest chính thức không bị thay đổi; results.csv chính thức không được tạo
            after_manifest = (ws["results"] / "manifest.csv").read_text(encoding="utf-8")
            self.assertEqual(before_manifest, after_manifest)
            self.assertFalse((ws["results"] / "results.csv").exists())

            # Đầu ra pilot nằm gọn trong results/pilot/
            pilot_dir = ws["results"] / "pilot"
            self.assertTrue((pilot_dir / "results.csv").is_file())
            self.assertTrue((pilot_dir / "timing.csv").is_file())
            self.assertEqual(len(list((pilot_dir / "predictions").glob("*.csv"))), 3)

    def test_dry_run_checks_inputs_without_writing_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = _build_synthetic_workspace(Path(td))
            rc = runner.main(["--root", str(ws["root"]), "--dry-run"])
            self.assertEqual(rc, 0)
            self.assertFalse((ws["results"] / "results.csv").exists())
            self.assertFalse((ws["results"] / "challenge_results.csv").exists())
            self.assertFalse((ws["results"] / "predictions").exists())

    def test_full_pipeline_t1_t2_t3_resume_check_manifest_and_aggregate_strict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = _build_synthetic_workspace(Path(td))

            # 1. Chạy toàn bộ T1 + T2 + T3 (25 lượt: 10 baseline + 5 T2 + 10 T3)
            summary = runner.run_experiments(
                root=ws["root"],
                split="test",
                warmup=0,
                repeats=1,
            )
            self.assertEqual(len(summary["failed"]), 0, msg=summary["failed"])
            self.assertEqual(len(summary["executed"]), 25)

            # 2. Xác nhận T2 tái sử dụng trọng số/cache từ cifar10 (không refit) và có gap_pp hợp lệ
            t2_lp_tuning = json.loads(
                (ws["results"] / "tuning" / "t2__cifar10_1_v6__default__linear_probe__k1__s1.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertTrue(t2_lp_tuning["reused_without_refit"])
            self.assertEqual(t2_lp_tuning["source_run_id"], "base__cifar10__default__linear_probe__k1__s1")

            t2_tip_tuning = json.loads(
                (ws["results"] / "tuning" / "t2__cifar10_1_v6__default__tip_adapter__k16__s1.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertTrue(t2_tip_tuning["reused_without_refit"])
            self.assertEqual(t2_tip_tuning["source_run_id"], "base__cifar10__default__tip_adapter__k16__s1")

            # 3. Xác nhận --resume bỏ qua toàn bộ 25 lượt đã done và không tạo dòng trùng
            resumed = runner.run_experiments(
                root=ws["root"],
                split="test",
                resume=True,
                warmup=0,
                repeats=1,
            )
            self.assertEqual(len(resumed["executed"]), 0)
            self.assertEqual(len(resumed["skipped"]), 25)
            self.assertEqual(len(resumed["failed"]), 0)

            # 4. Đối soát bằng src/check_manifest.py (--require-all-done)
            cm_report = cm.check_manifests(
                ws["results"],
                verify_outputs=True,
                require_all_done=True,
                enforce_standard_counts=False,
            )
            self.assertTrue(cm_report["passed"], msg=f"check_manifest errors: {cm_report['errors']}")
            self.assertEqual(cm_report["summary"]["done"], 25)

            # 5. Đối soát thông luồng bằng src/aggregate_results.py --strict-existing
            agg_outputs = agg.run_aggregation(
                results_dir=ws["results"],
                predictions_dir=ws["results"] / "predictions",
                out_dir=ws["results"],
                hierarchy_json=ws["hierarchy_json"],
                strict_existing=True,
                splits_dir=ws["splits"],
            )
            for key in ("summary", "challenge_summary", "ood_gap", "t1_errors", "t2_errors", "hierarchy_metrics"):
                self.assertIn(key, agg_outputs)
                self.assertTrue(agg_outputs[key].is_file(), msg=f"Thiếu tệp đầu ra {key}")


if __name__ == "__main__":
    unittest.main()
