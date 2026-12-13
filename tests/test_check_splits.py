"""Unit test kiểm thử hồi quy cho src/check_splits.py."""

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

import check_splits as cs


def _build_minimal_aircraft_fixture(root: Path, corrupt_family_id: bool = False, drop_support_variant_id: bool = False) -> None:
    """Tạo fixture fgvc_aircraft đúng schema JSON thực tế (list trong parent_map_id)."""
    ds_dir = root / "splits" / "fgvc_aircraft"
    sup_dir = root / "supports" / "fgvc_aircraft"
    ds_dir.mkdir(parents=True, exist_ok=True)
    sup_dir.mkdir(parents=True, exist_ok=True)

    # 100 variant, 70 family, 30 manufacturer (variant 0 -> family 12 -> manufacturer 4; family 69 -> manufacturer 28)
    v_cls = [f"V{i}" for i in range(100)]
    f_cls = [f"F{i}" for i in range(70)]
    m_cls = [f"M{i}" for i in range(30)]
    v2f_id = [12 if i == 0 else (i % 70) for i in range(100)]
    f2m_id = [4 if i == 12 else (28 if i == 69 else (i % 30)) for i in range(70)]
    v2m_id = [f2m_id[v2f_id[i]] for i in range(100)]

    hier = {
        "levels": {
            "variant": {"classes": v_cls},
            "family": {"classes": f_cls},
            "manufacturer": {"classes": m_cls},
        },
        "parent_map_name": {
            "variant_to_family": {v_cls[i]: f_cls[v2f_id[i]] for i in range(100)},
            "family_to_manufacturer": {f_cls[i]: m_cls[f2m_id[i]] for i in range(70)},
            "variant_to_manufacturer": {v_cls[i]: m_cls[v2m_id[i]] for i in range(100)},
        },
        "parent_map_id": {
            "variant_to_family_id": v2f_id,
            "family_to_manufacturer_id": f2m_id,
            "variant_to_manufacturer_id": v2m_id,
        },
    }
    (ds_dir / "aircraft_hierarchy.json").write_text(json.dumps(hier), encoding="utf-8")

    cols = [
        "image_id",
        "rel_path",
        "variant_id",
        "variant_name",
        "family_id",
        "family_name",
        "manufacturer_id",
        "manufacturer_name",
    ]
    train_rows, val_pool_rows, val_rows, test_rows = [], [], [], []
    for v in range(100):
        fid = v2f_id[v]
        mid = f2m_id[fid]
        for i in range(16):
            row_fid = 69 if (corrupt_family_id and v == 0 and i == 0) else fid
            train_rows.append(
                {
                    "image_id": f"tr_{v}_{i}",
                    "rel_path": f"images/tr_{v}_{i}.jpg",
                    "variant_id": str(v),
                    "variant_name": v_cls[v],
                    "family_id": str(row_fid),
                    "family_name": f_cls[fid],
                    "manufacturer_id": str(mid),
                    "manufacturer_name": m_cls[mid],
                }
            )
        for i in range(4):
            rec = {
                "image_id": f"va_{v}_{i}",
                "rel_path": f"images/va_{v}_{i}.jpg",
                "variant_id": str(v),
                "variant_name": v_cls[v],
                "family_id": str(fid),
                "family_name": f_cls[fid],
                "manufacturer_id": str(mid),
                "manufacturer_name": m_cls[mid],
            }
            val_pool_rows.append(rec)
            val_rows.append(rec)
        test_rows.append(
            {
                "image_id": f"te_{v}_0",
                "rel_path": f"images/te_{v}_0.jpg",
                "variant_id": str(v),
                "variant_name": v_cls[v],
                "family_id": str(fid),
                "family_name": f_cls[fid],
                "manufacturer_id": str(mid),
                "manufacturer_name": m_cls[mid],
            }
        )

    for sp_name, rows in (("train", train_rows), ("val_pool", val_pool_rows), ("val", val_rows), ("test", test_rows)):
        with (ds_dir / f"{sp_name}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, cols)
            w.writeheader()
            w.writerows(rows)

    for seed in cs.SEEDS:
        for k in cs.KS:
            sp_file = sup_dir / f"support_k{k}_s{seed}.csv"
            if drop_support_variant_id and seed == 1 and k == 1:
                with sp_file.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, ["image_id", "rel_path"])
                    w.writeheader()
                    w.writerow({"image_id": "tr_0_0", "rel_path": "images/tr_0_0.jpg"})
            else:
                with sp_file.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, ["image_id", "variant_id"])
                    w.writeheader()
                    for v in range(100):
                        for i in range(k):
                            w.writerow({"image_id": f"tr_{v}_{i}", "variant_id": str(v)})


class TestCheckSplits(unittest.TestCase):
    def test_empty_support_csv_reports_error_instead_of_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "splits").mkdir()
            (root / "supports").mkdir()

            rows = []
            for c, cname in enumerate(["cat", "dog"]):
                for i in range(16):
                    rows.append({"image_id": f"tr_{c}_{i}", "path": f"x_{c}_{i}.png", "label": str(c), "class_name": cname, "split": "train", "hash": f"htr_{c}_{i}"})
                for i in range(4):
                    rows.append({"image_id": f"va_{c}_{i}", "path": f"v_{c}_{i}.png", "label": str(c), "class_name": cname, "split": "val", "hash": f"hva_{c}_{i}"})
                for i in range(2):
                    rows.append({"image_id": f"te_{c}_{i}", "path": f"t_{c}_{i}.png", "label": str(c), "class_name": cname, "split": "test", "hash": f"hte_{c}_{i}"})

            with (root / "splits" / "cifar10.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, ["image_id", "path", "label", "class_name", "split", "hash"])
                w.writeheader()
                w.writerows(rows)

            with (root / "supports" / "cifar10_seed1_K1.csv").open("w", newline="", encoding="utf-8") as f:
                f.write("image_id,path,label,class_name\n")

            rep = cs.check_one_dataset(root, "cifar10", expected_classes=2)
            codes = {e["code"] for e in rep["errors"]}
            self.assertEqual(rep["status"], "FAIL")
            self.assertIn("SUPPORT_EMPTY", codes)

    def test_aircraft_corrupted_family_id_is_caught_by_gate(self) -> None:
        """Hồi quy bug 1: đổi family_id từ 12 -> 69 nhưng giữ nguyên family_name phải bị FAIL."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _build_minimal_aircraft_fixture(root, corrupt_family_id=True)
            rep = cs.check_one_dataset(root, "fgvc_aircraft", expected_classes=100)
            codes = {e["code"] for e in rep["errors"]}
            self.assertEqual(rep["status"], "FAIL")
            self.assertIn("HIERARCHY_MISMATCH", codes)
            hier_err = next(e for e in rep["errors"] if e["code"] == "HIERARCHY_MISMATCH")
            self.assertIn("tr_0_0", hier_err["sample_image_ids"])

    def test_aircraft_support_missing_variant_id_reports_schema_error(self) -> None:
        """Hồi quy bug 2: support Aircraft thiếu cột variant_id phải báo SUPPORT_SCHEMA, không KeyError."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _build_minimal_aircraft_fixture(root, drop_support_variant_id=True)
            rep = cs.check_one_dataset(root, "fgvc_aircraft", expected_classes=100)
            codes = {e["code"] for e in rep["errors"]}
            self.assertEqual(rep["status"], "FAIL")
            self.assertIn("SUPPORT_SCHEMA", codes)

    def test_aircraft_valid_fixture_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _build_minimal_aircraft_fixture(root)
            rep = cs.check_one_dataset(root, "fgvc_aircraft", expected_classes=100)
            self.assertEqual(rep["status"], "PASS", rep["errors"])

    def test_write_hashes_preserves_yaml_comments(self) -> None:
        sample_yaml = (
            "# Header comment must stay\n"
            "version: \"1.0\"\n"
            "datasets:\n"
            "  cifar10:\n"
            "    levels:\n"
            "      default:\n"
            "        primary_prompt_id: \"p_coarse_default\"\n"
            "        classnames_hash: null  # inline comment must stay\n"
            "  fgvc_aircraft:\n"
            "    levels:\n"
            "      variant:\n"
            "        classnames_hash: null\n"
            "      family:\n"
            "        classnames_hash: null\n"
            "      manufacturer:\n"
            "        classnames_hash: null\n"
        )
        reports = {
            "cifar10": {"classnames_hash": "hash_c10"},
            "fgvc_aircraft": {
                "hierarchy": {
                    "variant_hash": "hash_v",
                    "family_hash": "hash_f",
                    "manufacturer_hash": "hash_m",
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "prompts.yaml"
            p.write_text(sample_yaml, encoding="utf-8")
            n_updated = cs.update_prompts_yaml_hashes(p, reports)
            self.assertEqual(n_updated, 4)
            updated = p.read_text(encoding="utf-8")
            self.assertIn("# Header comment must stay", updated)
            self.assertIn("# inline comment must stay", updated)
            self.assertIn('classnames_hash: "hash_c10"  # inline comment must stay', updated)
            self.assertIn('classnames_hash: "hash_v"', updated)
            self.assertIn('classnames_hash: "hash_f"', updated)
            self.assertIn('classnames_hash: "hash_m"', updated)


if __name__ == "__main__":
    unittest.main()
