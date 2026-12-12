"""Unit test kiểm thử hồi quy cho src/check_splits.py."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import check_splits as cs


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
