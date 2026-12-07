"""
Bộ kiểm thử tự động nghiệm thu Giai đoạn P3 (CV-09 - Trần Đăng Khoa):
Kiểm chứng độc lập toàn bộ điều kiện bắt buộc cho dữ liệu Fine-grained:
1. Oxford Flowers 102 (split CoOp):
   - Đúng 102 lớp, tổng 8.189 ảnh (train=4.093, val_pool=1.633, val=408, test=2.463).
   - Mỗi lớp train >= 16 ảnh (thực tế >= 20), val_pool >= 4 ảnh (thực tế >= 8).
   - Không giao image_id giữa train, val_pool và test; val con của val_pool; supports con của train.
   - Tính chất prefix-nested trên K in {1,2,4,8,16} với cả 3 seed {1,2,3}.
   - Khớp 100% mã băm SHA-256 trong split_meta.json và supports_meta.json.
2. FGVC-Aircraft 2013b & Cây 3 cấp:
   - Đúng 30 Manufacturer -> 70 Family -> 100 Variant trên 10.000 ảnh (3.334 / 3.333 / 3.333).
   - Ánh xạ con -> cha hoàn toàn tất định (không có nút con đa cha), khớp cả tên lẫn ID số nguyên.
   - 10.000/10.000 dòng trong labels_all.csv tuân thủ tuyệt đối aircraft_hierarchy.json.
   - Giữ đúng cùng tập image_id cho Selected Val (400 ảnh) và từng Support (100xK ảnh) xuyên suốt cả 3 cấp nhãn.

Chạy:
    python -m unittest discover -s tests -p "test_p3_fine.py" -v
"""

from __future__ import annotations

import csv
import hashlib
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "splits"
SUPPORTS = ROOT / "supports"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha256_ids(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


class TestP3Flowers102(unittest.TestCase):
    def test_splits_and_disjointness(self) -> None:
        d = SPLITS / "flowers102"
        train = read_csv(d / "train.csv")
        val_pool = read_csv(d / "val_pool.csv")
        val = read_csv(d / "val.csv")
        test = read_csv(d / "test.csv")
        meta = json.loads((d / "split_meta.json").read_text(encoding="utf-8"))
        cnames = json.loads((d / "classnames.json").read_text(encoding="utf-8"))

        self.assertEqual(len(cnames["classes"]), 102)
        self.assertEqual(len(train), 4093)
        self.assertEqual(len(val_pool), 1633)
        self.assertEqual(len(val), 408)
        self.assertEqual(len(test), 2463)
        self.assertEqual(len(train) + len(val_pool) + len(test), 8189)

        tr_ids = {r["image_id"] for r in train}
        vp_ids = {r["image_id"] for r in val_pool}
        va_ids = {r["image_id"] for r in val}
        te_ids = {r["image_id"] for r in test}

        self.assertEqual(len(tr_ids), 4093)
        self.assertEqual(len(vp_ids), 1633)
        self.assertEqual(len(va_ids), 408)
        self.assertEqual(len(te_ids), 2463)

        self.assertTrue(tr_ids.isdisjoint(vp_ids))
        self.assertTrue(tr_ids.isdisjoint(te_ids))
        self.assertTrue(vp_ids.isdisjoint(te_ids))
        self.assertTrue(va_ids.issubset(vp_ids))

        # Kiểm tra ngưỡng số mẫu tối thiểu mỗi lớp
        tr_cnt = Counter(int(r["class_id"]) for r in train)
        vp_cnt = Counter(int(r["class_id"]) for r in val_pool)
        va_cnt = Counter(int(r["class_id"]) for r in val)
        self.assertEqual(len(tr_cnt), 102)
        self.assertGreaterEqual(min(tr_cnt.values()), 16)
        self.assertGreaterEqual(min(vp_cnt.values()), 4)
        self.assertTrue(all(v == 4 for v in va_cnt.values()))

        # Kiểm tra khớp SHA-256
        self.assertEqual(sha256_ids([r["image_id"] for r in train]), meta["sha256_image_ids"]["train"])
        self.assertEqual(sha256_ids([r["image_id"] for r in val_pool]), meta["sha256_image_ids"]["val_pool"])
        self.assertEqual(sha256_ids([r["image_id"] for r in val]), meta["sha256_image_ids"]["val"])
        self.assertEqual(sha256_ids([r["image_id"] for r in test]), meta["sha256_image_ids"]["test"])

    def test_supports_prefix_nested_and_hashes(self) -> None:
        tr_ids = {r["image_id"] for r in read_csv(SPLITS / "flowers102" / "train.csv")}
        sdir = SUPPORTS / "flowers102"
        smeta = json.loads((sdir / "supports_meta.json").read_text(encoding="utf-8"))

        k_list = [1, 2, 4, 8, 16]
        for seed in (1, 2, 3):
            by_k_class: dict[int, dict[int, list[str]]] = {}
            for k in k_list:
                rows = read_csv(sdir / f"support_k{k}_s{seed}.csv")
                self.assertEqual(len(rows), 102 * k)
                ids = [r["image_id"] for r in rows]
                self.assertEqual(len(set(ids)), 102 * k)
                self.assertTrue(set(ids).issubset(tr_ids))
                self.assertEqual(sha256_ids(ids), smeta["supports"][f"k{k}_s{seed}"]["sha256_image_ids"])

                cls_map: dict[int, list[str]] = defaultdict(list)
                for r in rows:
                    cls_map[int(r["class_id"])].append(r["image_id"])
                self.assertTrue(all(len(v) == k for v in cls_map.values()))
                by_k_class[k] = cls_map

            for idx in range(len(k_list) - 1):
                k_small, k_large = k_list[idx], k_list[idx + 1]
                for c in range(102):
                    self.assertEqual(
                        by_k_class[k_large][c][:k_small],
                        by_k_class[k_small][c],
                        f"Flowers102 vi phạm prefix-nested tại seed={seed}, class={c}, {k_small}->{k_large}",
                    )


class TestP3FGVCAircraftHierarchy(unittest.TestCase):
    def test_hierarchy_tree_and_labels_all(self) -> None:
        d = SPLITS / "fgvc_aircraft"
        hier = json.loads((d / "aircraft_hierarchy.json").read_text(encoding="utf-8"))
        labels_all = read_csv(d / "labels_all.csv")

        self.assertEqual(hier["levels"]["manufacturer"]["num_classes"], 30)
        self.assertEqual(hier["levels"]["family"]["num_classes"], 70)
        self.assertEqual(hier["levels"]["variant"]["num_classes"], 100)
        self.assertEqual(len(labels_all), 10000)
        self.assertEqual(len({r["image_id"] for r in labels_all}), 10000)

        v2f_name = hier["parent_map_name"]["variant_to_family"]
        f2m_name = hier["parent_map_name"]["family_to_manufacturer"]
        v2m_name = hier["parent_map_name"]["variant_to_manufacturer"]
        v2f_id = hier["parent_map_id"]["variant_to_family_id"]
        f2m_id = hier["parent_map_id"]["family_to_manufacturer_id"]
        v2m_id = hier["parent_map_id"]["variant_to_manufacturer_id"]

        self.assertEqual(len(v2f_id), 100)
        self.assertEqual(len(f2m_id), 70)
        self.assertEqual(len(v2m_id), 100)
        for vid in range(100):
            self.assertEqual(v2m_id[vid], f2m_id[v2f_id[vid]])

        # Kiểm chứng toàn bộ 10.000 ảnh tuân thủ cây 3 tầng 100%
        for r in labels_all:
            vid = int(r["variant_id"])
            fid = int(r["family_id"])
            mid = int(r["manufacturer_id"])
            vname, fname, mname = r["variant_name"], r["family_name"], r["manufacturer_name"]
            self.assertEqual(v2f_name[vname], fname)
            self.assertEqual(f2m_name[fname], mname)
            self.assertEqual(v2m_name[vname], mname)
            self.assertEqual(v2f_id[vid], fid)
            self.assertEqual(f2m_id[fid], mid)
            self.assertEqual(v2m_id[vid], mid)

    def test_shared_image_ids_across_3_levels_and_disjointness(self) -> None:
        d = SPLITS / "fgvc_aircraft"
        train = read_csv(d / "train.csv")
        val_pool = read_csv(d / "val_pool.csv")
        val = read_csv(d / "val.csv")
        test = read_csv(d / "test.csv")
        labels_all = read_csv(d / "labels_all.csv")

        self.assertEqual(len(train), 3334)
        self.assertEqual(len(val_pool), 3333)
        self.assertEqual(len(val), 400)
        self.assertEqual(len(test), 3333)

        tr_ids = {r["image_id"] for r in train}
        vp_ids = {r["image_id"] for r in val_pool}
        va_ids = {r["image_id"] for r in val}
        te_ids = {r["image_id"] for r in test}

        self.assertTrue(tr_ids.isdisjoint(vp_ids))
        self.assertTrue(tr_ids.isdisjoint(te_ids))
        self.assertTrue(vp_ids.isdisjoint(te_ids))
        self.assertTrue(va_ids.issubset(vp_ids))

        # Kiểm tra cờ is_selected_val trong labels_all.csv khớp 100% với val.csv
        flagged_val_ids = {r["image_id"] for r in labels_all if int(r["is_selected_val"]) == 1}
        self.assertEqual(flagged_val_ids, va_ids)

        # Kiểm tra mỗi dòng support/val đều mang đồng thời đúng bộ 3 nhãn của chính image_id đó
        all_by_id = {r["image_id"]: r for r in labels_all}
        for r in val:
            ref = all_by_id[r["image_id"]]
            self.assertEqual(
                (r["variant_id"], r["family_id"], r["manufacturer_id"]),
                (ref["variant_id"], ref["family_id"], ref["manufacturer_id"]),
            )

        sdir = SUPPORTS / "fgvc_aircraft"
        k_list = [1, 2, 4, 8, 16]
        for seed in (1, 2, 3):
            by_k_var: dict[int, dict[int, list[str]]] = {}
            for k in k_list:
                rows = read_csv(sdir / f"support_k{k}_s{seed}.csv")
                self.assertEqual(len(rows), 100 * k)
                ids = [r["image_id"] for r in rows]
                self.assertEqual(len(set(ids)), 100 * k)
                self.assertTrue(set(ids).issubset(tr_ids))

                cls_map: dict[int, list[str]] = defaultdict(list)
                for r in rows:
                    ref = all_by_id[r["image_id"]]
                    self.assertEqual(
                        (r["variant_id"], r["family_id"], r["manufacturer_id"]),
                        (ref["variant_id"], ref["family_id"], ref["manufacturer_id"]),
                    )
                    cls_map[int(r["variant_id"])].append(r["image_id"])
                self.assertTrue(all(len(v) == k for v in cls_map.values()))
                by_k_var[k] = cls_map

            for idx in range(len(k_list) - 1):
                k_small, k_large = k_list[idx], k_list[idx + 1]
                for vid in range(100):
                    self.assertEqual(by_k_var[k_large][vid][:k_small], by_k_var[k_small][vid])


if __name__ == "__main__":
    unittest.main()
