"""
Chuẩn hóa bộ dữ liệu Fine-grained cho Giai đoạn P3 (CV-09 - Trần Đăng Khoa):
- Oxford Flowers 102 (theo bản chia chuẩn CoOp: split_zhou_OxfordFlowers.json, đối soát imagelabels.mat)
- FGVC-Aircraft 2013b (đối soát 9 tệp nhãn gốc VGG: 30 Manufacturer -> 70 Family -> 100 Variant)

Sản phẩm đầu ra:
1. splits/flowers102/{train.csv, val_pool.csv, val.csv, test.csv, classnames.json, split_meta.json}
2. supports/flowers102/{support_k{K}_s{S}.csv, supports_meta.json} (K in {1,2,4,8,16}, s in {1,2,3})
3. splits/fgvc_aircraft/{train.csv, val_pool.csv, val.csv, test.csv,
   classnames_variant.json, classnames_family.json, classnames_manufacturer.json,
   aircraft_hierarchy.json, labels_all.csv, split_meta.json}
   (đồng thời sao lưu aircraft_hierarchy.json và labels_all.csv tại data/fgvc-aircraft/)
4. supports/fgvc_aircraft/{support_k{K}_s{S}.csv, supports_meta.json} (giữ đúng cùng image_id qua cả 3 cấp)

Chạy từ thư mục gốc đồ án:
    python src/prepare_fine_data.py
    python src/prepare_fine_data.py --verify-images
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml
from scipy.io import loadmat


def sha256_ids(image_ids: list[str]) -> str:
    payload = "\n".join(image_ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(rows: list[dict[str, Any]], fieldnames: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def ensure_archives_extracted(data_dir: Path) -> None:
    fl_tgz = data_dir / "flowers-102" / "102flowers.tgz"
    fl_jpg = data_dir / "flowers-102" / "jpg"
    if fl_tgz.exists() and not (fl_jpg.exists() and len(list(fl_jpg.glob("*.jpg"))) == 8189):
        print(f"[EXTRACT] Giải nén {fl_tgz} ...")
        with tarfile.open(fl_tgz, "r:gz") as tf:
            tf.extractall(data_dir / "flowers-102")

    ac_ann = data_dir / "fgvc-aircraft" / "fgvc-aircraft-2013b-annotations.tar.gz"
    ac_data = data_dir / "fgvc-aircraft" / "fgvc-aircraft-2013b" / "data"
    if ac_ann.exists() and not (ac_data / "variants.txt").exists():
        print(f"[EXTRACT] Giải nén {ac_ann} ...")
        with tarfile.open(ac_ann, "r:gz") as tf:
            tf.extractall(data_dir / "fgvc-aircraft")

    ac_tgz = data_dir / "fgvc-aircraft" / "fgvc-aircraft-2013b.tar.gz"
    ac_img = ac_data / "images"
    if ac_tgz.exists() and not (ac_img.exists() and len(list(ac_img.glob("*.jpg"))) == 10000):
        print(f"[EXTRACT] Giải nén {ac_tgz} ...")
        with tarfile.open(ac_tgz, "r:gz") as tf:
            tf.extractall(data_dir / "fgvc-aircraft")


def prepare_flowers102(
    data_dir: Path,
    splits_dir: Path,
    supports_dir: Path,
    protocol: dict[str, Any],
    verify_images: bool = False,
) -> dict[str, Any]:
    fl_dir = data_dir / "flowers-102"
    coop_json = fl_dir / "split_zhou_OxfordFlowers.json"
    lbl_mat_path = fl_dir / "imagelabels.mat"
    setid_mat_path = fl_dir / "setid.mat"

    assert coop_json.exists(), f"Thiếu {coop_json}"
    assert lbl_mat_path.exists(), f"Thiếu {lbl_mat_path}"
    assert setid_mat_path.exists(), f"Thiếu {setid_mat_path}"

    coop_data = json.loads(coop_json.read_text(encoding="utf-8"))
    mat_labels = (loadmat(lbl_mat_path, squeeze_me=True)["labels"] - 1).tolist()
    setids = loadmat(setid_mat_path, squeeze_me=True)
    oxford_orig_counts = {
        "train": int(len(setids["trnid"])),
        "val": int(len(setids["valid"])),
        "test": int(len(setids["tstid"])),
    }

    val_shots = int(protocol["splits"]["validation"]["shots_per_class"])
    val_seed = int(protocol["splits"]["validation"]["seed"])
    k_shots = [int(k) for k in protocol["splits"]["few_shot"]["k_shots"]]
    seeds = [int(s) for s in protocol["splits"]["few_shot"]["seeds"]]

    id_to_classname: dict[int, str] = {}
    split_records: dict[str, list[dict[str, Any]]] = {"train": [], "val_pool": [], "test": []}
    seen_ids_per_split: dict[str, set[str]] = defaultdict(set)

    key_map = {"train": "train", "val": "val_pool", "test": "test"}
    for coop_key, target_key in key_map.items():
        for im_rel, label_idx, cname in coop_data[coop_key]:
            fname = Path(im_rel).name
            stem = Path(fname).stem  # e.g. "image_00190"
            idx_1based = int(stem.split("_")[1])
            label_idx = int(label_idx)

            # Đối soát nhãn với imagelabels.mat gốc của VGG Oxford
            assert mat_labels[idx_1based - 1] == label_idx, (
                f"Lệch nhãn tại {fname}: CoOp={label_idx} != VGG={mat_labels[idx_1based - 1]}"
            )
            if label_idx in id_to_classname:
                assert id_to_classname[label_idx] == cname, f"Lệch tên lớp {label_idx}"
            else:
                id_to_classname[label_idx] = cname

            rel_path = f"flowers-102/jpg/{fname}"
            if verify_images:
                img_path = data_dir / rel_path
                assert img_path.exists() and img_path.stat().st_size > 0, f"Thiếu ảnh {img_path}"

            assert stem not in seen_ids_per_split[target_key], f"Trùng image_id {stem} trong {target_key}"
            seen_ids_per_split[target_key].add(stem)

            split_records[target_key].append(
                {
                    "image_id": stem,
                    "rel_path": rel_path,
                    "split": target_key,
                    "class_id": label_idx,
                    "class_name": cname,
                }
            )

    num_classes = len(id_to_classname)
    assert num_classes == 102, f"Flowers102 phải có 102 lớp, thực tế: {num_classes}"
    assert set(id_to_classname.keys()) == set(range(102))

    # Kiểm tra rỗng giao giữa train, val_pool và test
    assert seen_ids_per_split["train"].isdisjoint(seen_ids_per_split["val_pool"])
    assert seen_ids_per_split["train"].isdisjoint(seen_ids_per_split["test"])
    assert seen_ids_per_split["val_pool"].isdisjoint(seen_ids_per_split["test"])

    # Sắp xếp tất định theo (class_id, image_id) trước khi lấy mẫu
    for k in split_records:
        split_records[k].sort(key=lambda r: (r["class_id"], r["image_id"]))

    # Chọn Selected Validation cố định: 4 ảnh/lớp với seed=2026
    val_by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in split_records["val_pool"]:
        val_by_class[r["class_id"]].append(r)

    rng_val = random.Random(val_seed)
    selected_val: list[dict[str, Any]] = []
    for c in range(num_classes):
        candidates = sorted(val_by_class[c], key=lambda r: r["image_id"])
        assert len(candidates) >= val_shots, f"Lớp {c} không đủ {val_shots} ảnh val"
        chosen = rng_val.sample(candidates, val_shots)
        for item in sorted(chosen, key=lambda r: r["image_id"]):
            rec = dict(item)
            rec["split"] = "val"
            selected_val.append(rec)

    assert len(selected_val) == num_classes * val_shots == 408

    # Xuất splits/flowers102/
    out_split_dir = splits_dir / "flowers102"
    fields_split = ["image_id", "rel_path", "split", "class_id", "class_name"]
    write_csv(split_records["train"], fields_split, out_split_dir / "train.csv")
    write_csv(split_records["val_pool"], fields_split, out_split_dir / "val_pool.csv")
    write_csv(selected_val, fields_split, out_split_dir / "val.csv")
    write_csv(split_records["test"], fields_split, out_split_dir / "test.csv")

    classnames_list = [id_to_classname[c] for c in range(num_classes)]
    write_json(
        {
            "dataset": "flowers102",
            "split_protocol": "coop_split_zhou_OxfordFlowers",
            "num_classes": num_classes,
            "prompt_template": "a photo of a {class}, a type of flower.",
            "classes": classnames_list,
            "id_to_classname": {str(c): id_to_classname[c] for c in range(num_classes)},
        },
        out_split_dir / "classnames.json",
    )

    # Sinh supports/flowers102/ theo cơ chế lồng tiền tố (prefix-nested)
    train_by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in split_records["train"]:
        train_by_class[r["class_id"]].append(r)

    max_k = max(k_shots)
    for c in range(num_classes):
        assert len(train_by_class[c]) >= max_k, (
            f"Lớp {c} chỉ có {len(train_by_class[c])} ảnh train < {max_k}"
        )

    out_sup_dir = supports_dir / "flowers102"
    fields_sup = ["image_id", "rel_path", "k_shot", "seed", "shot_idx", "class_id", "class_name"]
    support_hashes: dict[str, Any] = {}

    for seed in seeds:
        rng_sup = random.Random(seed)
        permuted_by_class: dict[int, list[dict[str, Any]]] = {}
        for c in range(num_classes):
            items = sorted(train_by_class[c], key=lambda r: r["image_id"])
            perm = list(items)
            rng_sup.shuffle(perm)
            permuted_by_class[c] = perm

        prev_ids_by_class: dict[int, list[str]] = {}
        for k in sorted(k_shots):
            sup_rows: list[dict[str, Any]] = []
            for c in range(num_classes):
                chosen_k = permuted_by_class[c][:k]
                cur_ids = [x["image_id"] for x in chosen_k]
                if c in prev_ids_by_class:
                    prev_len = len(prev_ids_by_class[c])
                    assert cur_ids[:prev_len] == prev_ids_by_class[c], "Vi phạm prefix-nested!"
                prev_ids_by_class[c] = cur_ids

                for shot_idx, item in enumerate(chosen_k):
                    sup_rows.append(
                        {
                            "image_id": item["image_id"],
                            "rel_path": item["rel_path"],
                            "k_shot": k,
                            "seed": seed,
                            "shot_idx": shot_idx,
                            "class_id": item["class_id"],
                            "class_name": item["class_name"],
                        }
                    )

            fname = f"support_k{k}_s{seed}.csv"
            write_csv(sup_rows, fields_sup, out_sup_dir / fname)
            key = f"k{k}_s{seed}"
            support_hashes[key] = {
                "file": fname,
                "num_images": len(sup_rows),
                "sha256_image_ids": sha256_ids([r["image_id"] for r in sup_rows]),
                "sha256_file": sha256_file(out_sup_dir / fname),
            }

    tr_cnt = Counter(r["class_id"] for r in split_records["train"])
    vp_cnt = Counter(r["class_id"] for r in split_records["val_pool"])
    te_cnt = Counter(r["class_id"] for r in split_records["test"])

    split_meta = {
        "dataset": "flowers102",
        "source": "VGG Oxford 102 Flowers + CoOp split_zhou_OxfordFlowers.json",
        "oxford_original_split_counts": oxford_orig_counts,
        "num_classes": num_classes,
        "total_images": len(split_records["train"]) + len(split_records["val_pool"]) + len(split_records["test"]),
        "counts": {
            "train": len(split_records["train"]),
            "val_pool": len(split_records["val_pool"]),
            "selected_val": len(selected_val),
            "test": len(split_records["test"]),
        },
        "per_class_min_max": {
            "train": [min(tr_cnt.values()), max(tr_cnt.values())],
            "val_pool": [min(vp_cnt.values()), max(vp_cnt.values())],
            "selected_val": [val_shots, val_shots],
            "test": [min(te_cnt.values()), max(te_cnt.values())],
        },
        "validation_seed": val_seed,
        "validation_shots_per_class": val_shots,
        "sha256_image_ids": {
            "train": sha256_ids([r["image_id"] for r in split_records["train"]]),
            "val_pool": sha256_ids([r["image_id"] for r in split_records["val_pool"]]),
            "val": sha256_ids([r["image_id"] for r in selected_val]),
            "test": sha256_ids([r["image_id"] for r in split_records["test"]]),
        },
    }
    write_json(split_meta, out_split_dir / "split_meta.json")
    write_json(
        {
            "dataset": "flowers102",
            "k_shots": k_shots,
            "seeds": seeds,
            "prefix_nested": True,
            "supports": support_hashes,
        },
        out_sup_dir / "supports_meta.json",
    )
    return split_meta


def prepare_fgvc_aircraft(
    data_dir: Path,
    splits_dir: Path,
    supports_dir: Path,
    protocol: dict[str, Any],
    verify_images: bool = False,
) -> dict[str, Any]:
    ac_root = data_dir / "fgvc-aircraft" / "fgvc-aircraft-2013b" / "data"
    assert (ac_root / "variants.txt").exists(), f"Thiếu dữ liệu nhãn FGVC-Aircraft tại {ac_root}"

    variants = [ln.strip() for ln in (ac_root / "variants.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    families = [ln.strip() for ln in (ac_root / "families.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    manufacturers = [
        ln.strip() for ln in (ac_root / "manufacturers.txt").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]

    assert len(variants) == 100, f"Số lớp Variant phải là 100, thực tế {len(variants)}"
    assert len(families) == 70, f"Số lớp Family phải là 70, thực tế {len(families)}"
    assert len(manufacturers) == 30, f"Số lớp Manufacturer phải là 30, thực tế {len(manufacturers)}"

    var_to_id = {name: i for i, name in enumerate(variants)}
    fam_to_id = {name: i for i, name in enumerate(families)}
    mfg_to_id = {name: i for i, name in enumerate(manufacturers)}

    # Đọc bounding box (xmin, ymin, xmax, ymax)
    bboxes: dict[str, tuple[int, int, int, int]] = {}
    for ln in (ac_root / "images_box.txt").read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if not parts:
            continue
        img_id = parts[0]
        xmin, ymin, xmax, ymax = map(int, parts[1:5])
        bboxes[img_id] = (xmin, ymin, xmax, ymax)

    v2f_set: dict[str, set[str]] = defaultdict(set)
    f2m_set: dict[str, set[str]] = defaultdict(set)
    v2m_set: dict[str, set[str]] = defaultdict(set)

    raw_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val_pool": [], "test": []}
    seen_ids_per_split: dict[str, set[str]] = defaultdict(set)

    split_file_map = {"train": "train", "val": "val_pool", "test": "test"}
    for vgg_split, target_key in split_file_map.items():
        id_order = [
            ln.strip()
            for ln in (ac_root / f"images_{vgg_split}.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        var_map = dict(
            ln.strip().split(" ", 1)
            for ln in (ac_root / f"images_variant_{vgg_split}.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
        fam_map = dict(
            ln.strip().split(" ", 1)
            for ln in (ac_root / f"images_family_{vgg_split}.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
        mfg_map = dict(
            ln.strip().split(" ", 1)
            for ln in (ac_root / f"images_manufacturer_{vgg_split}.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )

        assert set(id_order) == set(var_map.keys()) == set(fam_map.keys()) == set(mfg_map.keys()), (
            f"Lệch tập image_id giữa 3 tầng nhãn ở split {vgg_split}!"
        )

        for img_id in id_order:
            v_name = var_map[img_id]
            f_name = fam_map[img_id]
            m_name = mfg_map[img_id]

            assert v_name in var_to_id, f"Variant lạ: {v_name}"
            assert f_name in fam_to_id, f"Family lạ: {f_name}"
            assert m_name in mfg_to_id, f"Manufacturer lạ: {m_name}"

            v2f_set[v_name].add(f_name)
            f2m_set[f_name].add(m_name)
            v2m_set[v_name].add(m_name)

            rel_path = f"fgvc-aircraft/fgvc-aircraft-2013b/data/images/{img_id}.jpg"
            if verify_images:
                img_path = data_dir / rel_path
                assert img_path.exists() and img_path.stat().st_size > 0, f"Thiếu ảnh {img_path}"

            assert img_id not in seen_ids_per_split[target_key]
            seen_ids_per_split[target_key].add(img_id)
            xmin, ymin, xmax, ymax = bboxes[img_id]

            raw_splits[target_key].append(
                {
                    "image_id": img_id,
                    "rel_path": rel_path,
                    "split": target_key,
                    "variant_id": var_to_id[v_name],
                    "variant_name": v_name,
                    "family_id": fam_to_id[f_name],
                    "family_name": f_name,
                    "manufacturer_id": mfg_to_id[m_name],
                    "manufacturer_name": m_name,
                    "bbox_xmin": xmin,
                    "bbox_ymin": ymin,
                    "bbox_xmax": xmax,
                    "bbox_ymax": ymax,
                }
            )

    # Kiểm chứng cây phân cấp 3 tầng nghiêm ngặt (mỗi con thuộc đúng duy nhất 1 cha)
    for v_name, parents in v2f_set.items():
        assert len(parents) == 1, f"Variant {v_name} ánh xạ tới nhiều Family: {parents}"
    for f_name, parents in f2m_set.items():
        assert len(parents) == 1, f"Family {f_name} ánh xạ tới nhiều Manufacturer: {parents}"
    assert len(v2f_set) == 100 and len(f2m_set) == 70

    # Kiểm tra không giao image_id giữa train, val_pool và test
    assert seen_ids_per_split["train"].isdisjoint(seen_ids_per_split["val_pool"])
    assert seen_ids_per_split["train"].isdisjoint(seen_ids_per_split["test"])
    assert seen_ids_per_split["val_pool"].isdisjoint(seen_ids_per_split["test"])

    variant_to_family = {v: next(iter(v2f_set[v])) for v in variants}
    family_to_manufacturer = {f: next(iter(f2m_set[f])) for f in families}
    variant_to_manufacturer = {v: family_to_manufacturer[variant_to_family[v]] for v in variants}

    mfg_to_families: dict[str, list[str]] = {m: [] for m in manufacturers}
    for f in families:
        mfg_to_families[family_to_manufacturer[f]].append(f)

    fam_to_variants: dict[str, list[str]] = {f: [] for f in families}
    for v in variants:
        fam_to_variants[variant_to_family[v]].append(v)

    mfg_to_variants: dict[str, list[str]] = {m: [] for m in manufacturers}
    for v in variants:
        mfg_to_variants[variant_to_manufacturer[v]].append(v)

    hierarchy_obj = {
        "dataset": "fgvc_aircraft",
        "version": "2013b",
        "total_images": 10000,
        "copyright_banner_bottom_crop_px": 20,
        "levels": {
            "manufacturer": {
                "tier": 1,
                "num_classes": 30,
                "prompt_template": "a photo of an aircraft manufactured by {class}.",
                "classes": manufacturers,
                "class_to_id": mfg_to_id,
            },
            "family": {
                "tier": 2,
                "num_classes": 70,
                "prompt_template": "a photo of a {class}, a type of aircraft.",
                "classes": families,
                "class_to_id": fam_to_id,
            },
            "variant": {
                "tier": 3,
                "num_classes": 100,
                "prompt_template": "a photo of a {class}, a type of aircraft.",
                "classes": variants,
                "class_to_id": var_to_id,
            },
        },
        "parent_map_name": {
            "variant_to_family": variant_to_family,
            "family_to_manufacturer": family_to_manufacturer,
            "variant_to_manufacturer": variant_to_manufacturer,
        },
        "parent_map_id": {
            "variant_to_family_id": [fam_to_id[variant_to_family[v]] for v in variants],
            "family_to_manufacturer_id": [mfg_to_id[family_to_manufacturer[f]] for f in families],
            "variant_to_manufacturer_id": [mfg_to_id[variant_to_manufacturer[v]] for v in variants],
        },
        "children_map_name": {
            "manufacturer_to_families": mfg_to_families,
            "family_to_variants": fam_to_variants,
            "manufacturer_to_variants": mfg_to_variants,
        },
        "branching_stats": {
            "families_per_manufacturer_min_max": [
                min(len(v) for v in mfg_to_families.values()),
                max(len(v) for v in mfg_to_families.values()),
            ],
            "variants_per_family_min_max": [
                min(len(v) for v in fam_to_variants.values()),
                max(len(v) for v in fam_to_variants.values()),
            ],
            "variants_per_manufacturer_min_max": [
                min(len(v) for v in mfg_to_variants.values()),
                max(len(v) for v in mfg_to_variants.values()),
            ],
        },
    }

    # Sắp xếp tất định theo (variant_id, image_id) trước khi chọn Val & Support
    for k in raw_splits:
        raw_splits[k].sort(key=lambda r: (r["variant_id"], r["image_id"]))

    val_shots = int(protocol["splits"]["validation"]["shots_per_class"])
    val_seed = int(protocol["splits"]["validation"]["seed"])
    k_shots = [int(k) for k in protocol["splits"]["few_shot"]["k_shots"]]
    seeds = [int(s) for s in protocol["splits"]["few_shot"]["seeds"]]

    val_by_variant: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in raw_splits["val_pool"]:
        val_by_variant[r["variant_id"]].append(r)

    rng_val = random.Random(val_seed)
    selected_val: list[dict[str, Any]] = []
    selected_val_ids: set[str] = set()
    for v_id in range(100):
        candidates = sorted(val_by_variant[v_id], key=lambda r: r["image_id"])
        assert len(candidates) >= val_shots
        chosen = rng_val.sample(candidates, val_shots)
        for item in sorted(chosen, key=lambda r: r["image_id"]):
            rec = dict(item)
            rec["split"] = "val"
            selected_val.append(rec)
            selected_val_ids.add(rec["image_id"])

    assert len(selected_val) == 400

    # Tạo labels_all.csv (10.000 dòng)
    labels_all_rows: list[dict[str, Any]] = []
    for sp_key, vgg_name in [("train", "train"), ("val_pool", "val"), ("test", "test")]:
        for r in sorted(raw_splits[sp_key], key=lambda x: x["image_id"]):
            row = dict(r)
            row["split"] = vgg_name
            row["is_selected_val"] = 1 if (sp_key == "val_pool" and r["image_id"] in selected_val_ids) else 0
            labels_all_rows.append(row)

    assert len(labels_all_rows) == 10000

    out_split_dir = splits_dir / "fgvc_aircraft"
    fields_split = [
        "image_id",
        "rel_path",
        "split",
        "variant_id",
        "variant_name",
        "family_id",
        "family_name",
        "manufacturer_id",
        "manufacturer_name",
        "bbox_xmin",
        "bbox_ymin",
        "bbox_xmax",
        "bbox_ymax",
    ]
    fields_labels_all = [
        "image_id",
        "rel_path",
        "split",
        "is_selected_val",
        "variant_id",
        "variant_name",
        "family_id",
        "family_name",
        "manufacturer_id",
        "manufacturer_name",
        "bbox_xmin",
        "bbox_ymin",
        "bbox_xmax",
        "bbox_ymax",
    ]

    write_csv(raw_splits["train"], fields_split, out_split_dir / "train.csv")
    write_csv(raw_splits["val_pool"], fields_split, out_split_dir / "val_pool.csv")
    write_csv(selected_val, fields_split, out_split_dir / "val.csv")
    write_csv(raw_splits["test"], fields_split, out_split_dir / "test.csv")
    write_csv(labels_all_rows, fields_labels_all, out_split_dir / "labels_all.csv")
    write_csv(labels_all_rows, fields_labels_all, data_dir / "fgvc-aircraft" / "labels_all.csv")

    write_json(hierarchy_obj, out_split_dir / "aircraft_hierarchy.json")
    write_json(hierarchy_obj, data_dir / "fgvc-aircraft" / "aircraft_hierarchy.json")

    for level_name, cls_list, prompt_tpl in [
        ("variant", variants, "a photo of a {class}, a type of aircraft."),
        ("family", families, "a photo of a {class}, a type of aircraft."),
        ("manufacturer", manufacturers, "a photo of an aircraft manufactured by {class}."),
    ]:
        write_json(
            {
                "dataset": "fgvc_aircraft",
                "level": level_name,
                "num_classes": len(cls_list),
                "prompt_template": prompt_tpl,
                "classes": cls_list,
                "id_to_classname": {str(i): c for i, c in enumerate(cls_list)},
            },
            out_split_dir / f"classnames_{level_name}.json",
        )

    # Sinh supports/fgvc_aircraft/ theo cấp Variant (100xK ảnh), mang đồng thời cả 3 nhãn
    train_by_variant: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in raw_splits["train"]:
        train_by_variant[r["variant_id"]].append(r)

    max_k = max(k_shots)
    for v_id in range(100):
        assert len(train_by_variant[v_id]) >= max_k

    out_sup_dir = supports_dir / "fgvc_aircraft"
    fields_sup = [
        "image_id",
        "rel_path",
        "k_shot",
        "seed",
        "shot_idx",
        "variant_id",
        "variant_name",
        "family_id",
        "family_name",
        "manufacturer_id",
        "manufacturer_name",
    ]
    support_hashes: dict[str, Any] = {}

    for seed in seeds:
        rng_sup = random.Random(seed)
        permuted_by_variant: dict[int, list[dict[str, Any]]] = {}
        for v_id in range(100):
            items = sorted(train_by_variant[v_id], key=lambda r: r["image_id"])
            perm = list(items)
            rng_sup.shuffle(perm)
            permuted_by_variant[v_id] = perm

        prev_ids_by_variant: dict[int, list[str]] = {}
        for k in sorted(k_shots):
            sup_rows: list[dict[str, Any]] = []
            for v_id in range(100):
                chosen_k = permuted_by_variant[v_id][:k]
                cur_ids = [x["image_id"] for x in chosen_k]
                if v_id in prev_ids_by_variant:
                    prev_len = len(prev_ids_by_variant[v_id])
                    assert cur_ids[:prev_len] == prev_ids_by_variant[v_id], "Vi phạm prefix-nested!"
                prev_ids_by_variant[v_id] = cur_ids

                for shot_idx, item in enumerate(chosen_k):
                    sup_rows.append(
                        {
                            "image_id": item["image_id"],
                            "rel_path": item["rel_path"],
                            "k_shot": k,
                            "seed": seed,
                            "shot_idx": shot_idx,
                            "variant_id": item["variant_id"],
                            "variant_name": item["variant_name"],
                            "family_id": item["family_id"],
                            "family_name": item["family_name"],
                            "manufacturer_id": item["manufacturer_id"],
                            "manufacturer_name": item["manufacturer_name"],
                        }
                    )

            fname = f"support_k{k}_s{seed}.csv"
            write_csv(sup_rows, fields_sup, out_sup_dir / fname)
            fam_sup_cnt = Counter(r["family_id"] for r in sup_rows)
            mfg_sup_cnt = Counter(r["manufacturer_id"] for r in sup_rows)
            key = f"k{k}_s{seed}"
            support_hashes[key] = {
                "file": fname,
                "num_images": len(sup_rows),
                "sha256_image_ids": sha256_ids([r["image_id"] for r in sup_rows]),
                "sha256_file": sha256_file(out_sup_dir / fname),
                "per_level_min_max_shots": {
                    "variant": [k, k],
                    "family": [min(fam_sup_cnt.values()), max(fam_sup_cnt.values())],
                    "manufacturer": [min(mfg_sup_cnt.values()), max(mfg_sup_cnt.values())],
                },
            }

    def level_min_max(rows: list[dict[str, Any]], col: str, expected_n: int) -> list[int]:
        c = Counter(r[col] for r in rows)
        assert len(c) == expected_n
        return [min(c.values()), max(c.values())]

    split_meta = {
        "dataset": "fgvc_aircraft",
        "version": "2013b",
        "source": "VGG Oxford FGVC-Aircraft 2013b official annotations",
        "num_classes": {"manufacturer": 30, "family": 70, "variant": 100},
        "total_images": 10000,
        "copyright_banner_bottom_crop_px": 20,
        "counts": {
            "train": len(raw_splits["train"]),
            "val_pool": len(raw_splits["val_pool"]),
            "selected_val": len(selected_val),
            "test": len(raw_splits["test"]),
        },
        "per_class_min_max": {
            "variant": {
                "train": level_min_max(raw_splits["train"], "variant_id", 100),
                "val_pool": level_min_max(raw_splits["val_pool"], "variant_id", 100),
                "selected_val": level_min_max(selected_val, "variant_id", 100),
                "test": level_min_max(raw_splits["test"], "variant_id", 100),
            },
            "family": {
                "train": level_min_max(raw_splits["train"], "family_id", 70),
                "val_pool": level_min_max(raw_splits["val_pool"], "family_id", 70),
                "selected_val": level_min_max(selected_val, "family_id", 70),
                "test": level_min_max(raw_splits["test"], "family_id", 70),
            },
            "manufacturer": {
                "train": level_min_max(raw_splits["train"], "manufacturer_id", 30),
                "val_pool": level_min_max(raw_splits["val_pool"], "manufacturer_id", 30),
                "selected_val": level_min_max(selected_val, "manufacturer_id", 30),
                "test": level_min_max(raw_splits["test"], "manufacturer_id", 30),
            },
        },
        "validation_seed": val_seed,
        "validation_shots_per_variant": val_shots,
        "sha256_image_ids": {
            "train": sha256_ids([r["image_id"] for r in raw_splits["train"]]),
            "val_pool": sha256_ids([r["image_id"] for r in raw_splits["val_pool"]]),
            "val": sha256_ids([r["image_id"] for r in selected_val]),
            "test": sha256_ids([r["image_id"] for r in raw_splits["test"]]),
        },
    }
    write_json(split_meta, out_split_dir / "split_meta.json")
    write_json(
        {
            "dataset": "fgvc_aircraft",
            "source_budget_level": "variant",
            "k_shots": k_shots,
            "seeds": seeds,
            "prefix_nested": True,
            "shared_image_ids_across_3_levels": True,
            "supports": support_hashes,
        },
        out_sup_dir / "supports_meta.json",
    )
    return split_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Chuẩn hóa dữ liệu Fine-grained (P3 - CV-09).")
    parser.add_argument("--protocol", type=Path, default=Path("configs/protocol.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--supports-dir", type=Path, default=Path("supports"))
    parser.add_argument("--verify-images", action="store_true", help="Kiểm tra sự tồn tại vật lý của từng file .jpg")
    args = parser.parse_args()

    protocol = yaml.safe_load(args.protocol.read_text(encoding="utf-8"))
    ensure_archives_extracted(args.data_dir)

    fl_meta = prepare_flowers102(
        args.data_dir, args.splits_dir, args.supports_dir, protocol, verify_images=args.verify_images
    )
    ac_meta = prepare_fgvc_aircraft(
        args.data_dir, args.splits_dir, args.supports_dir, protocol, verify_images=args.verify_images
    )

    # Đồng bộ bản sao aircraft_hierarchy.json & labels_all.csv vào thư mục bàn giao Project XLAV/Data/Fine-grained/
    handover_fine = Path("Project XLAV/Data/Fine-grained")
    if handover_fine.parent.exists():
        handover_fine.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.splits_dir / "fgvc_aircraft" / "aircraft_hierarchy.json", handover_fine / "aircraft_hierarchy.json")
        shutil.copy2(args.splits_dir / "fgvc_aircraft" / "labels_all.csv", handover_fine / "labels_all.csv")

    print("[OK] Flowers102:", json.dumps(fl_meta["counts"], ensure_ascii=False))
    print("     SHA256 val (408 ảnh):", fl_meta["sha256_image_ids"]["val"][:16] + "...")
    print("[OK] FGVC-Aircraft 2013b:", json.dumps(ac_meta["counts"], ensure_ascii=False))
    print("     SHA256 val (400 ảnh):", ac_meta["sha256_image_ids"]["val"][:16] + "...")
    print("[OK] Đã xuất đầy đủ splits/, supports/, aircraft_hierarchy.json và labels_all.csv!")


if __name__ == "__main__":
    main()
