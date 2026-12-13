"""Công cụ kiểm định tự động toàn bộ splits/ và supports/ cho Gate P3 (CV-07).

Phụ trách: Trương Minh Quốc Thái (24127537)
Tương thích đồng thời hai cấu trúc lưu trữ của nhóm:
  1) Nhánh Coarse (Hiển):
       - splits/{cifar10,caltech101,cifar10_1_v6}.csv
         (cột: image_id, path, label, class_name, split, hash)
       - supports/{dataset}_seed{s}_K{k}.csv
  2) Nhánh Fine (Khoa):
       - splits/{flowers102,fgvc_aircraft}/{train,val_pool,val,test}.csv + split_meta.json
       - supports/{flowers102,fgvc_aircraft}/support_k{K}_s{S}.csv + supports_meta.json
       - splits/fgvc_aircraft/aircraft_hierarchy.json & labels_all.csv

Cách chạy từ thư mục gốc dự án:
  python src/check_splits.py
  python src/check_splits.py --datasets cifar10 caltech101 cifar10_1_v6 flowers102 fgvc_aircraft
  python src/check_splits.py --write-hashes --log-out logs/check_splits_p3.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ALL_DATASETS = ("cifar10", "caltech101", "cifar10_1_v6", "flowers102", "fgvc_aircraft")
KS = (1, 2, 4, 8, 16)
SEEDS = (1, 2, 3)
EXPECTED_VAL_PER_CLASS = 4
MIN_TRAIN_PER_CLASS = 16


def sha256_lines(items: list[str]) -> str:
    return hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def detect_layout(splits_dir: Path, dataset: str) -> str:
    """Phát hiện layout của dataset: 'flat_csv' (Hiển) hoặc 'subdir_csv' (Khoa)."""
    if (splits_dir / f"{dataset}.csv").is_file():
        return "flat_csv"
    if (splits_dir / dataset).is_dir():
        return "subdir_csv"
    raise FileNotFoundError(
        f"Không tìm thấy dữ liệu split cho '{dataset}' tại {splits_dir / (dataset + '.csv')} "
        f"hoặc thư mục {splits_dir / dataset}"
    )


def load_dataset_splits(
    splits_dir: Path, dataset: str
) -> tuple[str, dict[str, list[dict[str, Any]]], dict[int, str]]:
    """Nạp thống nhất mọi split về cấu trúc chuẩn."""
    layout = detect_layout(splits_dir, dataset)
    splits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    id_to_name: dict[int, str] = {}

    if layout == "flat_csv":
        rows = read_csv(splits_dir / f"{dataset}.csv")
        for r in rows:
            lbl = int(r["label"])
            cname = r["class_name"].strip()
            sp = r["split"].strip()
            rec = {
                "image_id": r["image_id"].strip(),
                "path": r["path"].strip(),
                "label": lbl,
                "class_name": cname,
                "split": sp,
                "hash": r.get("hash", "").strip(),
            }
            splits[sp].append(rec)
            id_to_name.setdefault(lbl, cname)
    else:
        ds_dir = splits_dir / dataset
        is_aircraft = dataset == "fgvc_aircraft"
        for sp in ("train", "val_pool", "val", "test"):
            p = ds_dir / f"{sp}.csv"
            if not p.is_file():
                continue
            for r in read_csv(p):
                if is_aircraft:
                    lbl = int(r["variant_id"])
                    cname = r["variant_name"].strip()
                else:
                    lbl = int(r["class_id"])
                    cname = r["class_name"].strip()
                rec = {
                    "image_id": r["image_id"].strip(),
                    "path": r["rel_path"].strip(),
                    "label": lbl,
                    "class_name": cname,
                    "split": sp,
                    "hash": r.get("hash", "").strip(),
                }
                if is_aircraft:
                    rec["family_id"] = int(r["family_id"])
                    rec["family_name"] = r["family_name"].strip()
                    rec["manufacturer_id"] = int(r["manufacturer_id"])
                    rec["manufacturer_name"] = r["manufacturer_name"].strip()
                splits[sp].append(rec)
                id_to_name.setdefault(lbl, cname)

    return layout, dict(splits), dict(sorted(id_to_name.items()))


def find_support_csv(supports_dir: Path, dataset: str, k: int, seed: int) -> Path | None:
    """Tìm file support theo cả quy ước đặt tên của Hiển lẫn Khoa."""
    candidates = [
        supports_dir / f"{dataset}_seed{seed}_K{k}.csv",
        supports_dir / dataset / f"support_k{k}_s{seed}.csv",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _lookup_parent_id(mapping: Any, child_id: int) -> int | None:
    """Tra cứu ID cha từ cấu trúc list (chuẩn aircraft_hierarchy.json) hoặc dict."""
    if isinstance(mapping, list):
        if 0 <= child_id < len(mapping):
            return int(mapping[child_id])
        return None
    if isinstance(mapping, dict):
        if str(child_id) in mapping:
            return int(mapping[str(child_id)])
        if child_id in mapping:
            return int(mapping[child_id])
        return None
    return None


def check_one_dataset(
    root: Path,
    dataset: str,
    expected_classes: int | None = None,
    max_error_examples: int = 10,
) -> dict[str, Any]:
    splits_dir = root / "splits"
    supports_dir = root / "supports"
    errors: list[dict[str, Any]] = []
    warnings_list: list[str] = []

    layout, splits, id_to_name = load_dataset_splits(splits_dir, dataset)
    classnames = [id_to_name[i] for i in sorted(id_to_name)]
    classnames_hash = sha256_lines(classnames)

    def add_err(code: str, msg: str, image_ids: list[str] | None = None) -> None:
        item: dict[str, Any] = {"code": code, "message": msg}
        if image_ids:
            item["sample_image_ids"] = image_ids[:max_error_examples]
            item["total_affected"] = len(image_ids)
        errors.append(item)

    if not classnames:
        add_err("EMPTY_DATASET", f"Dataset '{dataset}' không có lớp hoặc không có dòng dữ liệu nào")
    if expected_classes is not None and len(classnames) != expected_classes:
        add_err("CLASS_COUNT", f"Số lớp thực tế={len(classnames)} != kỳ vọng={expected_classes}")
    if sorted(id_to_name.keys()) != list(range(len(id_to_name))):
        add_err("CLASS_ID_NON_CONTIGUOUS", f"label ID không liên tục 0..{len(id_to_name) - 1}")

    split_ids: dict[str, set[str]] = {}
    split_hashes: dict[str, str] = {}
    split_counts: dict[str, int] = {}

    for sp, rows in splits.items():
        ids = [r["image_id"] for r in rows]
        split_counts[sp] = len(ids)
        split_hashes[sp] = sha256_lines(ids)
        dups = [k for k, v in Counter(ids).items() if v > 1]
        if dups:
            add_err("DUPLICATE_IMAGE_ID", f"Split '{sp}' có {len(dups)} image_id trùng", dups)
        split_ids[sp] = set(ids)

    if dataset == "cifar10_1_v6":
        if set(splits.keys()) != {"test"}:
            add_err(
                "OOD_NON_TEST_SPLIT",
                f"CIFAR-10.1 v6 chỉ được phép có split 'test', gặp {list(splits.keys())}",
            )
        if split_counts.get("test", 0) != 2000:
            add_err(
                "OOD_TEST_COUNT",
                f"CIFAR-10.1 v6 phải có đúng 2000 ảnh test, gặp {split_counts.get('test', 0)}",
            )
    else:
        for a, b in (
            ("train", "val"),
            ("train", "test"),
            ("val", "test"),
            ("train", "val_pool"),
            ("val_pool", "test"),
        ):
            if a in split_ids and b in split_ids:
                inter = sorted(split_ids[a] & split_ids[b])
                if inter:
                    add_err("SPLIT_OVERLAP", f"Giao cắt image_id giữa '{a}' và '{b}'", inter)

        if layout == "subdir_csv" and "val" in split_ids and "val_pool" in split_ids:
            not_in_pool = sorted(split_ids["val"] - split_ids["val_pool"])
            if not_in_pool:
                add_err("VAL_NOT_IN_POOL", "val có image_id không thuộc val_pool", not_in_pool)
            vp_cnt = Counter(r["label"] for r in splits["val_pool"])
            low_vp = [c for c in range(len(classnames)) if vp_cnt.get(c, 0) < EXPECTED_VAL_PER_CLASS]
            if low_vp:
                add_err(
                    "LOW_VAL_POOL_PER_CLASS",
                    f"{len(low_vp)} lớp có < {EXPECTED_VAL_PER_CLASS} ảnh val_pool (ví dụ class_id={low_vp[:5]})",
                )

        if "train" in splits:
            tr_cnt = Counter(r["label"] for r in splits["train"])
            low_tr = [c for c in range(len(classnames)) if tr_cnt.get(c, 0) < MIN_TRAIN_PER_CLASS]
            if low_tr:
                add_err(
                    "LOW_TRAIN_PER_CLASS",
                    f"{len(low_tr)} lớp có < {MIN_TRAIN_PER_CLASS} ảnh train (ví dụ class_id={low_tr[:5]})",
                )
        else:
            add_err("MISSING_TRAIN", "Thiếu split 'train'")

        if "val" in splits:
            va_cnt = Counter(r["label"] for r in splits["val"])
            bad_va = [c for c in range(len(classnames)) if va_cnt.get(c, 0) != EXPECTED_VAL_PER_CLASS]
            if bad_va:
                add_err(
                    "BAD_VAL_PER_CLASS",
                    f"{len(bad_va)} lớp không có đúng {EXPECTED_VAL_PER_CLASS} ảnh selected val",
                )
        else:
            add_err("MISSING_VAL", "Thiếu split 'val' (selected validation 4 ảnh/lớp)")

    hash_to_splits: dict[str, set[str]] = defaultdict(set)
    hash_to_ids: dict[str, list[str]] = defaultdict(list)
    for sp in ("train", "val", "test"):
        for r in splits.get(sp, []):
            h = r.get("hash", "")
            if h:
                hash_to_splits[h].add(sp)
                hash_to_ids[h].append(f"{sp}:{r['image_id']}")
    cross_hash_ids = [",".join(hash_to_ids[h]) for h, sps in hash_to_splits.items() if len(sps) > 1]
    if cross_hash_ids:
        add_err(
            "CONTENT_HASH_LEAK",
            f"Phát hiện {len(cross_hash_ids)} mã băm nội dung ảnh trùng giữa các split",
            cross_hash_ids,
        )

    support_hashes: dict[str, str] = {}
    if dataset != "cifar10_1_v6" and "train" in split_ids:
        train_id_set = split_ids["train"]
        for seed in SEEDS:
            prev_by_cls: dict[int, list[str]] | None = None
            for k in KS:
                sp_path = find_support_csv(supports_dir, dataset, k, seed)
                if sp_path is None:
                    add_err("MISSING_SUPPORT", f"Thiếu file support cho {dataset} K={k} seed={seed}")
                    continue
                s_rows = read_csv(sp_path)
                if not s_rows:
                    add_err("SUPPORT_EMPTY", f"Support K={k} s={seed} bị rỗng (0 dòng): {sp_path.name}")
                    continue

                first_row = s_rows[0]
                if "image_id" not in first_row:
                    add_err("SUPPORT_SCHEMA", f"Support K={k} s={seed} thiếu cột 'image_id'")
                    continue

                if dataset == "fgvc_aircraft":
                    if "variant_id" not in first_row:
                        add_err("SUPPORT_SCHEMA", f"Support K={k} s={seed} thiếu cột 'variant_id'")
                        continue
                    lbl_col = "variant_id"
                elif "label" in first_row:
                    lbl_col = "label"
                elif "class_id" in first_row:
                    lbl_col = "class_id"
                else:
                    add_err(
                        "SUPPORT_SCHEMA",
                        f"Support K={k} s={seed} thiếu cột nhãn ('label'/'class_id'/'variant_id')",
                    )
                    continue

                s_ids = [r["image_id"].strip() for r in s_rows]
                support_hashes[f"k{k}_s{seed}"] = sha256_lines(s_ids)

                if len(s_ids) != len(set(s_ids)):
                    dups = [x for x, v in Counter(s_ids).items() if v > 1]
                    add_err("SUPPORT_DUP_ID", f"Support K={k} s={seed} có image_id trùng", dups)

                outside = sorted(set(s_ids) - train_id_set)
                if outside:
                    add_err("SUPPORT_OUTSIDE_TRAIN", f"Support K={k} s={seed} có ảnh ngoài tập train", outside)

                by_cls: dict[int, list[str]] = defaultdict(list)
                bad_lbl_ids: list[str] = []
                for r in s_rows:
                    raw_val = r.get(lbl_col, "")
                    try:
                        lbl_int = int(raw_val)
                    except (TypeError, ValueError):
                        bad_lbl_ids.append(r.get("image_id", "").strip() or "<unknown>")
                        continue
                    by_cls[lbl_int].append(r["image_id"].strip())
                if bad_lbl_ids:
                    add_err(
                        "SUPPORT_BAD_LABEL",
                        f"Support K={k} s={seed} có giá trị cột '{lbl_col}' không phải số nguyên",
                        bad_lbl_ids,
                    )
                    continue

                bad_k = [c for c in range(len(classnames)) if len(by_cls.get(c, [])) != k]
                if bad_k:
                    add_err("SUPPORT_CLASS_COUNT", f"Support K={k} s={seed}: {len(bad_k)} lớp không đủ đúng {k} ảnh")

                if prev_by_cls is not None:
                    broken_prefix: list[str] = []
                    for c, prev_ids in prev_by_cls.items():
                        cur_ids = by_cls.get(c, [])
                        if cur_ids[: len(prev_ids)] != prev_ids:
                            broken_prefix.append(f"class={c}")
                    if broken_prefix:
                        add_err(
                            "SUPPORT_NOT_PREFIX_NESTED",
                            f"Support K={k} s={seed} không bảo toàn tiền tố từ K nhỏ hơn",
                            broken_prefix,
                        )
                prev_by_cls = by_cls

    hierarchy_info: dict[str, Any] = {}
    if dataset == "fgvc_aircraft":
        hier_path = splits_dir / "fgvc_aircraft" / "aircraft_hierarchy.json"
        if not hier_path.is_file():
            add_err("MISSING_HIERARCHY", f"Thiếu {hier_path}")
        else:
            hier = json.loads(hier_path.read_text(encoding="utf-8"))
            v2f = hier["parent_map_name"]["variant_to_family"]
            f2m = hier["parent_map_name"]["family_to_manufacturer"]
            v2m = hier["parent_map_name"].get("variant_to_manufacturer", {})

            parent_id_block = hier.get("parent_map_id", {})
            v2f_id = parent_id_block.get("variant_to_family_id", parent_id_block.get("variant_to_family"))
            f2m_id = parent_id_block.get("family_to_manufacturer_id", parent_id_block.get("family_to_manufacturer"))
            v2m_id = parent_id_block.get("variant_to_manufacturer_id", parent_id_block.get("variant_to_manufacturer"))

            v_cls = hier["levels"]["variant"]["classes"]
            f_cls = hier["levels"]["family"]["classes"]
            m_cls = hier["levels"]["manufacturer"]["classes"]
            hierarchy_info = {
                "variant_classes": len(v_cls),
                "family_classes": len(f_cls),
                "manufacturer_classes": len(m_cls),
                "variant_hash": sha256_lines(v_cls),
                "family_hash": sha256_lines(f_cls),
                "manufacturer_hash": sha256_lines(m_cls),
            }
            if (len(v_cls), len(f_cls), len(m_cls)) != (100, 70, 30):
                add_err("HIERARCHY_SIZE", f"Cây Aircraft sai kích thước: {(len(v_cls), len(f_cls), len(m_cls))}")
            if v2f_id is None or f2m_id is None:
                add_err(
                    "HIERARCHY_MISSING_ID_MAP",
                    "aircraft_hierarchy.json thiếu bảng ánh xạ ID ('variant_to_family_id' / 'family_to_manufacturer_id')",
                )

            bad_hier_ids: list[str] = []
            for sp in ("train", "val_pool", "val", "test"):
                for r in splits.get(sp, []):
                    vid, fid, mid = r["label"], r["family_id"], r["manufacturer_id"]
                    vn, fn, mn = r["class_name"], r["family_name"], r["manufacturer_name"]

                    # 1. Đối chiếu ánh xạ tên cha-con
                    if v2f.get(vn) != fn or f2m.get(fn) != mn or (v2m and v2m.get(vn) != mn):
                        bad_hier_ids.append(r["image_id"])
                        continue

                    # 2. Đối chiếu cặp (id <-> name) với danh sách classes của từng tầng
                    if not (0 <= vid < len(v_cls) and v_cls[vid] == vn):
                        bad_hier_ids.append(r["image_id"])
                        continue
                    if not (0 <= fid < len(f_cls) and f_cls[fid] == fn):
                        bad_hier_ids.append(r["image_id"])
                        continue
                    if not (0 <= mid < len(m_cls) and m_cls[mid] == mn):
                        bad_hier_ids.append(r["image_id"])
                        continue

                    # 3. Đối chiếu ánh xạ ID cha-con trong parent_map_id (list hoặc dict)
                    if v2f_id is not None and _lookup_parent_id(v2f_id, vid) != fid:
                        bad_hier_ids.append(r["image_id"])
                        continue
                    if f2m_id is not None and _lookup_parent_id(f2m_id, fid) != mid:
                        bad_hier_ids.append(r["image_id"])
                        continue
                    if v2m_id is not None and _lookup_parent_id(v2m_id, vid) != mid:
                        bad_hier_ids.append(r["image_id"])
                        continue

            if bad_hier_ids:
                add_err("HIERARCHY_MISMATCH", "Ảnh Aircraft vi phạm ánh xạ cây 3 cấp (tên hoặc ID)", bad_hier_ids)

    return {
        "dataset": dataset,
        "layout": layout,
        "status": "PASS" if not errors else "FAIL",
        "num_classes": len(classnames),
        "classnames_hash": classnames_hash,
        "split_counts": split_counts,
        "split_hashes": split_hashes,
        "support_hashes": support_hashes,
        "hierarchy": hierarchy_info,
        "warnings": warnings_list,
        "errors": errors,
    }


def check_cifar_ood_cross(root: Path) -> list[dict[str, Any]]:
    """Kiểm tra chéo CIFAR-10 và CIFAR-10.1 v6: khớp 10 lớp theo đúng thứ tự và không trùng hash pixel."""
    errs: list[dict[str, Any]] = []
    p10 = root / "splits" / "cifar10.csv"
    p101 = root / "splits" / "cifar10_1_v6.csv"
    if not (p10.is_file() and p101.is_file()):
        return errs

    _, s10, map10 = load_dataset_splits(root / "splits", "cifar10")
    _, s101, map101 = load_dataset_splits(root / "splits", "cifar10_1_v6")
    if map10 != map101:
        errs.append({"code": "OOD_CLASS_ORDER_MISMATCH", "message": f"Lệch thứ tự nhãn: {map10} != {map101}"})

    h10 = {r["hash"] for rows in s10.values() for r in rows if r.get("hash")}
    overlap = [r["image_id"] for r in s101.get("test", []) if r.get("hash") in h10]
    if overlap:
        errs.append(
            {
                "code": "OOD_PIXEL_OVERLAP",
                "message": f"Phát hiện {len(overlap)} ảnh CIFAR-10.1 v6 trùng hash pixel với CIFAR-10",
                "sample_image_ids": overlap[:10],
            }
        )
    return errs


def _collect_target_hashes(reports: dict[str, dict[str, Any]]) -> dict[tuple[str, str], str]:
    target: dict[tuple[str, str], str] = {}
    for ds_name, rep in reports.items():
        if ds_name == "fgvc_aircraft" and rep.get("hierarchy"):
            for lv in ("variant", "family", "manufacturer"):
                h = rep["hierarchy"].get(f"{lv}_hash")
                if h:
                    target[(ds_name, lv)] = h
        elif rep.get("classnames_hash"):
            target[(ds_name, "default")] = rep["classnames_hash"]
    return target


def update_prompts_yaml_hashes(prompts_path: Path, reports: dict[str, dict[str, Any]]) -> int:
    """Cập nhật trực tiếp các dòng `classnames_hash:` trong configs/prompts.yaml,
    bảo toàn tuyệt đối chú thích (comments), thứ tự khóa và định dạng gốc.
    """
    targets = _collect_target_hashes(reports)
    if not targets:
        return 0

    raw_text = prompts_path.read_text(encoding="utf-8")
    lines = raw_text.splitlines(keepends=True)

    in_datasets = False
    current_ds: str | None = None
    in_levels = False
    current_level: str | None = None
    updated_count = 0

    hash_line_re = re.compile(r"^(?P<prefix>\s*classnames_hash:\s*)(?P<val>[^#\r\n]*?)(?P<suffix>\s*(?:#.*)?)(?P<eol>\r?\n?)$")
    key_re = re.compile(r"^(?P<indent>\s*)(?P<key>[A-Za-z0-9_]+):\s*(?:#.*)?$")

    out_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            out_lines.append(line)
            continue

        indent = len(line) - len(line.lstrip(" "))
        m_key = key_re.match(line.rstrip("\r\n"))

        if indent == 0 and m_key:
            in_datasets = m_key.group("key") == "datasets"
            current_ds = None
            in_levels = False
            current_level = None
            out_lines.append(line)
            continue

        if in_datasets:
            if indent == 2 and m_key:
                current_ds = m_key.group("key")
                in_levels = False
                current_level = None
                out_lines.append(line)
                continue
            if current_ds and indent == 4 and m_key:
                in_levels = m_key.group("key") == "levels"
                current_level = None
                out_lines.append(line)
                continue
            if in_levels and indent == 6 and m_key:
                current_level = m_key.group("key")
                out_lines.append(line)
                continue
            if current_ds and current_level and indent == 8:
                m_hash = hash_line_re.match(line)
                if m_hash and (current_ds, current_level) in targets:
                    new_hash = targets[(current_ds, current_level)]
                    suffix = m_hash.group("suffix")
                    eol = m_hash.group("eol")
                    new_line = f'{m_hash.group("prefix")}"{new_hash}"{suffix}{eol}'
                    out_lines.append(new_line)
                    updated_count += 1
                    continue

        out_lines.append(line)

    prompts_path.write_text("".join(out_lines), encoding="utf-8")
    return updated_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Kiểm định toàn bộ splits/ và supports/ cho Gate P3.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="Thư mục gốc dự án")
    parser.add_argument("--datasets", nargs="+", default=list(ALL_DATASETS), choices=list(ALL_DATASETS))
    parser.add_argument("--prompts", type=Path, default=None, help="Đường dẫn configs/prompts.yaml")
    parser.add_argument("--log-out", type=Path, default=None, help="Xuất log JSON kiểm định")
    parser.add_argument(
        "--write-hashes",
        action="store_true",
        help="Cập nhật classnames_hash vào configs/prompts.yaml (giữ nguyên comment gốc)",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    prompts_path = args.prompts or (root / "configs" / "prompts.yaml")
    expected_map = {"cifar10": 10, "cifar10_1_v6": 10, "caltech101": 100, "flowers102": 102, "fgvc_aircraft": 100}

    reports: dict[str, dict[str, Any]] = {}
    any_fail = False

    print(f"=== KIỂM ĐỊNH DỮ LIỆU P3 (root={root}) ===")
    for ds in args.datasets:
        try:
            rep = check_one_dataset(root, ds, expected_classes=expected_map.get(ds))
        except FileNotFoundError as exc:
            rep = {"dataset": ds, "status": "MISSING", "errors": [{"code": "NOT_FOUND", "message": str(exc)}]}
        reports[ds] = rep
        status = rep["status"]
        if status != "PASS":
            any_fail = True
        print(f"[{status:7s}] {ds:14s} | classes={rep.get('num_classes', '-')} | splits={rep.get('split_counts', {})}")
        for err in rep.get("errors", []):
            sample = f" | sample_ids={err['sample_image_ids']}" if "sample_image_ids" in err else ""
            print(f"          - {err['code']}: {err['message']}{sample}")

    cross_errs = check_cifar_ood_cross(root)
    if cross_errs:
        any_fail = True
        for err in cross_errs:
            print(f"[FAIL   ] cifar10<->10.1 | {err['code']}: {err['message']}")

    summary = {"overall_status": "PASS" if not any_fail else "FAIL", "datasets": reports, "cross_checks": cross_errs}

    if args.log_out is not None:
        args.log_out.parent.mkdir(parents=True, exist_ok=True)
        args.log_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[LOG] Đã ghi báo cáo kiểm định tại: {args.log_out}")

    if args.write_hashes and prompts_path.is_file() and not any_fail:
        n_updated = update_prompts_yaml_hashes(prompts_path, reports)
        print(f"[OK] Đã cập nhật {n_updated} giá trị classnames_hash (bảo toàn comment) vào: {prompts_path}")

    return 0 if not any_fail else 1


if __name__ == "__main__":
    sys.exit(main())
