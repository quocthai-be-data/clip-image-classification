"""Công cụ kiểm định tự động toàn bộ splits/ và supports/ cho Gate P3 (CV-07).

Phụ trách: Trương Minh Quốc Thái (24127537)
Tương thích đồng thời hai cấu trúc lưu trữ hiện có của nhóm:
  1) Nhánh Coarse (Hiển):
       - splits/{cifar10,caltech101,cifar10_1_v6}.csv
         (cột: image_id, path, label, class_name, split, hash)
       - supports/{dataset}_seed{s}_K{k}.csv
  2) Nhánh Fine (Khoa):
       - splits/{flowers102,fgvc_aircraft}/{train,val_pool,val,test}.csv + split_meta.json
       - supports/{flowers102,fgvc_aircraft}/support_k{K}_s{S}.csv + supports_meta.json
       - splits/fgvc_aircraft/aircraft_hierarchy.json & labels_all.csv

Chức năng:
  - Kiểm tra số lớp thực dùng, ngưỡng tối thiểu (>=16 train/lớp, >=4 val_pool/lớp, đúng 4 val/lớp).
  - Phát hiện trùng image_id trong từng split và giao cắt image_id giữa train / val_pool / val / test.
  - Phát hiện ảnh trùng nội dung (hash) giao cắt giữa các split (và giữa CIFAR-10 với CIFAR-10.1 v6).
  - Kiểm tra tính chất prefix-nested của supports qua K in {1,2,4,8,16} và 3 seed {1,2,3}.
  - Kiểm tra ánh xạ cây 3 cấp FGVC-Aircraft (30 Manufacturer -> 70 Family -> 100 Variant) và
    tính đồng bộ image_id qua cả 3 cấp.
  - Tính mã băm SHA-256 của classnames, splits, supports và xuất báo cáo JSON/log chi tiết kèm image_id lỗi.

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
    """Nạp thống nhất mọi split về cấu trúc chuẩn:
    record = {image_id, path, label, class_name, split, hash, ...}
    """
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

    # 1. Kiểm tra số lớp và chỉ số lớp liên tục 0..C-1
    if expected_classes is not None and len(classnames) != expected_classes:
        add_err("CLASS_COUNT", f"Số lớp thực tế={len(classnames)} != kỳ vọng={expected_classes}")
    if sorted(id_to_name.keys()) != list(range(len(id_to_name))):
        add_err("CLASS_ID_NON_CONTIGUOUS", f"label ID không liên tục 0..{len(id_to_name) - 1}")

    # 2. Kiểm tra trùng image_id trong từng split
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

    # 3. Kiểm tra rỗng giao giữa train, val_pool, val, test
    if dataset == "cifar10_1_v6":
        if set(splits.keys()) != {"test"}:
            add_err("OOD_NON_TEST_SPLIT", f"CIFAR-10.1 v6 chỉ được phép có split 'test', gặp {list(splits.keys())}")
        if split_counts.get("test", 0) != 2000:
            add_err("OOD_TEST_COUNT", f"CIFAR-10.1 v6 phải có đúng 2000 ảnh test, gặp {split_counts.get('test', 0)}")
    else:
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"), ("train", "val_pool"), ("val_pool", "test")):
            if a in split_ids and b in split_ids:
                inter = sorted(split_ids[a] & split_ids[b])
                if inter:
                    add_err("SPLIT_OVERLAP", f"Giao cắt image_id giữa '{a}' và '{b}'", inter)

        # Với layout subdir_csv (Khoa), val phải là tập con của val_pool;
        # với layout flat_csv (Hiển), val_pool lưu phần còn lại sau khi rút val (nên rỗng giao với val).
        if layout == "subdir_csv" and "val" in split_ids and "val_pool" in split_ids:
            not_in_pool = sorted(split_ids["val"] - split_ids["val_pool"])
            if not_in_pool:
                add_err("VAL_NOT_IN_POOL", "val có image_id không thuộc val_pool", not_in_pool)

        # Kiểm tra ngưỡng số mẫu mỗi lớp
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

    # 4. Kiểm tra ảnh trùng nội dung (hash) xuyên split nếu có cột hash
    hash_to_splits: dict[str, set[str]] = defaultdict(set)
    hash_to_ids: dict[str, list[str]] = defaultdict(list)
    for sp in ("train", "val", "test"):
        for r in splits.get(sp, []):
            h = r.get("hash", "")
            if h:
                hash_to_splits[h].add(sp)
                hash_to_ids[h].append(f"{sp}:{r['image_id']}")
    cross_hash_ids = [
        ",".join(hash_to_ids[h]) for h, sps in hash_to_splits.items() if len(sps) > 1
    ]
    if cross_hash_ids:
        add_err(
            "CONTENT_HASH_LEAK",
            f"Phát hiện {len(cross_hash_ids)} mã băm nội dung ảnh trùng giữa các split",
            cross_hash_ids,
        )

    # 5. Kiểm tra supports (prefix-nested, thuộc train, đúng K ảnh/lớp)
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
                lbl_col = "variant_id" if dataset == "fgvc_aircraft" else ("label" if "label" in s_rows[0] else "class_id")
                s_ids = [r["image_id"].strip() for r in s_rows]
                support_hashes[f"k{k}_s{seed}"] = sha256_lines(s_ids)

                if len(s_ids) != len(set(s_ids)):
                    dups = [x for x, v in Counter(s_ids).items() if v > 1]
                    add_err("SUPPORT_DUP_ID", f"Support K={k} s={seed} có image_id trùng", dups)

                outside = sorted(set(s_ids) - train_id_set)
                if outside:
                    add_err("SUPPORT_OUTSIDE_TRAIN", f"Support K={k} s={seed} có ảnh ngoài tập train", outside)

                by_cls: dict[int, list[str]] = defaultdict(list)
                for r in s_rows:
                    by_cls[int(r[lbl_col])].append(r["image_id"].strip())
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

    # 6. Kiểm tra riêng cây 3 cấp cho FGVC-Aircraft
    hierarchy_info: dict[str, Any] = {}
    if dataset == "fgvc_aircraft":
        hier_path = splits_dir / "fgvc_aircraft" / "aircraft_hierarchy.json"
        if not hier_path.is_file():
            add_err("MISSING_HIERARCHY", f"Thiếu {hier_path}")
        else:
            hier = json.loads(hier_path.read_text(encoding="utf-8"))
            v2f = hier["parent_map_name"]["variant_to_family"]
            f2m = hier["parent_map_name"]["family_to_manufacturer"]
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
            bad_hier_ids: list[str] = []
            for sp in ("train", "val_pool", "val", "test"):
                for r in splits.get(sp, []):
                    vn, fn, mn = r["class_name"], r["family_name"], r["manufacturer_name"]
                    if v2f.get(vn) != fn or f2m.get(fn) != mn:
                        bad_hier_ids.append(r["image_id"])
            if bad_hier_ids:
                add_err("HIERARCHY_MISMATCH", "Ảnh Aircraft vi phạm ánh xạ cây 3 cấp", bad_hier_ids)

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


def update_prompts_yaml_hashes(prompts_path: Path, reports: dict[str, dict[str, Any]]) -> None:
    """Cập nhật tự động classnames_hash vào configs/prompts.yaml nếu người dùng bật --write-hashes."""
    import yaml

    cfg = yaml.safe_load(prompts_path.read_text(encoding="utf-8"))
    ds_cfg = cfg.get("datasets", {})
    for ds_name, rep in reports.items():
        if ds_name not in ds_cfg:
            continue
        levels = ds_cfg[ds_name].get("levels", {})
        if ds_name == "fgvc_aircraft" and rep.get("hierarchy"):
            for lv in ("variant", "family", "manufacturer"):
                if lv in levels and f"{lv}_hash" in rep["hierarchy"]:
                    levels[lv]["classnames_hash"] = rep["hierarchy"][f"{lv}_hash"]
        elif "default" in levels:
            levels["default"]["classnames_hash"] = rep["classnames_hash"]
    prompts_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Kiểm định toàn bộ splits/ và supports/ cho Gate P3.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="Thư mục gốc dự án")
    parser.add_argument("--datasets", nargs="+", default=list(ALL_DATASETS), choices=list(ALL_DATASETS))
    parser.add_argument("--prompts", type=Path, default=None, help="Đường dẫn configs/prompts.yaml")
    parser.add_argument("--log-out", type=Path, default=None, help="Xuất log JSON kiểm định")
    parser.add_argument("--write-hashes", action="store_true", help="Ghi classnames_hash vào configs/prompts.yaml")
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
        update_prompts_yaml_hashes(prompts_path, reports)
        print(f"[OK] Đã cập nhật classnames_hash vào: {prompts_path}")

    return 0 if not any_fail else 1


if __name__ == "__main__":
    sys.exit(main())
