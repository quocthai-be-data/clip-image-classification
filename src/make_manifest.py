"""
Sinh khóa thực nghiệm chuẩn hóa cho đồ án CLIP Few-Shot:
- results/manifest.csv: 124 bản ghi nền (62 Coarse + 62 Fine)
- results/challenge_manifest.csv: 57 bản ghi bổ sung (19 T2 OOD + 38 T3 Phân cấp)

Chạy từ thư mục gốc đồ án:
    python src/make_manifest.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import yaml

FIELDNAMES = [
    "run_id",
    "suite",
    "challenge_id",
    "group",
    "dataset",
    "label_level",
    "method",
    "k_shot",
    "seed",
    "source_run_id",
    "status",
]


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_run_id(
    prefix: str,
    dataset: str,
    label_level: str,
    method: str,
    k_shot: int,
    seed: int,
) -> str:
    return f"{prefix}__{dataset}__{label_level}__{method}__k{k_shot}__s{seed}"


def build_baseline_rows(
    protocol: dict[str, Any], use_fallback: bool = False
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str, int, int], str]]:
    """Sinh 124 khóa nền (62 Coarse trước, 62 Fine sau)."""
    k_shots = (
        protocol["splits"]["few_shot"]["fallback_k_shots"]
        if use_fallback
        else protocol["splits"]["few_shot"]["k_shots"]
    )
    seeds = protocol["splits"]["few_shot"]["seeds"]
    few_shot_methods = ["linear_probe", "tip_adapter"]

    rows: list[dict[str, Any]] = []
    lookup: dict[tuple[str, str, str, int, int], str] = {}

    for group in ("coarse", "fine"):
        for ds_cfg in protocol["datasets"][group]:
            dataset = ds_cfg["name"]
            level = ds_cfg["default_level"]

            # Zero-shot (k_shot=0, seed=0)
            zs_id = make_run_id("base", dataset, level, "zero_shot", 0, 0)
            rows.append(
                {
                    "run_id": zs_id,
                    "suite": "baseline",
                    "challenge_id": "T1",
                    "group": group,
                    "dataset": dataset,
                    "label_level": level,
                    "method": "zero_shot",
                    "k_shot": 0,
                    "seed": 0,
                    "source_run_id": "",
                    "status": "todo",
                }
            )
            lookup[(dataset, level, "zero_shot", 0, 0)] = zs_id

            # Few-shot (Linear Probe & Tip-Adapter)
            for method in few_shot_methods:
                for k in k_shots:
                    for seed in seeds:
                        rid = make_run_id("base", dataset, level, method, k, seed)
                        rows.append(
                            {
                                "run_id": rid,
                                "suite": "baseline",
                                "challenge_id": "T1",
                                "group": group,
                                "dataset": dataset,
                                "label_level": level,
                                "method": method,
                                "k_shot": k,
                                "seed": seed,
                                "source_run_id": "",
                                "status": "todo",
                            }
                        )
                        lookup[(dataset, level, method, k, seed)] = rid

    return rows, lookup


def build_challenge_rows(
    challenges_cfg: dict[str, Any],
    baseline_lookup: dict[tuple[str, str, str, int, int], str],
) -> list[dict[str, Any]]:
    """Sinh 57 khóa bổ sung: 19 OOD (T2) + 38 nhãn cấp cha Aircraft (T3)."""
    rows: list[dict[str, Any]] = []
    ch = challenges_cfg["challenges"]

    # 1. Nhánh T2: OOD Shift (CIFAR-10 -> CIFAR-10.1 v6)
    t2 = ch["T2_ood_shift"]
    src_ds = t2["source_dataset"]
    tgt_ds = t2["target_dataset"]
    t2_suite = t2["suite"]

    rows.append(
        {
            "run_id": make_run_id("t2", tgt_ds, "default", "zero_shot", 0, 0),
            "suite": t2_suite,
            "challenge_id": "T2",
            "group": "ood",
            "dataset": tgt_ds,
            "label_level": "default",
            "method": "zero_shot",
            "k_shot": 0,
            "seed": 0,
            "source_run_id": baseline_lookup[(src_ds, "default", "zero_shot", 0, 0)],
            "status": "todo",
        }
    )

    for method in ("linear_probe", "tip_adapter"):
        for k in t2["k_shots"]:
            for seed in t2["seeds"]:
                rows.append(
                    {
                        "run_id": make_run_id("t2", tgt_ds, "default", method, k, seed),
                        "suite": t2_suite,
                        "challenge_id": "T2",
                        "group": "ood",
                        "dataset": tgt_ds,
                        "label_level": "default",
                        "method": method,
                        "k_shot": k,
                        "seed": seed,
                        "source_run_id": baseline_lookup[(src_ds, "default", method, k, seed)],
                        "status": "todo",
                    }
                )

    # 2. Nhánh T3: Nhãn phân cấp 3 tầng trên FGVC-Aircraft
    t3 = ch["T3_hierarchical_labels"]
    ac_ds = t3["dataset"]
    src_level = t3["source_budget_level"]  # "variant"
    t3_suite = t3["suite"]

    for target_level in t3["target_levels"]:  # ["family", "manufacturer"]
        rows.append(
            {
                "run_id": make_run_id("t3", ac_ds, target_level, "zero_shot", 0, 0),
                "suite": t3_suite,
                "challenge_id": "T3",
                "group": "fine",
                "dataset": ac_ds,
                "label_level": target_level,
                "method": "zero_shot",
                "k_shot": 0,
                "seed": 0,
                "source_run_id": baseline_lookup[(ac_ds, src_level, "zero_shot", 0, 0)],
                "status": "todo",
            }
        )

        for method in ("linear_probe", "tip_adapter"):
            for k in t3["k_shots"]:
                for seed in t3["seeds"]:
                    rows.append(
                        {
                            "run_id": make_run_id(
                                "t3", ac_ds, target_level, method, k, seed
                            ),
                            "suite": t3_suite,
                            "challenge_id": "T3",
                            "group": "fine",
                            "dataset": ac_ds,
                            "label_level": target_level,
                            "method": method,
                            "k_shot": k,
                            "seed": seed,
                            "source_run_id": baseline_lookup[
                                (ac_ds, src_level, method, k, seed)
                            ],
                            "status": "todo",
                        }
                    )

    return rows


def validate_manifests(
    baseline_rows: list[dict[str, Any]],
    challenge_rows: list[dict[str, Any]],
    use_fallback: bool = False,
) -> None:
    expected_base = 76 if use_fallback else 124
    expected_chal = 57

    assert len(baseline_rows) == expected_base, (
        f"Sai số lượng baseline: {len(baseline_rows)} != {expected_base}"
    )
    assert len(challenge_rows) == expected_chal, (
        f"Sai số lượng challenge: {len(challenge_rows)} != {expected_chal}"
    )

    base_map = {r["run_id"]: r for r in baseline_rows}
    chal_map = {r["run_id"]: r for r in challenge_rows}
    all_rows = baseline_rows + challenge_rows

    assert len(base_map) + len(chal_map) == len(all_rows), "Phát hiện run_id bị trùng!"

    for r in all_rows:
        assert r["suite"] and r["label_level"], f"Thiếu trường bắt buộc ở {r['run_id']}"
        assert r["status"] == "todo", f"Trạng thái phải là todo ở {r['run_id']}"

    for r in challenge_rows:
        src_id = r["source_run_id"]
        assert src_id in base_map, f"source_run_id không hợp lệ: {src_id}"
        src_row = base_map[src_id]
        assert (
            src_row["method"] == r["method"]
            and src_row["k_shot"] == r["k_shot"]
            and src_row["seed"] == r["seed"]
        ), f"Lệch tham số ánh xạ giữa {r['run_id']} và {src_id}"


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinh manifest thực nghiệm CLIP.")
    parser.add_argument("--protocol", type=Path, default=Path("configs/protocol.yaml"))
    parser.add_argument("--challenges", type=Path, default=Path("configs/challenges.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--fallback",
        action="store_true",
        help="Dùng lưới rút gọn K in {1, 4, 16} (76 nền + 57 bổ sung = 133 bản ghi)",
    )
    args = parser.parse_args()

    protocol = load_yaml(args.protocol)
    challenges = load_yaml(args.challenges)

    baseline_rows, baseline_lookup = build_baseline_rows(protocol, args.fallback)
    challenge_rows = build_challenge_rows(challenges, baseline_lookup)
    validate_manifests(baseline_rows, challenge_rows, args.fallback)

    base_path = args.out_dir / "manifest.csv"
    chal_path = args.out_dir / "challenge_manifest.csv"
    write_csv(baseline_rows, base_path)
    write_csv(challenge_rows, chal_path)

    print(f"[OK] {base_path}: {len(baseline_rows)} khóa (status=todo)")
    print(f"[OK] {chal_path}: {len(challenge_rows)} khóa (status=todo)")
    print(f"[OK] Tổng cộng: {len(baseline_rows) + len(challenge_rows)} khóa hợp lệ.")


if __name__ == "__main__":
    main()