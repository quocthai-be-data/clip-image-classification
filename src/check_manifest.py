"""Kiểm định toàn vẹn manifest và sản phẩm đầu ra thực nghiệm (Gate P6).

Kiểm tra:
  1. Cấu trúc và tính nhất quán của results/manifest.csv (124 lượt: 62 coarse + 62 fine)
     và results/challenge_manifest.csv (57 lượt: 19 T2 OOD + 38 T3 hierarchy), tổng 181 lượt.
  2. Quy ước đặt tên run_id: {prefix}__{dataset}__{label_level}__{method}__k{k_shot}__s{seed},
     không trùng run_id, trạng thái hợp lệ (todo/done/failed/running), toàn vẹn tham chiếu
     source_run_id cho 19 lượt T2 (-> cifar10) và 38 lượt T3 (-> fgvc_aircraft/variant).
  3. Đối soát đầu ra cho mọi lượt có status == "done":
     - Đúng 1 dòng tương ứng trong results/results.csv (baseline) hoặc
       results/challenge_results.csv (challenge), không thiếu, không trùng.
     - Tồn tại predictions/{run_id}.csv đủ 10 cột chuẩn F1, khác rỗng, không NaN/Inf.
     - Với few-shot (k_shot > 0): tồn tại tệp tuning trong results/tuning/{run_id}.json
       (kèm trọng số/cache tương ứng khi không phải T2) và tệp cấu hình results/configs/{run_id}.json.
  4. Cờ --require-all-done cho Gate P6 cuối cùng (trả exit code 1 nếu còn lượt chưa done).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

MANIFEST_REQUIRED_COLUMNS = (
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
)

PREDICTION_REQUIRED_COLUMNS = (
    "image_id",
    "y_true",
    "y_pred",
    "true_class_id",
    "pred_class_id",
    "true_class_name",
    "pred_class_name",
    "top1_logit",
    "top1_prob",
    "correct",
)

VALID_STATUSES = frozenset({"todo", "done", "failed", "running"})
VALID_METHODS = frozenset({"zero_shot", "linear_probe", "tip_adapter"})
SUITE_PREFIX = {
    "baseline": "base",
    "challenge_t2_ood": "t2",
    "challenge_t3_hierarchy": "t3",
}

EXPECTED_BASELINE_TOTAL = 124
EXPECTED_BASELINE_COARSE = 62
EXPECTED_BASELINE_FINE = 62
EXPECTED_CHALLENGE_TOTAL = 57
EXPECTED_T2_TOTAL = 19
EXPECTED_T3_TOTAL = 38


def _read_csv_with_header(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp CSV: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def _parse_non_negative_int(raw: str, field: str, run_id: str) -> int | None:
    text = (raw or "").strip()
    if not text or not text.isdigit():
        return None
    return int(text)


def _load_results_index(path: Path, errors: list[dict[str, Any]], label: str) -> dict[str, dict[str, str]]:
    """Đọc results.csv / challenge_results.csv và phát hiện trùng lặp run_id."""
    if not path.is_file():
        return {}
    fieldnames, rows = _read_csv_with_header(path)
    if "run_id" not in fieldnames:
        errors.append({
            "code": "RESULTS_MISSING_RUN_ID_COL",
            "message": f"{label} ({path}) thiếu cột 'run_id'.",
        })
        return {}
    index: dict[str, dict[str, str]] = {}
    dup_ids: list[str] = []
    for row in rows:
        rid = (row.get("run_id") or "").strip()
        if not rid:
            errors.append({
                "code": "RESULTS_EMPTY_RUN_ID",
                "message": f"{label} ({path}) có dòng rỗng cột run_id.",
            })
            continue
        if rid in index:
            dup_ids.append(rid)
        else:
            index[rid] = row
    if dup_ids:
        errors.append({
            "code": "RESULTS_DUPLICATE_RUN_ID",
            "message": f"{label} ({path}) chứa run_id trùng lặp: {sorted(set(dup_ids))[:10]}",
            "duplicates": sorted(set(dup_ids)),
        })
    return index


def _validate_prediction_file(pred_path: Path, run_id: str) -> list[dict[str, Any]]:
    errs: list[dict[str, Any]] = []
    if not pred_path.is_file():
        errs.append({
            "code": "MISSING_PREDICTION_FILE",
            "run_id": run_id,
            "message": f"Thiếu tệp dự đoán: {pred_path}",
        })
        return errs

    fieldnames, rows = _read_csv_with_header(pred_path)
    missing_cols = [c for c in PREDICTION_REQUIRED_COLUMNS if c not in fieldnames]
    if missing_cols:
        errs.append({
            "code": "PREDICTION_MISSING_COLUMNS",
            "run_id": run_id,
            "message": f"{pred_path.name} thiếu cột chuẩn F1: {missing_cols}",
        })
        return errs

    if not rows:
        errs.append({
            "code": "PREDICTION_EMPTY",
            "run_id": run_id,
            "message": f"Tệp dự đoán rỗng: {pred_path}",
        })
        return errs

    seen_ids: set[str] = set()
    for idx, row in enumerate(rows, start=1):
        img_id = (row.get("image_id") or "").strip()
        if not img_id:
            errs.append({
                "code": "PREDICTION_EMPTY_IMAGE_ID",
                "run_id": run_id,
                "message": f"{pred_path.name} dòng {idx}: image_id rỗng.",
            })
            break
        if img_id in seen_ids:
            errs.append({
                "code": "PREDICTION_DUPLICATE_IMAGE_ID",
                "run_id": run_id,
                "message": f"{pred_path.name}: trùng image_id='{img_id}'.",
            })
            break
        seen_ids.add(img_id)

        for req_non_empty in ("y_true", "y_pred", "true_class_id", "pred_class_id"):
            if not (row.get(req_non_empty) or "").strip():
                errs.append({
                    "code": "PREDICTION_EMPTY_VALUE",
                    "run_id": run_id,
                    "message": f"{pred_path.name} dòng {idx}: cột '{req_non_empty}' rỗng.",
                })
                return errs

        for num_col in ("top1_logit", "top1_prob"):
            raw = (row.get(num_col) or "").strip()
            try:
                val = float(raw)
            except ValueError:
                errs.append({
                    "code": "PREDICTION_NON_NUMERIC",
                    "run_id": run_id,
                    "message": f"{pred_path.name} dòng {idx}: '{num_col}' không phải số ({raw!r}).",
                })
                return errs
            if not math.isfinite(val):
                errs.append({
                    "code": "PREDICTION_NON_FINITE",
                    "run_id": run_id,
                    "message": f"{pred_path.name} dòng {idx}: '{num_col}' chứa NaN/Inf ({raw!r}).",
                })
                return errs

        corr = (row.get("correct") or "").strip()
        if corr not in ("0", "1"):
            errs.append({
                "code": "PREDICTION_INVALID_CORRECT",
                "run_id": run_id,
                "message": f"{pred_path.name} dòng {idx}: cột 'correct' không hợp lệ ({corr!r}).",
            })
            return errs

    return errs


def _validate_json_file(path: Path, code_missing: str, code_invalid: str, run_id: str, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        return [{
            "code": code_missing,
            "run_id": run_id,
            "message": f"Thiếu {label}: {path}",
        }]
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [{
            "code": code_invalid,
            "run_id": run_id,
            "message": f"{label} lỗi JSON ({path}): {exc}",
        }]
    return []


def check_manifests(
    results_dir: Path,
    *,
    manifest_path: Path | None = None,
    challenge_manifest_path: Path | None = None,
    predictions_dir: Path | None = None,
    verify_outputs: bool = True,
    require_all_done: bool = False,
    enforce_standard_counts: bool = True,
) -> dict[str, Any]:
    """Kiểm định toàn vẹn manifest.csv, challenge_manifest.csv và đầu ra thực nghiệm."""
    m_path = manifest_path or (results_dir / "manifest.csv")
    cm_path = challenge_manifest_path or (results_dir / "challenge_manifest.csv")
    pred_root = predictions_dir or (results_dir / "predictions")
    tuning_root = results_dir / "tuning"
    configs_root = results_dir / "configs"

    errors: list[dict[str, Any]] = []
    warnings: list[str] = []

    def add_err(code: str, message: str, run_id: str | None = None) -> None:
        item: dict[str, Any] = {"code": code, "message": message}
        if run_id is not None:
            item["run_id"] = run_id
        errors.append(item)

    # 1. Đọc 2 tệp manifest
    try:
        base_cols, base_rows = _read_csv_with_header(m_path)
    except FileNotFoundError as exc:
        add_err("MISSING_MANIFEST", str(exc))
        base_cols, base_rows = [], []

    try:
        chal_cols, chal_rows = _read_csv_with_header(cm_path)
    except FileNotFoundError as exc:
        add_err("MISSING_CHALLENGE_MANIFEST", str(exc))
        chal_cols, chal_rows = [], []

    for label, cols in (("manifest.csv", base_cols), ("challenge_manifest.csv", chal_cols)):
        if cols:
            missing = [c for c in MANIFEST_REQUIRED_COLUMNS if c not in cols]
            if missing:
                add_err("MANIFEST_MISSING_COLUMNS", f"{label} thiếu cột bắt buộc: {missing}")

    # 2. Kiểm tra số lượng chuẩn (124 = 62 coarse + 62 fine; 57 = 19 T2 + 38 T3)
    base_groups = Counter((r.get("group") or "").strip() for r in base_rows)
    chal_ids = Counter((r.get("challenge_id") or "").strip() for r in chal_rows)

    if enforce_standard_counts:
        if len(base_rows) != EXPECTED_BASELINE_TOTAL:
            add_err(
                "BASELINE_COUNT_MISMATCH",
                f"manifest.csv có {len(base_rows)} lượt != kỳ vọng {EXPECTED_BASELINE_TOTAL}.",
            )
        if base_groups.get("coarse", 0) != EXPECTED_BASELINE_COARSE:
            add_err(
                "BASELINE_COARSE_COUNT",
                f"manifest.csv có {base_groups.get('coarse', 0)} lượt coarse != {EXPECTED_BASELINE_COARSE}.",
            )
        if base_groups.get("fine", 0) != EXPECTED_BASELINE_FINE:
            add_err(
                "BASELINE_FINE_COUNT",
                f"manifest.csv có {base_groups.get('fine', 0)} lượt fine != {EXPECTED_BASELINE_FINE}.",
            )
        if len(chal_rows) != EXPECTED_CHALLENGE_TOTAL:
            add_err(
                "CHALLENGE_COUNT_MISMATCH",
                f"challenge_manifest.csv có {len(chal_rows)} lượt != kỳ vọng {EXPECTED_CHALLENGE_TOTAL}.",
            )
        if chal_ids.get("T2", 0) != EXPECTED_T2_TOTAL:
            add_err(
                "CHALLENGE_T2_COUNT",
                f"challenge_manifest.csv có {chal_ids.get('T2', 0)} lượt T2 != {EXPECTED_T2_TOTAL}.",
            )
        if chal_ids.get("T3", 0) != EXPECTED_T3_TOTAL:
            add_err(
                "CHALLENGE_T3_COUNT",
                f"challenge_manifest.csv có {chal_ids.get('T3', 0)} lượt T3 != {EXPECTED_T3_TOTAL}.",
            )

    # 3. Kiểm tra từng dòng, phát hiện trùng run_id, quy ước tên & status
    base_by_id: dict[str, dict[str, str]] = {}
    all_seen_ids: set[str] = set()
    status_counts_base: Counter[str] = Counter()
    status_counts_chal: Counter[str] = Counter()

    def _validate_manifest_row(row: dict[str, str], is_challenge: bool) -> None:
        rid = (row.get("run_id") or "").strip()
        suite = (row.get("suite") or "").strip()
        cid = (row.get("challenge_id") or "").strip()
        dataset = (row.get("dataset") or "").strip()
        level = (row.get("label_level") or "").strip()
        method = (row.get("method") or "").strip()
        status = (row.get("status") or "").strip()
        src_id = (row.get("source_run_id") or "").strip()

        if not rid:
            add_err("EMPTY_RUN_ID", "Phát hiện dòng có run_id rỗng.")
            return

        if rid in all_seen_ids:
            add_err("DUPLICATE_RUN_ID", f"Phát hiện run_id bị trùng: {rid}", run_id=rid)
        else:
            all_seen_ids.add(rid)

        if not is_challenge and rid not in base_by_id:
            base_by_id[rid] = row

        if status not in VALID_STATUSES:
            add_err("INVALID_STATUS", f"status không hợp lệ '{status}' (hợp lệ: {sorted(VALID_STATUSES)}).", run_id=rid)

        if is_challenge:
            status_counts_chal[status] += 1
        else:
            status_counts_base[status] += 1

        if method not in VALID_METHODS:
            add_err("INVALID_METHOD", f"method không hợp lệ '{method}'.", run_id=rid)

        k_val = _parse_non_negative_int(row.get("k_shot", ""), "k_shot", rid)
        s_val = _parse_non_negative_int(row.get("seed", ""), "seed", rid)
        if k_val is None or s_val is None:
            add_err("INVALID_K_OR_SEED", f"k_shot={row.get('k_shot')!r} hoặc seed={row.get('seed')!r} không phải số nguyên >= 0.", run_id=rid)
        else:
            if method == "zero_shot" and (k_val != 0 or s_val != 0):
                add_err("ZERO_SHOT_K_SEED", f"zero_shot phải có k_shot=0, seed=0 (nhận k={k_val}, s={s_val}).", run_id=rid)
            if method in ("linear_probe", "tip_adapter") and (k_val <= 0 or s_val <= 0):
                add_err("FEW_SHOT_K_SEED", f"{method} phải có k_shot>0, seed>0 (nhận k={k_val}, s={s_val}).", run_id=rid)

        expected_prefix = SUITE_PREFIX.get(suite)
        if expected_prefix is None:
            add_err("INVALID_SUITE", f"suite không hợp lệ '{suite}'.", run_id=rid)
        elif k_val is not None and s_val is not None:
            expected_rid = f"{expected_prefix}__{dataset}__{level}__{method}__k{k_val}__s{s_val}"
            if rid != expected_rid:
                add_err(
                    "RUN_ID_NAMING_MISMATCH",
                    f"run_id='{rid}' không khớp quy ước kỳ vọng '{expected_rid}'.",
                    run_id=rid,
                )

        if not is_challenge:
            if suite != "baseline":
                add_err("BASELINE_SUITE_MISMATCH", f"manifest.csv phải có suite='baseline', nhận '{suite}'.", run_id=rid)
            if src_id:
                add_err("BASELINE_NONEMPTY_SOURCE", f"Lượt baseline không được có source_run_id ('{src_id}').", run_id=rid)
        else:
            if cid == "T2" and suite != "challenge_t2_ood":
                add_err("T2_SUITE_MISMATCH", f"Lượt T2 phải có suite='challenge_t2_ood', nhận '{suite}'.", run_id=rid)
            if cid == "T3" and suite != "challenge_t3_hierarchy":
                add_err("T3_SUITE_MISMATCH", f"Lượt T3 phải có suite='challenge_t3_hierarchy', nhận '{suite}'.", run_id=rid)

    for row in base_rows:
        _validate_manifest_row(row, is_challenge=False)
    for row in chal_rows:
        _validate_manifest_row(row, is_challenge=True)

    # 4. Toàn vẹn tham chiếu source_run_id của T2 & T3
    for row in chal_rows:
        rid = (row.get("run_id") or "").strip()
        cid = (row.get("challenge_id") or "").strip()
        src_id = (row.get("source_run_id") or "").strip()
        if not src_id:
            add_err("MISSING_SOURCE_RUN_ID", f"Lượt {cid} thiếu source_run_id.", run_id=rid)
            continue
        if src_id not in base_by_id:
            add_err("BROKEN_SOURCE_RUN_ID", f"source_run_id='{src_id}' không tồn tại trong manifest.csv.", run_id=rid)
            continue
        src = base_by_id[src_id]
        if cid == "T2":
            if src.get("dataset") != "cifar10" or src.get("label_level") != "default":
                add_err(
                    "T2_SOURCE_DATASET_MISMATCH",
                    f"T2 source_run_id='{src_id}' phải trỏ về cifar10/default (thực tế: {src.get('dataset')}/{src.get('label_level')}).",
                    run_id=rid,
                )
        elif cid == "T3":
            if src.get("dataset") != "fgvc_aircraft" or src.get("label_level") != "variant":
                add_err(
                    "T3_SOURCE_DATASET_MISMATCH",
                    f"T3 source_run_id='{src_id}' phải trỏ về fgvc_aircraft/variant (thực tế: {src.get('dataset')}/{src.get('label_level')}).",
                    run_id=rid,
                )
        for attr in ("method", "k_shot", "seed"):
            if (src.get(attr) or "").strip() != (row.get(attr) or "").strip():
                add_err(
                    "SOURCE_PARAM_MISMATCH",
                    f"Lệch '{attr}' giữa {rid} ({row.get(attr)!r}) và source_run_id={src_id} ({src.get(attr)!r}).",
                    run_id=rid,
                )

    # 5. Đối soát đầu ra cho mọi lượt status == "done"
    done_base = [r for r in base_rows if (r.get("status") or "").strip() == "done"]
    done_chal = [r for r in chal_rows if (r.get("status") or "").strip() == "done"]

    if verify_outputs and (done_base or done_chal):
        base_results = _load_results_index(results_dir / "results.csv", errors, "results.csv") if done_base else {}
        chal_results = _load_results_index(results_dir / "challenge_results.csv", errors, "challenge_results.csv") if done_chal else {}

        if done_base and not (results_dir / "results.csv").is_file():
            add_err("MISSING_RESULTS_CSV", f"Có {len(done_base)} lượt baseline done nhưng thiếu {results_dir / 'results.csv'}.")
        if done_chal and not (results_dir / "challenge_results.csv").is_file():
            add_err("MISSING_CHALLENGE_RESULTS_CSV", f"Có {len(done_chal)} lượt challenge done nhưng thiếu {results_dir / 'challenge_results.csv'}.")

        for row in done_base + done_chal:
            rid = (row.get("run_id") or "").strip()
            suite = (row.get("suite") or "").strip()
            k_val = _parse_non_negative_int(row.get("k_shot", ""), "k_shot", rid) or 0
            target_idx = base_results if suite == "baseline" else chal_results
            target_name = "results.csv" if suite == "baseline" else "challenge_results.csv"

            if rid not in target_idx:
                add_err("MISSING_RESULT_ROW", f"Lượt done '{rid}' thiếu dòng trong {target_name}.", run_id=rid)
            else:
                res_row = target_idx[rid]
                for metric_col in ("top1_acc", "mean_per_class_acc"):
                    raw_m = (res_row.get(metric_col) or "").strip()
                    try:
                        val_m = float(raw_m)
                        if not math.isfinite(val_m):
                            raise ValueError("non-finite")
                    except ValueError:
                        add_err(
                            "INVALID_RESULT_METRIC",
                            f"{target_name}: cột '{metric_col}' không hợp lệ ({raw_m!r}) tại {rid}.",
                            run_id=rid,
                        )
                if (row.get("challenge_id") or "").strip() == "T2":
                    raw_g = (res_row.get("gap_pp") or "").strip()
                    try:
                        val_g = float(raw_g)
                        if not math.isfinite(val_g):
                            raise ValueError("non-finite")
                    except ValueError:
                        add_err(
                            "INVALID_T2_GAP_PP",
                            f"{target_name}: lượt T2 thiếu hoặc sai 'gap_pp' ({raw_g!r}) tại {rid}.",
                            run_id=rid,
                        )

            errors.extend(_validate_prediction_file(pred_root / f"{rid}.csv", rid))
            errors.extend(
                _validate_json_file(
                    configs_root / f"{rid}.json",
                    "MISSING_CONFIG_FILE",
                    "INVALID_CONFIG_JSON",
                    rid,
                    "tệp cấu hình lưu vết",
                )
            )
            if k_val > 0:
                errors.extend(
                    _validate_json_file(
                        tuning_root / f"{rid}.json",
                        "MISSING_TUNING_FILE",
                        "INVALID_TUNING_JSON",
                        rid,
                        "tệp siêu tham số tuning",
                    )
                )

    # 6. Cờ Gate P6: --require-all-done
    all_rows = base_rows + chal_rows
    not_done = [r for r in all_rows if (r.get("status") or "").strip() != "done"]
    if require_all_done and not_done:
        add_err(
            "INCOMPLETE_RUNS",
            f"Còn {len(not_done)}/{len(all_rows)} lượt chưa ở trạng thái 'done' "
            f"(ví dụ: {[r.get('run_id') for r in not_done[:5]]}).",
        )

    total_runs = len(all_rows)
    total_done = len(done_base) + len(done_chal)
    total_todo = status_counts_base.get("todo", 0) + status_counts_chal.get("todo", 0)
    total_failed = status_counts_base.get("failed", 0) + status_counts_chal.get("failed", 0)
    total_running = status_counts_base.get("running", 0) + status_counts_chal.get("running", 0)

    return {
        "passed": len(errors) == 0,
        "summary": {
            "total_runs": total_runs,
            "baseline_total": len(base_rows),
            "baseline_coarse": base_groups.get("coarse", 0),
            "baseline_fine": base_groups.get("fine", 0),
            "challenge_total": len(chal_rows),
            "challenge_t2": chal_ids.get("T2", 0),
            "challenge_t3": chal_ids.get("T3", 0),
            "done": total_done,
            "todo": total_todo,
            "failed": total_failed,
            "running": total_running,
            "baseline_status": dict(status_counts_base),
            "challenge_status": dict(status_counts_chal),
        },
        "error_count": len(errors),
        "errors": errors,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Kiểm định toàn vẹn manifest.csv, challenge_manifest.csv và đầu ra thực nghiệm (Gate P6)."
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="Thư mục gốc dự án")
    parser.add_argument("--results-dir", type=Path, default=None, help="Thư mục results/ (mặc định: <root>/results)")
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=None,
        help="Thư mục predictions/ (mặc định: <results-dir>/predictions)",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Đường dẫn tới manifest.csv")
    parser.add_argument("--challenge-manifest", type=Path, default=None, help="Đường dẫn tới challenge_manifest.csv")
    parser.add_argument(
        "--verify-outputs",
        action="store_true",
        default=True,
        help="Đối soát tệp kết quả/predictions/tuning/configs cho mọi lượt status=done (bật mặc định)",
    )
    parser.add_argument(
        "--no-verify-outputs",
        dest="verify_outputs",
        action="store_false",
        help="Chỉ kiểm tra cấu trúc manifest, bỏ qua đối soát tệp đầu ra",
    )
    parser.add_argument(
        "--require-all-done",
        action="store_true",
        help="Gate P6: thất bại (exit code 1) nếu còn bất kỳ lượt nào chưa đạt status='done'",
    )
    parser.add_argument(
        "--allow-subset",
        action="store_true",
        help="Cho phép manifest rút gọn (bỏ kiểm tra đúng 124 + 57 = 181 dòng)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Xuất báo cáo chi tiết dạng JSON")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    results_dir = (args.results_dir or (root / "results")).resolve()
    predictions_dir = args.predictions_dir.resolve() if args.predictions_dir else None

    report = check_manifests(
        results_dir=results_dir,
        manifest_path=args.manifest,
        challenge_manifest_path=args.challenge_manifest,
        predictions_dir=predictions_dir,
        verify_outputs=args.verify_outputs,
        require_all_done=args.require_all_done,
        enforce_standard_counts=not args.allow_subset,
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    s = report["summary"]
    tag = "[PASS]" if report["passed"] else "[FAIL]"
    print(
        f"{tag} check_manifest: total={s['total_runs']} "
        f"(baseline={s['baseline_total']} [coarse={s['baseline_coarse']}, fine={s['baseline_fine']}], "
        f"challenge={s['challenge_total']} [T2={s['challenge_t2']}, T3={s['challenge_t3']}]) "
        f"| done={s['done']}, todo={s['todo']}, failed={s['failed']}, running={s['running']} "
        f"| errors={report['error_count']}"
    )
    for err in report["errors"][:20]:
        rid_txt = f" [{err['run_id']}]" if "run_id" in err else ""
        print(f"  - ({err['code']}){rid_txt} {err['message']}")
    if report["error_count"] > 20:
        print(f"  ... còn {report['error_count'] - 20} lỗi khác.")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
