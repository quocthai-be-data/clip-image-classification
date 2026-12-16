"""Runner điều phối thống nhất thực nghiệm CLIP Few-Shot (P4–P6).

Hỗ trợ đầy đủ:
  - 3 phương pháp: zero_shot, linear_probe, tip_adapter (training-free)
  - 3 thách thức: T1 (baseline), T2 (OOD shift CIFAR-10 -> CIFAR-10.1 v6),
                  T3 (phân lớp phân cấp 3 tầng FGVC-Aircraft: variant/family/manufacturer)
  - Chế độ --split test (chính thức) và --pilot / --split val (thử nghiệm an toàn vào results/pilot/)
  - Chế độ --resume (bỏ qua lượt đã done có đầu ra hợp lệ) và --dry-run (kiểm tra đầu vào, không ghi file)
  - Đo thời gian chuẩn theo src/timing.py (warm-up=1, repeats=3) và lưu vết nguyên tử.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from check_manifest import MANIFEST_REQUIRED_COLUMNS, _validate_prediction_file  # noqa: E402
from check_splits import find_support_csv, load_dataset_splits  # noqa: E402
from evaluate import (  # noqa: E402
    compute_classification_metrics,
    compute_ood_gap_pp,
    validate_feature_array,
)
import linear_probe as lp  # noqa: E402
from timing import log_timing, measure  # noqa: E402
import tip_adapter as tip  # noqa: E402
from zero_shot import (  # noqa: E402
    DEFAULT_LOGIT_SCALE,
    load_feature_split,
    load_text_weights,
    predict_zero_shot,
    resolve_effective_label_format,
    resolve_prompt_config,
    save_predictions_csv,
    softmax_probs,
)

BASELINE_RESULT_FIELDS = [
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
    "split",
    "num_samples",
    "top1_acc",
    "mean_per_class_acc",
    "val_top1_acc",
    "val_mean_per_class_acc",
    "best_hparams",
    "prepare_seconds_mean",
    "infer_seconds_mean",
    "predictions_file",
    "tuning_file",
    "config_file",
]

CHALLENGE_RESULT_FIELDS = [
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
    "split",
    "num_samples",
    "top1_acc",
    "mean_per_class_acc",
    "gap_pp",
    "val_top1_acc",
    "val_mean_per_class_acc",
    "best_hparams",
    "prepare_seconds_mean",
    "infer_seconds_mean",
    "predictions_file",
    "tuning_file",
    "config_file",
]

SUITE_ORDER = {
    "baseline": 0,
    "challenge_t2_ood": 1,
    "challenge_t3_hierarchy": 2,
}


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        return [], []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def _upsert_result_row(path: Path, fieldnames: Sequence[str], new_row: dict[str, Any]) -> None:
    """Cập nhật hoặc chèn mới 1 dòng theo run_id mà không bao giờ tạo trùng lặp."""
    _, existing = _read_csv_rows(path)
    rid = str(new_row["run_id"])
    updated = False
    out_rows: list[dict[str, Any]] = []
    for row in existing:
        if row.get("run_id") == rid:
            out_rows.append({k: new_row.get(k, "") for k in fieldnames})
            updated = True
        else:
            out_rows.append({k: row.get(k, "") for k in fieldnames})
    if not updated:
        out_rows.append({k: new_row.get(k, "") for k in fieldnames})
    _atomic_write_csv(path, fieldnames, out_rows)


def _update_manifest_status(manifest_path: Path, run_id: str, new_status: str) -> None:
    cols, rows = _read_csv_rows(manifest_path)
    if not cols:
        cols = list(MANIFEST_REQUIRED_COLUMNS)
    for row in rows:
        if row.get("run_id") == run_id:
            row["status"] = new_status
            break
    _atomic_write_csv(manifest_path, cols, rows)


def _load_protocol(protocol_path: Path) -> dict[str, Any]:
    if not protocol_path.is_file():
        return {}
    return yaml.safe_load(protocol_path.read_text(encoding="utf-8")) or {}


def _load_classnames_from_splits(splits_dir: Path, dataset: str, level: str) -> list[str]:
    """Nạp tên lớp theo thứ tự chỉ số 0..C-1 từ splits_dir (tương thích thư mục tạm trong test)."""
    if dataset == "fgvc_aircraft":
        hier_path = splits_dir / "fgvc_aircraft" / "aircraft_hierarchy.json"
        if hier_path.is_file():
            hier = json.loads(hier_path.read_text(encoding="utf-8"))
            return list(hier["levels"][level]["classes"])
        cname_path = splits_dir / "fgvc_aircraft" / f"classnames_{level}.json"
        if cname_path.is_file():
            return list(json.loads(cname_path.read_text(encoding="utf-8"))["classes"])
        raise FileNotFoundError(
            f"Thiếu bảng tên lớp FGVC-Aircraft cấp '{level}' trong {splits_dir / 'fgvc_aircraft'}."
        )
    if dataset == "flowers102":
        cname_path = splits_dir / "flowers102" / "classnames.json"
        if cname_path.is_file():
            return list(json.loads(cname_path.read_text(encoding="utf-8"))["classes"])

    _, _, id_to_name = load_dataset_splits(splits_dir, dataset)
    return [id_to_name[i] for i in sorted(id_to_name)]


def _load_support_features(
    features_dir: Path,
    supports_dir: Path,
    dataset: str,
    level: str,
    k_shot: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[str], Path]:
    """Ánh xạ danh sách image_id từ supports/ vào features/{dataset}/train.npz theo đúng label_level."""
    sup_path = find_support_csv(supports_dir, dataset, k_shot, seed)
    if sup_path is None:
        raise FileNotFoundError(
            f"Không tìm thấy tệp support cho ({dataset}, K={k_shot}, seed={seed}) trong {supports_dir}."
        )
    _, sup_rows = _read_csv_rows(sup_path)
    if not sup_rows:
        raise ValueError(f"Tệp support rỗng: {sup_path}")

    sup_ids = [str(r["image_id"]).strip() for r in sup_rows]
    if len(set(sup_ids)) != len(sup_ids):
        raise ValueError(f"Tệp support chứa image_id trùng lặp: {sup_path}")

    X_train, y_train, train_ids = load_feature_split(features_dir, dataset, split="train", level=level)
    id_to_idx = {iid: idx for idx, iid in enumerate(train_ids)}

    missing = [iid for iid in sup_ids if iid not in id_to_idx]
    if missing:
        raise KeyError(
            f"Thiếu {len(missing)} image_id support trong {features_dir / dataset / 'train.npz'}: {missing[:5]}"
        )
    indices = np.asarray([id_to_idx[iid] for iid in sup_ids], dtype=np.int64)
    return X_train[indices].astype(np.float32), y_train[indices].astype(np.int64), sup_ids, sup_path


def _predict_linear_probe_full(
    best: dict[str, Any], classes: np.ndarray, X: np.ndarray
) -> dict[str, np.ndarray]:
    logits = (X @ best["coef"].T + best["intercept"]).astype(np.float32)
    probs = softmax_probs(logits)
    pred_col = np.argmax(logits, axis=1)
    y_pred = np.asarray(classes, dtype=np.int64)[pred_col]
    idx = np.arange(len(y_pred))
    return {
        "logits": logits,
        "probs": probs,
        "y_pred": y_pred,
        "top1_logit": logits[idx, pred_col].astype(np.float32),
        "top1_prob": probs[idx, pred_col].astype(np.float32),
    }


def _prepare_tip_adapter(
    X_sup: np.ndarray,
    y_sup: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    W_text: np.ndarray,
    num_classes: int,
    alpha_grid: Sequence[float],
    beta_grid: Sequence[float],
    logit_scale: float,
) -> tuple[tip.TipAdapterCache, dict[str, Any]]:
    cache = tip.build_cache(X_sup, y_sup.tolist(), num_classes=num_classes)
    tuning = tip.tune_tip_adapter(
        val_features=X_val,
        val_labels=y_val.tolist(),
        cache=cache,
        text_weights=W_text,
        alpha_grid=alpha_grid,
        beta_grid=beta_grid,
        logit_scale=logit_scale,
    )
    return cache, tuning


def _predict_tip_adapter_full(
    X: np.ndarray,
    cache: tip.TipAdapterCache,
    W_text: np.ndarray,
    alpha: float,
    beta: float,
    logit_scale: float,
) -> dict[str, np.ndarray]:
    logits = tip.tip_adapter_logits(
        features=X,
        cache=cache,
        text_weights=W_text,
        alpha=alpha,
        beta=beta,
        logit_scale=logit_scale,
    )
    probs = softmax_probs(logits)
    y_pred = np.argmax(logits, axis=1).astype(np.int64)
    idx = np.arange(len(y_pred))
    return {
        "logits": logits,
        "probs": probs,
        "y_pred": y_pred,
        "top1_logit": logits[idx, y_pred].astype(np.float32),
        "top1_prob": probs[idx, y_pred].astype(np.float32),
    }


def _has_valid_completed_outputs(
    row: dict[str, str],
    out_results_dir: Path,
) -> bool:
    """Kiểm tra một lượt đã done có đủ kết quả hợp lệ để bỏ qua khi --resume hay không."""
    rid = row["run_id"]
    suite = row["suite"]
    k_shot = int(row["k_shot"])

    res_csv = out_results_dir / ("results.csv" if suite == "baseline" else "challenge_results.csv")
    _, res_rows = _read_csv_rows(res_csv)
    if not any(r.get("run_id") == rid for r in res_rows):
        return False

    pred_path = out_results_dir / "predictions" / f"{rid}.csv"
    if _validate_prediction_file(pred_path, rid):
        return False

    cfg_path = out_results_dir / "configs" / f"{rid}.json"
    if not cfg_path.is_file():
        return False

    if k_shot > 0:
        tuning_path = out_results_dir / "tuning" / f"{rid}.json"
        if not tuning_path.is_file():
            return False
    return True


def _check_dry_run_inputs(
    row: dict[str, str],
    *,
    features_dir: Path,
    supports_dir: Path,
    prompts_path: Path,
    eval_split: str,
) -> list[str]:
    """Kiểm tra nhanh sự tồn tại đầu vào cho một lượt trong chế độ --dry-run."""
    missing: list[str] = []
    dataset = row["dataset"]
    level = row["label_level"]
    method = row["method"]
    suite = row["suite"]
    k_shot = int(row["k_shot"])
    seed = int(row["seed"])

    eval_npz = features_dir / dataset / f"{eval_split}.npz"
    if not eval_npz.is_file():
        missing.append(f"features:{eval_npz}")

    if method in ("zero_shot", "tip_adapter"):
        pcfg = resolve_prompt_config(prompts_path, dataset, level=level)
        try:
            load_text_weights(
                features_dir,
                dataset,
                level=pcfg["level"],
                prompt_id=pcfg["prompt_id"],
                inherits_from=pcfg["inherits_from"],
            )
        except FileNotFoundError:
            missing.append(f"text_weights:{dataset}/{pcfg['level']}/{pcfg['prompt_id']}")

    if k_shot > 0 and suite != "challenge_t2_ood":
        if not (features_dir / dataset / "train.npz").is_file():
            missing.append(f"features:{features_dir / dataset / 'train.npz'}")
        if not (features_dir / dataset / "val.npz").is_file():
            missing.append(f"features:{features_dir / dataset / 'val.npz'}")
        if find_support_csv(supports_dir, dataset, k_shot, seed) is None:
            missing.append(f"support:{dataset}/k{k_shot}/s{seed}")

    return missing


def _load_all_manifest_rows(results_dir: Path) -> list[tuple[dict[str, str], Path]]:
    items: list[tuple[dict[str, str], Path]] = []
    for fname in ("manifest.csv", "challenge_manifest.csv"):
        mpath = results_dir / fname
        if mpath.is_file():
            _, rows = _read_csv_rows(mpath)
            for row in rows:
                items.append((row, mpath))
    items.sort(key=lambda pair: (SUITE_ORDER.get(pair[0].get("suite", ""), 99), pair[0].get("run_id", "")))
    return items


def _filter_runs(
    items: list[tuple[dict[str, str], Path]],
    *,
    suite: str = "all",
    challenge: str = "all",
    datasets: Sequence[str] | None = None,
    method: str = "all",
    k_shots: Sequence[int] | None = None,
    seeds: Sequence[int] | None = None,
    run_ids: Sequence[str] | None = None,
) -> list[tuple[dict[str, str], Path]]:
    ds_set = set(datasets) if datasets else None
    k_set = set(int(k) for k in k_shots) if k_shots else None
    s_set = set(int(s) for s in seeds) if seeds else None
    rid_set = set(run_ids) if run_ids else None

    selected: list[tuple[dict[str, str], Path]] = []
    for row, mpath in items:
        if suite != "all" and row.get("suite") != suite:
            continue
        if challenge != "all" and row.get("challenge_id") != challenge:
            continue
        if ds_set is not None and row.get("dataset") not in ds_set:
            continue
        if method != "all" and row.get("method") != method:
            continue
        if k_set is not None and int(row.get("k_shot", -1)) not in k_set:
            continue
        if s_set is not None and int(row.get("seed", -1)) not in s_set:
            continue
        if rid_set is not None and row.get("run_id") not in rid_set:
            continue
        selected.append((row, mpath))
    return selected


def _lookup_source_top1(
    source_run_id: str,
    out_results_dir: Path,
    in_memory_baseline: dict[str, float],
) -> float:
    if source_run_id in in_memory_baseline:
        return in_memory_baseline[source_run_id]
    _, rows = _read_csv_rows(out_results_dir / "results.csv")
    for r in rows:
        if r.get("run_id") == source_run_id:
            return float(r["top1_acc"])
    raise FileNotFoundError(
        f"Không tìm thấy kết quả nguồn '{source_run_id}' trong {out_results_dir / 'results.csv'}. "
        f"Hãy chạy lượt nguồn CIFAR-10 trước khi chạy T2 OOD."
    )


def execute_single_run(
    row: dict[str, str],
    *,
    features_dir: Path,
    splits_dir: Path,
    supports_dir: Path,
    out_results_dir: Path,
    prompts_path: Path,
    protocol: dict[str, Any],
    eval_split: str,
    is_pilot: bool,
    warmup: int = 1,
    repeats: int = 3,
    in_memory_baseline: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Thực thi trọn vẹn 1 lượt chạy theo manifest và ghi các tệp đầu ra tương ứng."""
    rid = row["run_id"]
    suite = row["suite"]
    cid = row["challenge_id"]
    group = row["group"]
    dataset = row["dataset"]
    level = row["label_level"]
    method = row["method"]
    k_shot = int(row["k_shot"])
    seed = int(row["seed"])
    source_run_id = (row.get("source_run_id") or "").strip()

    pcfg = resolve_prompt_config(prompts_path, dataset, level=level)
    logit_scale = float(protocol.get("model", {}).get("logit_scale", pcfg.get("logit_scale", DEFAULT_LOGIT_SCALE)))

    X_eval, y_eval, eval_ids = load_feature_split(features_dir, dataset, split=eval_split, level=level)
    validate_feature_array(X_eval, expected_dim=int(X_eval.shape[1]), name=f"{dataset}/{eval_split}.X")

    classnames = _load_classnames_from_splits(splits_dir, dataset, level)
    num_classes = len(classnames)
    eff_label_format = resolve_effective_label_format(dataset, "auto")
    require_names = (dataset == "fgvc_aircraft") or (eff_label_format == "name")

    preds_dir = out_results_dir / "predictions"
    tuning_dir = out_results_dir / "tuning"
    configs_dir = out_results_dir / "configs"
    timing_csv = out_results_dir / "timing.csv"
    pred_path = preds_dir / f"{rid}.csv"
    cfg_path = configs_dir / f"{rid}.json"
    tuning_json_path: Path | None = (tuning_dir / f"{rid}.json") if k_shot > 0 else None

    feature_task_id = f"{dataset}__{eval_split}"
    prepare_seconds_mean: float | None = None
    val_top1_acc: float | None = None
    val_mpca_acc: float | None = None
    best_hparams: dict[str, Any] = {}
    support_file_str: str | None = None
    text_weights_file_str: str | None = None

    if method == "zero_shot":
        W_text, text_path = load_text_weights(
            features_dir,
            dataset,
            level=pcfg["level"],
            prompt_id=pcfg["prompt_id"],
            inherits_from=pcfg["inherits_from"],
        )
        validate_feature_array(W_text, expected_dim=int(X_eval.shape[1]), name=text_path.name)
        if W_text.shape[0] != num_classes:
            raise ValueError(f"Số lớp text_weights ({W_text.shape[0]}) != classnames ({num_classes}) tại {rid}.")
        text_weights_file_str = str(text_path)
        best_hparams = {"prompt_id": pcfg["prompt_id"], "logit_scale": logit_scale}

        infer_stats = measure(
            lambda: predict_zero_shot(X_eval, W_text, logit_scale=logit_scale, validate=False),
            warmup=warmup,
            repeats=repeats,
            device="cpu",
        )
        pred_out = infer_stats["result"]
        log_timing(timing_csv, feature_task_id, rid, "infer", infer_stats)

    elif method == "linear_probe":
        lp_cfg = protocol.get("methods", {}).get("linear_probe", {})
        c_grid = tuple(float(c) for c in lp_cfg.get("c_grid", lp.C_GRID))
        max_iter = int(lp_cfg.get("max_iter", 1000))
        lp_seed = int(lp_cfg.get("random_state", 2026))

        if suite == "challenge_t2_ood":
            src_npz = tuning_dir / f"{source_run_id}.npz"
            if not src_npz.is_file():
                raise FileNotFoundError(
                    f"Thiếu trọng số Linear Probe nguồn {src_npz} cho lượt T2 '{rid}'. "
                    f"Hãy chạy '{source_run_id}' trước."
                )
            best, classes = lp.load(src_npz)
            src_json = tuning_dir / f"{source_run_id}.json"
            if src_json.is_file():
                src_meta = json.loads(src_json.read_text(encoding="utf-8"))
                val_top1_acc = src_meta.get("val_top1_acc")
                val_mpca_acc = src_meta.get("val_mean_per_class_acc")
            best_hparams = {"C": float(best["C"]), "reused_from": source_run_id}
            assert tuning_json_path is not None
            _atomic_write_text(
                tuning_json_path,
                json.dumps(
                    {
                        "run_id": rid,
                        "method": "linear_probe",
                        "reused_without_refit": True,
                        "source_run_id": source_run_id,
                        "source_weights_file": str(src_npz),
                        "best_C": float(best["C"]),
                        "val_top1_acc": val_top1_acc,
                        "val_mean_per_class_acc": val_mpca_acc,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
            )
        else:
            X_sup, y_sup, _, sup_path = _load_support_features(
                features_dir, supports_dir, dataset, level, k_shot, seed
            )
            support_file_str = str(sup_path)
            X_val, y_val, _ = load_feature_split(features_dir, dataset, split="val", level=level)

            prep_stats = measure(
                lambda: lp.sweep_c(X_sup, y_sup, X_val, y_val, grid=c_grid, max_iter=max_iter, seed=lp_seed),
                warmup=warmup,
                repeats=repeats,
                device="cpu",
            )
            lp_res = prep_stats["result"]
            prepare_seconds_mean = float(np.mean(prep_stats["seconds"]))
            log_timing(timing_csv, f"{dataset}__train_val", rid, "prepare", prep_stats)

            lp.save(tuning_dir / rid, lp_res)
            best = lp_res["best"]
            classes = lp_res["classes"]
            val_top1_acc = float(best["val_top1"])
            val_mpca_acc = float(best["val_mpca"])
            best_hparams = {"C": float(best["C"])}

            grid_summary = [
                {
                    "C": float(r["C"]),
                    "val_top1": float(r["val_top1"]),
                    "val_mpca": float(r["val_mpca"]),
                    "n_iter": int(r["n_iter"]),
                    "converged": bool(r["converged"]),
                }
                for r in lp_res["rows"]
            ]
            assert tuning_json_path is not None
            _atomic_write_text(
                tuning_json_path,
                json.dumps(
                    {
                        "run_id": rid,
                        "method": "linear_probe",
                        "reused_without_refit": False,
                        "best_C": float(best["C"]),
                        "val_top1_acc": val_top1_acc,
                        "val_mean_per_class_acc": val_mpca_acc,
                        "weights_file": str(tuning_dir / f"{rid}.npz"),
                        "log_csv_file": str(tuning_dir / f"{rid}_log.csv"),
                        "grid_results": grid_summary,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
            )

        infer_stats = measure(
            lambda: _predict_linear_probe_full(best, classes, X_eval),
            warmup=warmup,
            repeats=repeats,
            device="cpu",
        )
        pred_out = infer_stats["result"]
        log_timing(timing_csv, feature_task_id, rid, "infer", infer_stats)

    elif method == "tip_adapter":
        tip_cfg = protocol.get("methods", {}).get("tip_adapter", {})
        alpha_grid = tuple(float(a) for a in tip_cfg.get("alpha_grid", tip.DEFAULT_ALPHA_GRID))
        beta_grid = tuple(float(b) for b in tip_cfg.get("beta_grid", tip.DEFAULT_BETA_GRID))

        W_text, text_path = load_text_weights(
            features_dir,
            dataset,
            level=pcfg["level"],
            prompt_id=pcfg["prompt_id"],
            inherits_from=pcfg["inherits_from"],
        )
        validate_feature_array(W_text, expected_dim=int(X_eval.shape[1]), name=text_path.name)
        if W_text.shape[0] != num_classes:
            raise ValueError(f"Số lớp text_weights ({W_text.shape[0]}) != classnames ({num_classes}) tại {rid}.")
        text_weights_file_str = str(text_path)

        if suite == "challenge_t2_ood":
            src_cache_path = tuning_dir / f"{source_run_id}_cache.npz"
            src_tuning_path = tuning_dir / f"{source_run_id}.json"
            if not src_cache_path.is_file() or not src_tuning_path.is_file():
                raise FileNotFoundError(
                    f"Thiếu cache/tuning Tip-Adapter nguồn ({src_cache_path}, {src_tuning_path}) cho lượt T2 '{rid}'. "
                    f"Hãy chạy '{source_run_id}' trước."
                )
            cache = tip.TipAdapterCache.load(src_cache_path)
            src_meta = json.loads(src_tuning_path.read_text(encoding="utf-8"))
            best_alpha = float(src_meta["best_alpha"])
            best_beta = float(src_meta["best_beta"])
            val_top1_acc = src_meta.get("best_val_top1_acc")
            val_mpca_acc = src_meta.get("best_val_mean_per_class_acc")
            best_hparams = {"alpha": best_alpha, "beta": best_beta, "reused_from": source_run_id}

            assert tuning_json_path is not None
            _atomic_write_text(
                tuning_json_path,
                json.dumps(
                    {
                        "run_id": rid,
                        "method": "tip_adapter",
                        "reused_without_refit": True,
                        "source_run_id": source_run_id,
                        "source_cache_file": str(src_cache_path),
                        "best_alpha": best_alpha,
                        "best_beta": best_beta,
                        "best_val_top1_acc": val_top1_acc,
                        "best_val_mean_per_class_acc": val_mpca_acc,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
            )
        else:
            X_sup, y_sup, _, sup_path = _load_support_features(
                features_dir, supports_dir, dataset, level, k_shot, seed
            )
            support_file_str = str(sup_path)
            X_val, y_val, _ = load_feature_split(features_dir, dataset, split="val", level=level)

            prep_stats = measure(
                lambda: _prepare_tip_adapter(
                    X_sup, y_sup, X_val, y_val, W_text, num_classes, alpha_grid, beta_grid, logit_scale
                ),
                warmup=warmup,
                repeats=repeats,
                device="cpu",
            )
            cache, tuning_res = prep_stats["result"]
            prepare_seconds_mean = float(np.mean(prep_stats["seconds"]))
            log_timing(timing_csv, f"{dataset}__train_val", rid, "prepare", prep_stats)

            cache_path = tuning_dir / f"{rid}_cache.npz"
            cache.save(cache_path)
            best_alpha = float(tuning_res["best_alpha"])
            best_beta = float(tuning_res["best_beta"])
            val_top1_acc = float(tuning_res["best_val_top1_acc"])
            val_mpca_acc = float(tuning_res["best_val_mean_per_class_acc"])
            best_hparams = {"alpha": best_alpha, "beta": best_beta}

            assert tuning_json_path is not None
            _atomic_write_text(
                tuning_json_path,
                json.dumps(
                    {
                        "run_id": rid,
                        "method": "tip_adapter",
                        "reused_without_refit": False,
                        "cache_file": str(cache_path),
                        **tuning_res,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
            )

        infer_stats = measure(
            lambda: _predict_tip_adapter_full(X_eval, cache, W_text, best_alpha, best_beta, logit_scale),
            warmup=warmup,
            repeats=repeats,
            device="cpu",
        )
        pred_out = infer_stats["result"]
        log_timing(timing_csv, feature_task_id, rid, "infer", infer_stats)
    else:
        raise ValueError(f"Phương pháp không được hỗ trợ: {method!r}")

    y_pred = pred_out["y_pred"]
    metrics = compute_classification_metrics(
        y_true=y_eval.tolist(),
        y_pred=y_pred.tolist(),
        image_ids=eval_ids,
        classes=list(range(num_classes)),
    )

    save_predictions_csv(
        pred_path,
        image_ids=eval_ids,
        y_true=y_eval.tolist(),
        y_pred=y_pred.tolist(),
        top1_logit=pred_out["top1_logit"].tolist(),
        top1_prob=pred_out["top1_prob"].tolist(),
        classnames=classnames,
        label_format=eff_label_format,
        require_classnames=require_names,
    )

    infer_seconds_mean = float(np.mean(infer_stats["seconds"]))
    gap_pp_val: float | None = None
    if cid == "T2":
        src_top1 = _lookup_source_top1(source_run_id, out_results_dir, in_memory_baseline or {})
        gap_pp_val = compute_ood_gap_pp(src_top1, metrics["top1_acc"])

    config_payload = {
        "run_id": rid,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "suite": suite,
        "challenge_id": cid,
        "group": group,
        "dataset": dataset,
        "label_level": level,
        "method": method,
        "k_shot": k_shot,
        "seed": seed,
        "source_run_id": source_run_id,
        "split": eval_split,
        "pilot_mode": is_pilot,
        "label_format": eff_label_format,
        "num_classes": num_classes,
        "num_samples": int(metrics["num_samples"]),
        "logit_scale": logit_scale,
        "prompt_id": pcfg["prompt_id"],
        "support_file": support_file_str,
        "text_weights_file": text_weights_file_str,
        "best_hparams": best_hparams,
        "top1_acc": float(metrics["top1_acc"]),
        "mean_per_class_acc": float(metrics["mean_per_class_acc"]),
        "gap_pp": gap_pp_val,
        "val_top1_acc": val_top1_acc,
        "val_mean_per_class_acc": val_mpca_acc,
        "prepare_seconds_mean": prepare_seconds_mean,
        "infer_seconds_mean": infer_seconds_mean,
        "predictions_file": str(pred_path),
        "tuning_file": str(tuning_json_path) if tuning_json_path is not None else None,
    }
    _atomic_write_text(cfg_path, json.dumps(config_payload, ensure_ascii=False, indent=2) + "\n")

    result_row: dict[str, Any] = {
        "run_id": rid,
        "suite": suite,
        "challenge_id": cid,
        "group": group,
        "dataset": dataset,
        "label_level": level,
        "method": method,
        "k_shot": k_shot,
        "seed": seed,
        "source_run_id": source_run_id,
        "split": eval_split,
        "num_samples": int(metrics["num_samples"]),
        "top1_acc": f"{metrics['top1_acc']:.6f}",
        "mean_per_class_acc": f"{metrics['mean_per_class_acc']:.6f}",
        "val_top1_acc": "" if val_top1_acc is None else f"{val_top1_acc:.6f}",
        "val_mean_per_class_acc": "" if val_mpca_acc is None else f"{val_mpca_acc:.6f}",
        "best_hparams": json.dumps(best_hparams, ensure_ascii=False, sort_keys=True),
        "prepare_seconds_mean": "" if prepare_seconds_mean is None else f"{prepare_seconds_mean:.6f}",
        "infer_seconds_mean": f"{infer_seconds_mean:.6f}",
        "predictions_file": str(pred_path),
        "tuning_file": str(tuning_json_path) if tuning_json_path is not None else "",
        "config_file": str(cfg_path),
    }

    if suite == "baseline":
        _upsert_result_row(out_results_dir / "results.csv", BASELINE_RESULT_FIELDS, result_row)
    else:
        result_row["gap_pp"] = "" if gap_pp_val is None else f"{gap_pp_val:.6f}"
        _upsert_result_row(out_results_dir / "challenge_results.csv", CHALLENGE_RESULT_FIELDS, result_row)

    return config_payload


def run_experiments(
    *,
    root: Path = ROOT,
    features_dir: Path | None = None,
    splits_dir: Path | None = None,
    supports_dir: Path | None = None,
    results_dir: Path | None = None,
    prompts_path: Path | None = None,
    protocol_path: Path | None = None,
    suite: str = "all",
    challenge: str = "all",
    datasets: Sequence[str] | None = None,
    method: str = "all",
    k_shots: Sequence[int] | None = None,
    seeds: Sequence[int] | None = None,
    run_ids: Sequence[str] | None = None,
    split: str = "test",
    pilot: bool = False,
    resume: bool = False,
    dry_run: bool = False,
    warmup: int = 1,
    repeats: int = 3,
) -> dict[str, Any]:
    """Điều phối chạy danh sách lượt đã lọc theo manifest."""
    root = root.resolve()
    feats_dir = (features_dir or (root / "features")).resolve()
    spl_dir = (splits_dir or (root / "splits")).resolve()
    sup_dir = (supports_dir or (root / "supports")).resolve()
    res_dir = (results_dir or (root / "results")).resolve()
    p_path = (prompts_path or (root / "configs" / "prompts.yaml")).resolve()
    proto_path = (protocol_path or (root / "configs" / "protocol.yaml")).resolve()

    is_pilot = bool(pilot or split == "val")
    eval_split = "val" if is_pilot else split
    out_results_dir = (res_dir / "pilot") if is_pilot else res_dir

    protocol = _load_protocol(proto_path)
    all_items = _load_all_manifest_rows(res_dir)
    selected = _filter_runs(
        all_items,
        suite=suite,
        challenge=challenge,
        datasets=datasets,
        method=method,
        k_shots=k_shots,
        seeds=seeds,
        run_ids=run_ids,
    )

    if dry_run:
        plan: list[dict[str, Any]] = []
        missing_total = 0
        for row, _ in selected:
            miss = _check_dry_run_inputs(
                row,
                features_dir=feats_dir,
                supports_dir=sup_dir,
                prompts_path=p_path,
                eval_split=eval_split,
            )
            missing_total += len(miss)
            plan.append({
                "run_id": row["run_id"],
                "suite": row["suite"],
                "dataset": row["dataset"],
                "label_level": row["label_level"],
                "method": row["method"],
                "k_shot": int(row["k_shot"]),
                "seed": int(row["seed"]),
                "status": row.get("status", "todo"),
                "missing_inputs": miss,
            })
        return {
            "dry_run": True,
            "pilot": is_pilot,
            "eval_split": eval_split,
            "selected": len(selected),
            "missing_inputs_count": missing_total,
            "plan": plan,
            "executed": [],
            "skipped": [],
            "failed": [],
        }

    executed: list[dict[str, Any]] = []
    skipped: list[str] = []
    failed: list[dict[str, str]] = []
    in_memory_baseline: dict[str, float] = {}

    for row, manifest_path in selected:
        rid = row["run_id"]
        if resume and not is_pilot and row.get("status") == "done" and _has_valid_completed_outputs(row, out_results_dir):
            skipped.append(rid)
            if row["suite"] == "baseline":
                try:
                    in_memory_baseline[rid] = _lookup_source_top1(rid, out_results_dir, in_memory_baseline)
                except FileNotFoundError:
                    pass
            continue

        try:
            res = execute_single_run(
                row,
                features_dir=feats_dir,
                splits_dir=spl_dir,
                supports_dir=sup_dir,
                out_results_dir=out_results_dir,
                prompts_path=p_path,
                protocol=protocol,
                eval_split=eval_split,
                is_pilot=is_pilot,
                warmup=warmup,
                repeats=repeats,
                in_memory_baseline=in_memory_baseline,
            )
            if row["suite"] == "baseline":
                in_memory_baseline[rid] = float(res["top1_acc"])
            if not is_pilot:
                _update_manifest_status(manifest_path, rid, "done")
            executed.append(res)
        except Exception as exc:
            if not is_pilot:
                _update_manifest_status(manifest_path, rid, "failed")
            failed.append({"run_id": rid, "error": str(exc)})

    return {
        "dry_run": False,
        "pilot": is_pilot,
        "eval_split": eval_split,
        "out_results_dir": str(out_results_dir),
        "selected": len(selected),
        "executed": executed,
        "skipped": skipped,
        "failed": failed,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Runner điều phối thực nghiệm CLIP Few-Shot (Zero-shot, Linear Probe, Tip-Adapter; T1/T2/T3)."
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="Thư mục gốc dự án")
    parser.add_argument("--features-dir", type=Path, default=None, help="Thư mục features/ (mặc định: <root>/features)")
    parser.add_argument("--splits-dir", type=Path, default=None, help="Thư mục splits/ (mặc định: <root>/splits)")
    parser.add_argument("--supports-dir", type=Path, default=None, help="Thư mục supports/ (mặc định: <root>/supports)")
    parser.add_argument("--results-dir", type=Path, default=None, help="Thư mục results/ (mặc định: <root>/results)")
    parser.add_argument("--prompts", type=Path, default=None, help="Đường dẫn configs/prompts.yaml")
    parser.add_argument("--protocol", type=Path, default=None, help="Đường dẫn configs/protocol.yaml")
    parser.add_argument(
        "--suite",
        choices=["all", "baseline", "challenge_t2_ood", "challenge_t3_hierarchy"],
        default="all",
        help="Lọc theo suite",
    )
    parser.add_argument(
        "--challenge",
        choices=["all", "T1", "T2", "T3"],
        default="all",
        help="Lọc theo mã thách thức",
    )
    parser.add_argument("--dataset", nargs="+", default=None, help="Lọc 1 hoặc nhiều dataset")
    parser.add_argument(
        "--method",
        choices=["all", "zero_shot", "linear_probe", "tip_adapter"],
        default="all",
        help="Lọc theo phương pháp",
    )
    parser.add_argument("--k-shot", nargs="+", type=int, default=None, help="Lọc theo mức K-shot")
    parser.add_argument("--seed", nargs="+", type=int, default=None, help="Lọc theo seed")
    parser.add_argument("--run-id", nargs="+", default=None, help="Chạy đích danh 1 hoặc nhiều run_id")
    parser.add_argument(
        "--split",
        choices=["test", "val"],
        default="test",
        help="Split đánh giá (mặc định: test; 'val' xuất sang results/pilot/)",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Bí danh của --split val: chạy thử trên Validation, xuất vào results/pilot/ và không sửa manifest",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Bỏ qua các lượt đã có status='done' và đầy đủ đầu ra hợp lệ",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ in danh sách lượt sẽ chạy và kiểm tra đầu vào mà không thực thi hay ghi tệp",
    )
    parser.add_argument("--warmup", type=int, default=1, help="Số lần warm-up cho timing.measure()")
    parser.add_argument("--repeats", type=int, default=3, help="Số lần lặp đo thời gian cho timing.measure()")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    summary = run_experiments(
        root=args.root,
        features_dir=args.features_dir,
        splits_dir=args.splits_dir,
        supports_dir=args.supports_dir,
        results_dir=args.results_dir,
        prompts_path=args.prompts,
        protocol_path=args.protocol,
        suite=args.suite,
        challenge=args.challenge,
        datasets=args.dataset,
        method=args.method,
        k_shots=args.k_shot,
        seeds=args.seed,
        run_ids=args.run_id,
        split=args.split,
        pilot=args.pilot,
        resume=args.resume,
        dry_run=args.dry_run,
        warmup=args.warmup,
        repeats=args.repeats,
    )

    if summary["dry_run"]:
        print(
            f"[DRY-RUN] split={summary['eval_split']} | selected={summary['selected']} "
            f"| missing_inputs={summary['missing_inputs_count']}"
        )
        for item in summary["plan"]:
            miss_txt = f" MISSING={item['missing_inputs']}" if item["missing_inputs"] else " OK"
            print(f"  - {item['run_id']} ({item['status']}){miss_txt}")
        return 0 if summary["missing_inputs_count"] == 0 else 1

    print(
        f"[RUN] split={summary['eval_split']} (pilot={summary['pilot']}) "
        f"| selected={summary['selected']} | executed={len(summary['executed'])} "
        f"| skipped={len(summary['skipped'])} | failed={len(summary['failed'])}"
    )
    for rec in summary["executed"]:
        gap_txt = f" | gap_pp={rec['gap_pp']:.2f}" if rec["gap_pp"] is not None else ""
        print(
            f"  [OK] {rec['run_id']} | Top-1={rec['top1_acc']:.2f}% "
            f"| MPCA={rec['mean_per_class_acc']:.2f}%{gap_txt}"
        )
    for err in summary["failed"]:
        print(f"  [FAIL] {err['run_id']}: {err['error']}", file=sys.stderr)

    return 0 if not summary["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
