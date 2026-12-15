"""
Triển khai Tip-Adapter bản Training-Free cho đồ án CLIP Few-Shot (P5 - CV-15 - Trần Đăng Khoa).
Tuân thủ nghiêm ngặt protocol.yaml:
- Khóa cứng bản không huấn luyện (cấm cập nhật gradient / cấm Tip-Adapter-F).
- Hệ số nhánh văn bản Zero-shot cố định logit_scale = 100.0.
- Lưới tìm kiếm mặc định: alpha in {0, 0.5, 1, 2, 4}, beta in {1, 2, 4, 8, 16}.
- Tiêu chí chọn trên Validation: Top-1 cao nhất -> Mean Per-class cao nhất -> alpha nhỏ hơn -> beta nhỏ hơn.
- Bắt buộc hỗ trợ kiểm chứng biên alpha = 0.0 khớp tuyệt đối Zero-shot.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from evaluate import compute_classification_metrics, validate_feature_array


DEFAULT_ALPHA_GRID = (0.0, 0.5, 1.0, 2.0, 4.0)
DEFAULT_BETA_GRID = (1.0, 2.0, 4.0, 8.0, 16.0)
DEFAULT_LOGIT_SCALE = 100.0
TIE_DECIMALS = 9


@dataclass(frozen=True)
class TipAdapterCache:
    """Bộ nhớ đệm Key-Value cố định (training-free) cho Tip-Adapter."""

    keys: np.ndarray        # shape (NK, D), float32, L2-normalized
    values: np.ndarray      # shape (NK, C), float32, one-hot
    num_classes: int
    feature_dim: int

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            keys=self.keys,
            values=self.values,
            num_classes=np.array([self.num_classes], dtype=np.int32),
        )

    @classmethod
    def load(cls, path: Path) -> "TipAdapterCache":
        with np.load(path, allow_pickle=False) as data:
            keys = data["keys"].astype(np.float32)
            values = data["values"].astype(np.float32)
            num_classes = int(data["num_classes"][0])
        return cls(keys=keys, values=values, num_classes=num_classes, feature_dim=int(keys.shape[1]))


def build_cache(
    train_features: np.ndarray,
    train_labels: Sequence[int],
    num_classes: int,
    l2_tolerance: float = 1e-4,
) -> TipAdapterCache:
    """Dựng bộ nhớ đệm Key-Value từ đặc trưng CLIP đóng băng của tập support."""
    feats = np.asarray(train_features)
    if feats.ndim != 2:
        raise ValueError(f"support_features: shape phải là 2D (N, D), nhận được {feats.shape}")
    validate_feature_array(feats, expected_dim=feats.shape[1], l2_tolerance=l2_tolerance, name="support_features")
    labels = np.asarray(list(train_labels), dtype=np.int64)
    if labels.shape[0] != feats.shape[0]:
        raise ValueError(f"Số nhãn ({labels.shape[0]}) không khớp số mẫu ({feats.shape[0]}).")
    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError(f"Nhãn lớp phải nằm trong [0, {num_classes - 1}].")

    one_hot = np.zeros((labels.shape[0], num_classes), dtype=np.float32)
    one_hot[np.arange(labels.shape[0]), labels] = 1.0
    return TipAdapterCache(
        keys=feats,
        values=one_hot,
        num_classes=int(num_classes),
        feature_dim=int(feats.shape[1]),
    )


def zero_shot_logits(
    features: np.ndarray,
    text_weights: np.ndarray,
    logit_scale: float = DEFAULT_LOGIT_SCALE,
) -> np.ndarray:
    """Tính logits nhánh Zero-shot CLIP với logit_scale cố định (mặc định 100.0)."""
    feats = np.asarray(features, dtype=np.float32)
    weights = np.asarray(text_weights, dtype=np.float32)
    if feats.shape[1] != weights.shape[1]:
        raise ValueError(f"Lệch chiều đặc trưng: {feats.shape[1]} != {weights.shape[1]}")
    return (float(logit_scale) * (feats @ weights.T)).astype(np.float32)


def tip_adapter_logits(
    features: np.ndarray,
    cache: TipAdapterCache,
    text_weights: np.ndarray,
    alpha: float,
    beta: float,
    logit_scale: float = DEFAULT_LOGIT_SCALE,
) -> np.ndarray:
    """Tính logits tổng hợp Tip-Adapter: alpha * exp(-beta*(1 - f @ F^T)) @ L + scale * (f @ W^T)."""
    feats = np.asarray(features, dtype=np.float32)
    zs = zero_shot_logits(feats, text_weights, logit_scale=logit_scale)
    if alpha == 0.0:
        return zs

    affinity = np.clip(feats @ cache.keys.T, -1.0, 1.0)
    # Công thức gốc Zhang et al. (2022): phi(x) = exp(-beta * (1 - x))
    weights_cache = np.exp(-float(beta) * (1.0 - affinity)).astype(np.float32)
    cache_term = (weights_cache @ cache.values).astype(np.float32)
    return (float(alpha) * cache_term + zs).astype(np.float32)


def verify_alpha_zero_boundary(
    features: np.ndarray,
    cache: TipAdapterCache,
    text_weights: np.ndarray,
    beta: float = 1.0,
    logit_scale: float = DEFAULT_LOGIT_SCALE,
    atol: float = 1e-5,
) -> float:
    """Kiểm chứng biên alpha=0 khớp tuyệt đối Zero-shot trong dung sai số chấm động."""
    zs = zero_shot_logits(features, text_weights, logit_scale=logit_scale)
    tip0 = tip_adapter_logits(features, cache, text_weights, alpha=0.0, beta=beta, logit_scale=logit_scale)
    max_diff = float(np.max(np.abs(tip0 - zs)))
    if max_diff > atol:
        raise AssertionError(f"Vi phạm kiểm tra biên alpha=0: max_diff={max_diff:.2e} > {atol:.2e}")
    return max_diff


def tune_tip_adapter(
    val_features: np.ndarray,
    val_labels: Sequence[int],
    cache: TipAdapterCache,
    text_weights: np.ndarray,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    beta_grid: Sequence[float] = DEFAULT_BETA_GRID,
    logit_scale: float = DEFAULT_LOGIT_SCALE,
) -> dict[str, Any]:
    """Duyệt lưới (alpha, beta) trên tập Validation và chọn theo quy tắc phá hòa của nhóm."""
    alphas = sorted(float(a) for a in alpha_grid)
    betas = sorted(float(b) for b in beta_grid)
    if not alphas or not betas:
        raise ValueError("alpha_grid và beta_grid không được rỗng.")
    if any(a < 0.0 for a in alphas):
        raise ValueError(f"Mọi giá trị alpha phải >= 0, nhận được {alphas}.")
    if any(b <= 0.0 for b in betas):
        raise ValueError(f"Mọi giá trị beta phải > 0, nhận được {betas}.")

    val_x = np.asarray(val_features)
    validate_feature_array(val_x, expected_dim=cache.feature_dim, name="val_features")
    weights = np.asarray(text_weights)
    validate_feature_array(weights, expected_dim=cache.feature_dim, name="text_weights")
    if weights.shape[0] != cache.num_classes:
        raise ValueError(f"text_weights có {weights.shape[0]} lớp != cache.num_classes ({cache.num_classes}).")

    val_y = list(val_labels)
    if len(val_y) != val_x.shape[0]:
        raise ValueError(f"Số nhãn val ({len(val_y)}) không khớp số mẫu ({val_x.shape[0]}).")

    max_alpha0_diff = verify_alpha_zero_boundary(
        val_x, cache, weights, beta=betas[0], logit_scale=logit_scale
    )

    zs = zero_shot_logits(val_x, weights, logit_scale=logit_scale)
    affinity = np.clip(val_x @ cache.keys.T, -1.0, 1.0)
    classes = list(range(cache.num_classes))

    records: list[dict[str, Any]] = []
    best_record: dict[str, Any] | None = None
    best_sort_key: tuple[float, float, float, float] | None = None

    for beta in betas:
        cache_term = (np.exp(-beta * (1.0 - affinity)).astype(np.float32) @ cache.values).astype(np.float32)
        for alpha in alphas:
            logits = zs if alpha == 0.0 else (alpha * cache_term + zs)
            preds = np.argmax(logits, axis=1).tolist()
            metrics = compute_classification_metrics(val_y, preds, classes=classes)
            rec = {
                "alpha": alpha,
                "beta": beta,
                "val_top1_acc": metrics["top1_acc"],
                "val_mean_per_class_acc": metrics["mean_per_class_acc"],
            }
            records.append(rec)

            # Tối đa hóa (top1, mean_per_class), hòa ưu tiên alpha nhỏ hơn rồi beta nhỏ hơn
            sort_key = (
                round(metrics["top1_acc"], TIE_DECIMALS),
                round(metrics["mean_per_class_acc"], TIE_DECIMALS),
                -alpha,
                -beta,
            )
            if best_sort_key is None or sort_key > best_sort_key:
                best_sort_key = sort_key
                best_record = rec

    assert best_record is not None
    return {
        "best_alpha": float(best_record["alpha"]),
        "best_beta": float(best_record["beta"]),
        "best_val_top1_acc": float(best_record["val_top1_acc"]),
        "best_val_mean_per_class_acc": float(best_record["val_mean_per_class_acc"]),
        "alpha_zero_max_diff": max_alpha0_diff,
        "grid_results": records,
    }


def run_tip_adapter_experiment(
    support_features: np.ndarray,
    support_labels: Sequence[int],
    val_features: np.ndarray,
    val_labels: Sequence[int],
    test_features: np.ndarray,
    test_labels: Sequence[int],
    text_weights: np.ndarray,
    num_classes: int,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    beta_grid: Sequence[float] = DEFAULT_BETA_GRID,
    logit_scale: float = DEFAULT_LOGIT_SCALE,
    save_cache_path: Path | None = None,
    save_tuning_path: Path | None = None,
) -> dict[str, Any]:
    """Chạy trọn quy trình Tip-Adapter (training-free) từ support -> tune Val -> chấm Test."""
    cache = build_cache(support_features, support_labels, num_classes=num_classes)
    if save_cache_path is not None:
        cache.save(save_cache_path)

    tuning = tune_tip_adapter(
        val_features=val_features,
        val_labels=val_labels,
        cache=cache,
        text_weights=text_weights,
        alpha_grid=alpha_grid,
        beta_grid=beta_grid,
        logit_scale=logit_scale,
    )
    if save_tuning_path is not None:
        save_tuning_path.parent.mkdir(parents=True, exist_ok=True)
        save_tuning_path.write_text(json.dumps(tuning, ensure_ascii=False, indent=2), encoding="utf-8")

    test_x = np.asarray(test_features)
    validate_feature_array(test_x, expected_dim=cache.feature_dim, name="test_features")
    test_y = list(test_labels)
    if len(test_y) != test_x.shape[0]:
        raise ValueError(f"Số nhãn test ({len(test_y)}) không khớp số mẫu ({test_x.shape[0]}).")

    test_logits = tip_adapter_logits(
        features=test_x,
        cache=cache,
        text_weights=text_weights,
        alpha=tuning["best_alpha"],
        beta=tuning["best_beta"],
        logit_scale=logit_scale,
    )
    test_preds = np.argmax(test_logits, axis=1).tolist()
    test_metrics = compute_classification_metrics(
        test_y, test_preds, classes=list(range(cache.num_classes))
    )

    return {
        "best_alpha": tuning["best_alpha"],
        "best_beta": tuning["best_beta"],
        "val_top1_acc": tuning["best_val_top1_acc"],
        "val_mean_per_class_acc": tuning["best_val_mean_per_class_acc"],
        "test_top1_acc": test_metrics["top1_acc"],
        "test_mean_per_class_acc": test_metrics["mean_per_class_acc"],
        "alpha_zero_max_diff": tuning["alpha_zero_max_diff"],
        "test_preds": test_preds,
        "test_logits": test_logits,
        "cache": cache,
        "tuning": tuning,
    }
