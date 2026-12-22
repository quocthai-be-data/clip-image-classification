"""
Công cụ vẽ biểu đồ dùng chung cho đồ án CLIP Few-Shot (P7 - CV-21 - Trần Đăng Khoa).
Xuất PNG độ phân giải 300 DPI sắc nét cho báo cáo LaTeX và Slide bảo vệ:
1. Biểu đồ đường theo K-shot kèm Mean +- Sample Std (ddof=1) và mốc Zero-shot CLIP.
2. Bản đồ nhiệt (Heatmap) độ nhạy siêu tham số (alpha, beta) của Tip-Adapter trên Validation.
3. Biểu đồ T2 (OOD Shift): đối chiếu Accuracy ID vs OOD và Gap_pp.
4. Biểu đồ T3 (Nhãn phân cấp 3 tầng): Level Acc, Exact-path Acc, Consistency Rate, Ancestor Acc.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.5,
        "figure.dpi": 150,
    }
)


def plot_kshot_curves(
    dataset_title: str,
    k_values: Sequence[int],
    zero_shot_acc: float,
    lp_means: Sequence[float],
    lp_stds: Sequence[float],
    tip_means: Sequence[float],
    tip_stds: Sequence[float],
    out_path: Path,
) -> Path:
    """Vẽ đường hiệu năng theo K-shot kèm thanh sai số Mean +- Std và mốc Zero-shot."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ks = np.asarray(k_values, dtype=np.int32)
    x_pos = np.arange(len(ks))

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.axhline(zero_shot_acc, color="#475569", linestyle="--", linewidth=1.6, label=f"Zero-shot CLIP (K=0: {zero_shot_acc:.2f}%)")
    ax.errorbar(
        x_pos, lp_means, yerr=lp_stds, marker="o", linewidth=2.0, capsize=4,
        color="#2563EB", label="Linear Probe (Mean ± Std)",
    )
    ax.errorbar(
        x_pos, tip_means, yerr=tip_stds, marker="s", linewidth=2.0, capsize=4,
        color="#D97706", label="Tip-Adapter training-free (Mean ± Std)",
    )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"K={k}" for k in ks])
    ax.set_xlabel("Ngân sách mẫu hỗ trợ mỗi lớp (K-shot)")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title(f"Hiệu năng thích nghi ít mẫu trên {dataset_title}")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_tip_adapter_heatmap(
    dataset_title: str,
    alphas: Sequence[float],
    betas: Sequence[float],
    acc_matrix: np.ndarray,
    best_alpha: float,
    best_beta: float,
    out_path: Path,
) -> Path:
    """Vẽ heatmap độ nhạy (alpha, beta) trên Validation; acc_matrix shape = (len(alphas), len(betas))."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    im = ax.imshow(acc_matrix, cmap="YlGnBu", aspect="auto")

    ax.set_xticks(np.arange(len(betas)))
    ax.set_xticklabels([str(b) for b in betas])
    ax.set_yticks(np.arange(len(alphas)))
    ax.set_yticklabels([str(a) for a in alphas])
    ax.set_xlabel("Tham số độ nhọn β")
    ax.set_ylabel("Trọng số nhánh cache α")
    ax.set_title(f"Độ nhạy siêu tham số Tip-Adapter trên Val ({dataset_title})")

    vmin, vmax = float(np.min(acc_matrix)), float(np.max(acc_matrix))
    mid = 0.5 * (vmin + vmax)
    for i, a in enumerate(alphas):
        for j, b in enumerate(betas):
            val = float(acc_matrix[i, j])
            color = "white" if val > mid else "#0F172A"
            is_best = (abs(float(a) - best_alpha) < 1e-9) and (abs(float(b) - best_beta) < 1e-9)
            txt = f"{val:.2f}*" if is_best else f"{val:.2f}"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontweight="bold" if is_best else "normal")

    fig.colorbar(im, ax=ax, label="Validation Top-1 (%)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_ood_gap(
    labels: Sequence[str],
    id_accs: Sequence[float],
    ood_accs: Sequence[float],
    out_path: Path,
) -> Path:
    """Vẽ biểu đồ cột đối chiếu ID (CIFAR-10) vs OOD (CIFAR-10.1 v6) và Gap_pp."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    b1 = ax.bar(x - width / 2, id_accs, width, label="ID: CIFAR-10", color="#0EA5E9")
    b2 = ax.bar(x + width / 2, ood_accs, width, label="OOD: CIFAR-10.1 v6", color="#F97316")

    for i, (r1, r2) in enumerate(zip(b1, b2)):
        gap = float(id_accs[i]) - float(ood_accs[i])
        top = max(r1.get_height(), r2.get_height())
        ax.text(x[i], top + 1.2, f"Gap (pp)\n{gap:+.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")  # hai dòng để 7 nhóm không đè nhau

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_ylim(0, max(max(id_accs), max(ood_accs)) + 14.0)  # chừa chỗ cho nhãn Gap hai dòng
    ax.set_title("Thách thức T2: Độ bền vững chuyển phân phối\n(CIFAR-10 → CIFAR-10.1 v6)")
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False)  # ngoài vùng vẽ, không che nhãn
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_t3_hierarchy(
    methods: Sequence[str],
    level_m: Sequence[float],
    level_f: Sequence[float],
    level_v: Sequence[float],
    exact_path: Sequence[float],
    consistency: Sequence[float],
    anc_f: Sequence[float],
    anc_m: Sequence[float],
    out_path: Path,
) -> Path:
    """Vẽ biểu đồ tổng hợp 4 nhóm độ đo phân cấp T3 theo phương pháp."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(methods))
    w = 0.11

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    series = [
        ("Level Acc (Mfg)", level_m, "#1D4ED8"),
        ("Level Acc (Family)", level_f, "#3B82F6"),
        ("Level Acc (Variant)", level_v, "#93C5FD"),
        ("Exact-path Acc", exact_path, "#DC2626"),
        ("Consistency Rate", consistency, "#16A34A"),
        ("Ancestor Acc (Family)", anc_f, "#F59E0B"),
        ("Ancestor Acc (Mfg)", anc_m, "#B45309"),
    ]
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2.0) * w
    for offset, (lbl, vals, color) in zip(offsets, series):
        ax.bar(x + offset, vals, w, label=lbl, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Tỷ lệ (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Thách thức T3: Đánh giá nhãn phân cấp 3 tầng trên FGVC-Aircraft")
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path
