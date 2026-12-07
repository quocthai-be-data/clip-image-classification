"""
Unit tests cho công cụ vẽ src/plot_results.py (P7 - CV-21 - Trần Đăng Khoa).
Kiểm chứng xuất thành công 4 biểu đồ PNG độ phân giải cao từ dữ liệu kiểm thử.

Chạy:
    python -m unittest discover -s tests -p "test_plot_results.py" -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plot_results import (
    plot_kshot_curves,
    plot_ood_gap,
    plot_t3_hierarchy,
    plot_tip_adapter_heatmap,
)


class TestPlotResults(unittest.TestCase):
    def test_generate_all_four_chart_types(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            p1 = plot_kshot_curves(
                "FGVC-Aircraft (Test)",
                [1, 2, 4, 8, 16],
                20.0,
                [18.0, 22.0, 26.0, 31.0, 36.0],
                [1.1, 1.0, 0.8, 0.7, 0.5],
                [21.5, 24.0, 28.0, 33.0, 38.5],
                [0.9, 0.8, 0.7, 0.6, 0.4],
                d / "kshot.png",
            )
            p2 = plot_tip_adapter_heatmap(
                "CIFAR-10",
                [0.0, 0.5, 1.0, 2.0, 4.0],
                [1.0, 2.0, 4.0, 8.0, 16.0],
                np.linspace(80.0, 92.0, 25).reshape(5, 5),
                best_alpha=4.0,
                best_beta=16.0,
                out_path=d / "heatmap.png",
            )
            p3 = plot_ood_gap(
                ["Zero-shot", "LP (K=16)", "Tip (K=16)"],
                [89.0, 92.0, 93.0],
                [83.3, 84.5, 86.2],
                d / "ood_gap.png",
            )
            p4 = plot_t3_hierarchy(
                ["Zero-shot", "Linear Probe (K=16)", "Tip-Adapter (K=16)"],
                [35.0, 52.0, 56.0],
                [28.0, 44.0, 48.0],
                [20.0, 35.0, 39.0],
                [12.0, 26.0, 31.0],
                [61.0, 74.0, 79.0],
                [29.0, 46.0, 50.0],
                [36.0, 55.0, 59.0],
                d / "t3_hierarchy.png",
            )
            for p in (p1, p2, p3, p4):
                self.assertTrue(p.exists() and p.stat().st_size > 10_000)


if __name__ == "__main__":
    unittest.main()
