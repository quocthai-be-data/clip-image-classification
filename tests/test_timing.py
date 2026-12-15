"""Self-check for src/timing.py. Run: .venv/Scripts/python.exe tests/test_timing.py"""
import csv, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from timing import FIELDS, log_timing, measure

calls = []
stats = measure(lambda: (calls.append(1), time.sleep(0.01)), warmup=2, repeats=3)
assert len(calls) == 5, "warm-up (2) + repeats (3) calls expected"
assert len(stats["seconds"]) == 3, "warm-up must not be timed"
assert all(s >= 0.01 for s in stats["seconds"]), stats["seconds"]
assert stats["device"] == "cpu" and stats["peak_mem_mb"] is None
assert measure(lambda: 42, warmup=0, repeats=1)["result"] == 42

import torch
if torch.cuda.is_available():
    g = measure(lambda: torch.randn(1024, 1024, device="cuda") @ torch.randn(1024, 1024, device="cuda"), device="cuda")
    assert g["device"] == "cuda" and g["peak_mem_mb"] > 0, g

with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "timing.csv"
    log_timing(p, "cifar10__all", "", "encode_shared", stats)
    log_timing(p, "cifar10__all", "base__cifar10__default__linear_probe__k1__s1", "prepare", stats)
    rows = list(csv.DictReader(open(p)))
    assert list(rows[0]) == FIELDS and len(rows) == 6
    assert [r["run_id"] for r in rows[:3]] == ["", "", ""] and rows[3]["phase"] == "prepare"
    for bad in (("cifar10__all", "x", "encode_shared"), ("cifar10__all", "", "prepare"), ("cifar10__all", "x", "oops")):
        try:
            log_timing(p, *bad, stats)
        except AssertionError:
            continue
        raise SystemExit(f"expected AssertionError for {bad}")
print("all timing checks passed")
