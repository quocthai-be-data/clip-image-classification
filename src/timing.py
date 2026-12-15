"""Timing helper for RQ4 (cost). Wraps any callable: warm-up, 3 timed repeats, peak CUDA memory.

Usage:
    stats = measure(lambda: sweep_c(X, y, Xv, yv))               # warm-up 1x (discarded), then 3x timed
    log_timing("results/timing.csv", "cifar10__train", "base__cifar10__default__linear_probe__k1__s1", "prepare", stats)

fn must not carry state between calls: build the estimator INSIDE fn (e.g. the whole C sweep). Timing
`clf.fit` on one warm_start=True object would make repeats 2-4 start from the previous solution and look ~free.
measure() also returns the last call's output under "result" (log_timing ignores it), so no extra rerun is needed.

phase: "encode_shared" (feature extraction shared by all methods, logged once per feature_task_id, run_id=""),
       "prepare" (fit / build cache per run), "infer" (scoring the test set per run).
Keeping encode_shared apart lets Chapter 4 report each method's own cost without the shared encoding cost.
"""
import csv, time
from pathlib import Path

FIELDS = ["feature_task_id", "run_id", "phase", "repeat", "seconds", "peak_mem_mb", "device"]
PHASES = ("encode_shared", "prepare", "infer")


def measure(fn, warmup=1, repeats=3, device="cpu"):
    """Call fn `warmup` times (discarded), then `repeats` times. Returns dict(seconds=[...], peak_mem_mb, device).

    `device` states where fn runs: "cuda" (CLIP encoding) syncs the GPU and records peak CUDA memory,
    "cpu" (sklearn Linear Probe fit) records no memory.
    shortcut: memory is peak CUDA allocation only (None on CPU), upgrade to process RSS if CPU-only memory is needed.
    """
    assert warmup >= 0 and repeats >= 1 and device in ("cpu", "cuda")
    torch = None
    if device == "cuda":
        import torch
    sync = torch.cuda.synchronize if torch else (lambda: None)
    for _ in range(warmup):
        fn()
    sync()
    if torch:
        torch.cuda.reset_peak_memory_stats()
    seconds = []
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        out = fn()
        sync()
        seconds.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated() / 2**20 if torch else None
    return {"seconds": seconds, "peak_mem_mb": peak, "device": device, "result": out}


def log_timing(path, feature_task_id, run_id, phase, stats):
    """Append one row per repeat to a CSV (header written once)."""
    assert phase in PHASES, phase
    assert (phase == "encode_shared") == (run_id == ""), "encode_shared has no run_id; other phases need one"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        for i, s in enumerate(stats["seconds"], 1):
            w.writerow({"feature_task_id": feature_task_id, "run_id": run_id, "phase": phase, "repeat": i,
                        "seconds": f"{s:.6f}",
                        "peak_mem_mb": "" if stats["peak_mem_mb"] is None else f"{stats['peak_mem_mb']:.1f}",
                        "device": stats["device"]})
