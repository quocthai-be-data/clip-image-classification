"""Self-check for splits/ and supports/. Run: .venv/Scripts/python.exe tests/test_splits.py"""
import csv
from collections import Counter
from pathlib import Path

R = Path(__file__).resolve().parent.parent
rd = lambda p: list(csv.DictReader(open(p)))
KS, SEEDS = (1, 2, 4, 8, 16), (1, 2, 3)
split = {n: rd(R / "splits" / f"{n}.csv") for n in ("cifar10", "caltech101", "cifar10_1_v6")}

for n, rows in split.items():
    ids = [r["image_id"] for r in rows]
    assert len(ids) == len(set(ids)), f"{n}: duplicate image_id"
for n in ("cifar10", "caltech101"):  # hashes never cross train/val/test (caltech has intra-set dupes, ignore those)
    h = {}
    for r in split[n]:
        h.setdefault(r["hash"], set()).add(r["split"])
    cross = [x for x, s in h.items() if len(s) > 1 and s & {"train", "val", "test"} and len(s & {"train", "val", "test"}) > 1]
    assert not cross, f"{n}: {len(cross)} hashes shared across splits"
    val = [r for r in split[n] if r["split"] == "val"]
    assert set(Counter(r["label"] for r in val).values()) == {4}
assert Counter(r["split"] for r in split["cifar10"]) == {"train": 49960, "val": 40, "test": 10000}
c10 = {r["hash"] for r in split["cifar10"]}
assert not c10 & {r["hash"] for r in split["cifar10_1_v6"]}
assert {r["split"] for r in split["cifar10_1_v6"]} == {"test"} and len(split["cifar10_1_v6"]) == 2000

for n in ("cifar10", "caltech101"):
    train = {r["image_id"] for r in split[n] if r["split"] == "train"}
    for s in SEEDS:
        prev = None
        for k in KS:
            rows = rd(R / "supports" / f"{n}_seed{s}_K{k}.csv")
            ids = [r["image_id"] for r in rows]
            assert set(ids) <= train and len(set(ids)) == len(ids)
            assert set(Counter(r["label"] for r in rows).values()) == {k}
            assert prev is None or set(prev) <= set(ids), f"{n} seed{s} K{k}: not a superset of previous K"
            prev = ids
print("all split checks passed")
