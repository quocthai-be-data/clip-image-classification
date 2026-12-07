"""Build splits/ and supports/ for CIFAR-10, Caltech-101 (CoOp protocol) and CIFAR-10.1 v6.

Run from project root:  .venv/Scripts/python.exe src/prepare_data.py
Deterministic: every shuffle is driven by an explicit seed (2026 for selected val, 1/2/3 for supports).
hash column (sha256): pixel bytes (decoded RGB uint8) for the CIFAR family so cross-set overlap is detectable,
file bytes for Caltech-101 JPEGs.
"""
import csv, hashlib, random, sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SPLITS, SUPPORTS = ROOT / "splits", ROOT / "supports"
VAL_SEED, SUPPORT_SEEDS, KS, VAL_PER_CLASS = 2026, (1, 2, 3), (1, 2, 4, 8, 16), 4
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
CALTECH_IGNORED = {"BACKGROUND_Google", "Faces_easy"}  # CoOp / Tip-Adapter
CALTECH_RENAME = {"airplanes": "airplane", "Faces": "face", "Leopards": "leopard", "Motorbikes": "motorbike"}
FIELDS = ["image_id", "path", "label", "class_name", "split", "hash"]


def write_csv(path, rows, fields):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def px_hash(arr):
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).hexdigest()


def by_class(rows):
    d = {}
    for r in sorted(rows, key=lambda r: r["image_id"]):
        d.setdefault(r["label"], []).append(r)
    return d


def pick_val(pool, seed):
    """4 imgs/class from pool; returns (val_rows, rest_rows). One RNG, classes in label order."""
    rng, val, ids = np.random.default_rng(seed), [], set()
    pc = by_class(pool)
    for c in sorted(pc):
        for i in rng.permutation(len(pc[c]))[:VAL_PER_CLASS]:
            val.append(pc[c][i]); ids.add(pc[c][i]["image_id"])
    return val, [r for r in pool if r["image_id"] not in ids]


def make_supports(name, train):
    """Per seed: per-class permutation of train, first 16 -> K sets are prefixes of each other."""
    pc = by_class(train)
    for s in SUPPORT_SEEDS:
        rng = np.random.default_rng(s)
        order = {c: [pc[c][i] for i in rng.permutation(len(pc[c]))[: max(KS)]] for c in sorted(pc)}
        for k in KS:
            rows = [{k2: r[k2] for k2 in ("image_id", "label", "class_name")} for c in order for r in order[c][:k]]
            write_csv(SUPPORTS / f"{name}_seed{s}_K{k}.csv", rows, ["image_id", "label", "class_name"])


def cifar10():
    d = ROOT / "cifar-10"
    if not (d / "train").is_dir():
        import py7zr
        print("extracting cifar-10/train.7z ...")
        with py7zr.SevenZipFile(d / "train.7z") as z:
            z.extractall(d)
    lab = {int(i): c for i, c in (l.strip().split(",") for l in open(d / "trainLabels.csv").readlines()[1:])}
    assert len(lab) == 50000 and set(lab.values()) == set(CIFAR10_CLASSES)
    rows = []
    for i in sorted(lab):
        p = d / "train" / f"{i}.png"
        rows.append(dict(image_id=f"cifar10/train/{i:05d}", path=p.relative_to(ROOT).as_posix(),
                         label=CIFAR10_CLASSES.index(lab[i]), class_name=lab[i], split="train",
                         hash=px_hash(np.asarray(Image.open(p).convert("RGB")))))
    val, train = pick_val(rows, VAL_SEED)
    for r in val: r["split"] = "val"
    assert len(val) == 40 and len(train) == 49960
    # official test set (10k) for ID accuracy in T2; id N <-> torchvision test index N-1, like train
    import pickle
    tb = pickle.load(open(ROOT / "cifar-10-official/cifar-10-batches-py/test_batch", "rb"), encoding="bytes")
    tx, ty = tb[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), tb[b"labels"]
    test = [dict(image_id=f"cifar10/test/{i + 1:05d}", path=f"cifar-10-official/cifar-10-batches-py/test_batch[{i}]",
                 label=ty[i], class_name=CIFAR10_CLASSES[ty[i]], split="test", hash=px_hash(tx[i])) for i in range(10000)]
    write_csv(SPLITS / "cifar10.csv", train + val + test, FIELDS)
    make_supports("cifar10", train)
    return {r["hash"] for r in rows + test}


def caltech101():
    d = ROOT / "caltech-101"
    classes = sorted(p.name for p in d.iterdir() if p.is_dir() and p.name not in CALTECH_IGNORED)
    assert len(classes) == 100
    rnd, parts = random.Random(1), {"train": [], "val_pool": [], "test": []}  # CoOp: 50/20/30 per class
    for li, c in enumerate(classes):
        imgs = sorted(p.name for p in (d / c).glob("*.jpg"))
        rnd.shuffle(imgs)
        n_tr, n_va = round(len(imgs) * 0.5), round(len(imgs) * 0.2)
        cuts = {"train": imgs[:n_tr], "val_pool": imgs[n_tr:n_tr + n_va], "test": imgs[n_tr + n_va:]}
        assert all(cuts.values())
        for sp, names in cuts.items():
            for n in names:
                p = d / c / n
                parts[sp].append(dict(image_id=f"caltech101/{c}/{n}", path=p.relative_to(ROOT).as_posix(), label=li,
                                      class_name=CALTECH_RENAME.get(c, c), split=sp,
                                      hash=hashlib.sha256(p.read_bytes()).hexdigest()))
    assert [len(parts[s]) for s in ("train", "val_pool", "test")] == [4128, 1649, 2465], "CoOp counts differ"
    val, rest = pick_val(parts["val_pool"], VAL_SEED)
    for r in val: r["split"] = "val"
    write_csv(SPLITS / "caltech101.csv", parts["train"] + val + rest + parts["test"], FIELDS)
    make_supports("caltech101", parts["train"])


def cifar10_1(train_hashes):
    d = ROOT / "cifar-10.1"
    x, y = np.load(d / "cifar10.1_v6_data.npy"), np.load(d / "cifar10.1_v6_labels.npy")
    assert x.shape == (2000, 32, 32, 3) and x.dtype == np.uint8 and y.shape == (2000,)
    assert set(y.tolist()) == set(range(10)), "labels must be 0..9 in CIFAR-10 order"
    rows = [dict(image_id=f"cifar10.1_v6/{i:04d}", path=f"cifar-10.1/cifar10.1_v6_data.npy[{i}]", label=int(y[i]),
                 class_name=CIFAR10_CLASSES[y[i]], split="test", hash=px_hash(x[i])) for i in range(2000)]
    assert not {r["hash"] for r in rows} & train_hashes, "CIFAR-10.1 overlaps CIFAR-10 train"
    write_csv(SPLITS / "cifar10_1_v6.csv", rows, FIELDS)


if __name__ == "__main__":
    h = cifar10(); caltech101(); cifar10_1(h)
    for p in sorted(SPLITS.glob("*.csv")):
        n = {}
        for r in csv.DictReader(open(p)): n[r["split"]] = n.get(r["split"], 0) + 1
        print(p.name, n)
    print(len(list(SUPPORTS.glob("*.csv"))), "support files")
