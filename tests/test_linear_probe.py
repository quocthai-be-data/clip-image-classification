"""Self-check for src/linear_probe.py on fake features (no CLIP needed).
Run: .venv/Scripts/python.exe tests/test_linear_probe.py"""
import csv, sys, tempfile, warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from linear_probe import C_GRID, LOG_FIELDS, choose, load, mpca, predict, save, sweep_c, top1

# Hard fake data (shared component + small class offsets + noise): validation Top-1 changes with C and the
# best C lands inside the grid, so a sweep that always returned rows[0] would be caught.
D, NC = 512, 6
rng = np.random.default_rng(3)
u = rng.normal(size=D); u /= np.linalg.norm(u)
means = rng.normal(size=(NC, D)) / np.sqrt(D) * 0.15
LABELS = 7 + 3 * np.arange(NC)  # not 0..NC-1, so predict() must return labels, not column indices


def fake(k):
    i = np.repeat(np.arange(NC), k)
    X = u + means[i] + rng.normal(size=(len(i), D)) / np.sqrt(D) * 0.6
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32), LABELS[i]


X, y = fake(4)       # K=4 support
Xv, yv = fake(4)     # fixed validation, 4 images/class
Xt, yt = fake(40)    # test
res = sweep_c(X, y, Xv, yv)
best, classes = res["best"], res["classes"]

# 1. ascending grid, one row per C, labels preserved, chosen C is inside the grid and not just the first row
assert [r["C"] for r in res["rows"]] == sorted(C_GRID)
assert np.array_equal(classes, LABELS)
assert len({r["val_top1"] for r in res["rows"]}) > 1 and best["C"] != res["rows"][0]["C"], [r["val_top1"] for r in res["rows"]]
assert not np.allclose(res["rows"][0]["coef"], res["rows"][-1]["coef"])

# 2. the stored weights of each row score like the estimator did, and reach the same optimum as a cold fit
for r in res["rows"]:
    pred = predict(r, classes, Xv)
    assert top1(pred, yv) == r["val_top1"] and mpca(pred, yv) == r["val_mpca"], r["C"]
    cold = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=2026, C=r["C"]).fit(X, y)
    assert np.mean(cold.predict(Xt) == predict(r, classes, Xt)) >= 0.99, r["C"]

# 3. metrics are percentages in [0, 100] like evaluate/Tip/Zero-shot; unbalanced case: Top-1 = 3/4,
#    mean per-class = (2/3 + 1) / 2
p, t = np.array([0, 0, 1, 1]), np.array([0, 0, 0, 1])
assert top1(p, t) == 75.0 and abs(mpca(p, t) - 100 * 5 / 6) < 1e-9
assert all(0 <= r["val_top1"] <= 100 and 0 <= r["val_mpca"] <= 100 for r in res["rows"])
from evaluate import compute_classification_metrics
m = compute_classification_metrics(yv, predict(best, classes, Xv))
assert best["val_top1"] == m["top1_acc"] and best["val_mpca"] == m["mean_per_class_acc"]  # same code, same numbers

# 4. selection rule: Top-1, then mean per-class accuracy, then smaller C (float noise must not decide)
row = lambda C, t, m: {"C": C, "val_top1": t, "val_mpca": m}
assert choose([row(1, 50.0, 40.0), row(10, 60.0, 10.0), row(100, 40.0, 90.0)])["C"] == 10
assert choose([row(1, 50.0, 40.0), row(10, 50.0, 60.0), row(100, 50.0, 50.0)])["C"] == 10
assert choose([row(0.1, 50.0, 50.0), row(1, 50.0, 50.0), row(10, 50.0, 50.0)])["C"] == 0.1
assert choose([row(0.1, 50.0, 61.41330891330891), row(1, 50.0, 61.41330891330892)])["C"] == 0.1
# near-tie in Top-1 itself: float noise must not pick the larger C (the other rows are equal)
assert choose([row(0.1, 50.0, 50.0), row(1, 50.00000000000001, 50.0)])["C"] == 0.1
assert choose([row(0.1, 50.0, 50.0), row(1, 50.0001, 50.0)])["C"] == 1  # a real difference still wins


# 5. deterministic
again = sweep_c(X, y, Xv, yv)
assert again["best"]["C"] == best["C"] and np.allclose(again["best"]["coef"], best["coef"])

# 6. non-convergence is reported (max_iter=2 cannot converge at large C) instead of being swallowed
short = sweep_c(X, y, Xv, yv, max_iter=2)
assert not all(r["converged"] for r in short["rows"]) and all(r["n_iter"] <= 2 for r in short["rows"])
assert all(r["converged"] for r in res["rows"])

# 7. warnings other than ConvergenceWarning reach the caller (K=1 with 30 classes: sklearn UserWarning)
X1 = rng.normal(size=(30, D)).astype(np.float32)
X1 /= np.linalg.norm(X1, axis=1, keepdims=True)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    sweep_c(X1, np.arange(30), X1, np.arange(30), grid=(1,))
assert any(issubclass(x.category, UserWarning) for x in w), [x.category.__name__ for x in w]

# 8. save / load round trip (T2 reuse without refitting); a dot in the prefix must not truncate the file name
with tempfile.TemporaryDirectory() as d:
    for name in ("fake_k4_s1", "cifar10.1_k16_s1"):
        save(Path(d) / name, res)
        b2, cls2 = load(Path(d) / f"{name}.npz")
        assert b2["C"] == best["C"] and np.array_equal(predict(b2, cls2, Xt), predict(best, classes, Xt))
        log = list(csv.DictReader(open(Path(d) / f"{name}_log.csv")))
        assert list(log[0]) == list(LOG_FIELDS) and len(log) == len(C_GRID)
    assert not (Path(d) / "cifar10.npz").exists()
    str_res = dict(res, classes=np.array([f"c{i}" for i in LABELS], dtype=object))  # e.g. a pandas string column
    save(Path(d) / "str_labels", str_res)
    assert list(load(Path(d) / "str_labels.npz")[1]) == [f"c{i}" for i in LABELS]

# 9. binary problems are rejected (coef_ layout differs)
two = y < LABELS[2]
try:
    sweep_c(X[two[: len(X)]], y[two[: len(y)]], Xv[yv < LABELS[2]], yv[yv < LABELS[2]])
except ValueError:
    pass
else:
    raise SystemExit("expected ValueError for a 2-class problem")
# 10. feature contract on support AND validation: float32, (N, 512), N > 0, finite, L2 <= 1e-4, one label per row
def rejects(fn, label):
    try:
        fn()
    except ValueError:
        return
    raise SystemExit(f"expected ValueError for {label}")


bad_cases = {
    "float64": X.astype(np.float64),
    "D=4": X[:, :4].copy(),
    "L2 norm 2": X * 2,
    "NaN": np.where(np.arange(X.size).reshape(X.shape) == 0, np.nan, X).astype(np.float32),
    "Inf": np.where(np.arange(X.size).reshape(X.shape) == 0, np.inf, X).astype(np.float32),
    "empty": X[:0],
}
for label, bad in bad_cases.items():
    rejects(lambda: sweep_c(bad, y[: len(bad)], Xv, yv), f"support {label}")
    rejects(lambda: sweep_c(X, y, bad, yv[: len(bad)]), f"validation {label}")
rejects(lambda: sweep_c(X, y[:-1], Xv, yv), "support label count")
rejects(lambda: sweep_c(X, y, Xv, yv[:-1]), "validation label count")
rejects(lambda: sweep_c(X, y.reshape(-1, 1), Xv, yv), "2-D support labels")
sweep_c(X, y, Xv, yv)  # a valid call still passes after all the rejected ones
print("all linear probe checks passed")
