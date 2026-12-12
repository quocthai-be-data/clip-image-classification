"""Linear Probe on frozen, L2-normalised CLIP features (report section 3.4).

Usage:
    res = sweep_c(X, y, Xv, yv)            # X: (N, D) float32 support, y: (N,) labels; Xv/yv: fixed 4 imgs/class validation
    pred = predict(res["best"], res["classes"], X_test)
    save("tuning/cifar10_k16_s1", res)     # weights of the chosen C + one log row per C
    best, classes = load("tuning/cifar10_k16_s1.npz")   # T2: score CIFAR-10.1 without refitting

Selection rule (section 3.6): highest validation Top-1, then highest validation mean per-class accuracy,
then the smaller C. On the balanced 4-images/class validation sets mean per-class accuracy equals Top-1, so
the middle step only matters for the unbalanced Aircraft parent levels (Family, Manufacturer).
Build the estimator INSIDE sweep_c (it does), so timing.measure(lambda: sweep_c(...)) times a cold sweep.
Features must be float32 (as encode.py writes them): float64 slows the fit ~5x and can flip near-ties in the C choice.
Only the weights of the chosen C are saved; other C values keep just their validation row in the log.
"""
import csv
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

C_GRID = (0.001, 0.01, 0.1, 1, 10, 100)
LOG_FIELDS = ("C", "val_top1", "val_mpca", "n_iter", "converged")


def top1(pred, y):
    return float(np.mean(pred == y))


def mpca(pred, y):
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def choose(rows):
    """Best row by (val Top-1, val mean per-class accuracy, smaller C)."""
    # round: equal mean per-class accuracies can differ by ~1e-16 and would otherwise beat the smaller-C tie-break
    return max(rows, key=lambda r: (r["val_top1"], round(r["val_mpca"], 12), -r["C"]))


def sweep_c(X, y, Xv, yv, grid=C_GRID, max_iter=1000, seed=2026):
    """Fit one logistic regression along an ascending C grid with warm_start; return all rows and the chosen one."""
    if len(np.unique(y)) <= 2:
        raise ValueError("multinomial coef_ layout assumed (binary problems store a single row)")
    clf = LogisticRegression(solver="lbfgs", max_iter=max_iter, random_state=seed, warm_start=True)
    rows = []
    for c in sorted(grid):
        clf.set_params(C=c)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf.fit(X, y)
        for w in caught:  # only ConvergenceWarning is consumed (into "converged"); show the rest to the caller
            if not issubclass(w.category, ConvergenceWarning):
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        pv = clf.predict(Xv)
        rows.append({
            "C": c, "val_top1": top1(pv, yv), "val_mpca": mpca(pv, yv),
            "n_iter": int(np.max(clf.n_iter_)),
            "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught),
            # copies: the shared estimator is overwritten at the next C
            "coef": clf.coef_.copy(), "intercept": clf.intercept_.copy(),
        })
    return {"rows": rows, "best": choose(rows), "classes": clf.classes_.copy()}


def predict(best, classes, X):
    """Class labels for features X using the stored weights (no estimator needed)."""
    return classes[np.argmax(X @ best["coef"].T + best["intercept"], axis=1)]


def save(prefix, res):
    """<prefix>.npz: weights of the chosen C; <prefix>_log.csv: one row per C (convergence log)."""
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    b = res["best"]
    classes = np.asarray(res["classes"])
    if classes.dtype == object:  # load() runs with allow_pickle=False
        classes = classes.astype(str)
    # f"{prefix}.npz", not with_suffix: a dot in the name ("cifar10.1_k16_s1") would be cut and runs overwrite each other
    np.savez(f"{prefix}.npz", coef=b["coef"], intercept=b["intercept"], C=b["C"], classes=classes)
    with open(f"{prefix}_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, LOG_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(res["rows"])


def load(npz_path):
    """Return (best, classes) in the form predict() expects."""
    d = np.load(npz_path)
    return {"coef": d["coef"], "intercept": d["intercept"], "C": float(d["C"])}, d["classes"]
