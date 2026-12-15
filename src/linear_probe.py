"""Linear Probe on frozen, L2-normalised CLIP features (report section 3.4).

Usage:
    res = sweep_c(X, y, Xv, yv)            # X: (N, D) float32 support, y: (N,) labels; Xv/yv: fixed 4 imgs/class validation
    pred = predict(res["best"], res["classes"], X_test)
    save("tuning/cifar10_k16_s1", res)     # weights of the chosen C + one log row per C
    best, classes = load("tuning/cifar10_k16_s1.npz")   # T2: score CIFAR-10.1 without refitting

Selection rule (section 3.6): highest validation Top-1, then highest validation mean per-class accuracy,
then the smaller C. On the balanced 4-images/class validation sets mean per-class accuracy equals Top-1, so
the middle step only matters for the unbalanced Aircraft parent levels (Family, Manufacturer).
Metrics are percentages in [0, 100] and come from evaluate.compute_classification_metrics, the same scale and
code as Zero-shot, Tip-Adapter and the aggregator. Support and validation features are checked with
evaluate.validate_feature_array (float32, (N, 512), finite, L2 <= 1e-4) before any fit.
Build the estimator INSIDE sweep_c (it does), so timing.measure(lambda: sweep_c(...)) times a cold sweep.
Features must be float32 (as encode.py writes them): float64 slows the fit ~5x and can flip near-ties in the C choice.
Only the weights of the chosen C are saved; other C values keep just their validation row in the log.
"""
import csv
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
from evaluate import compute_classification_metrics, validate_feature_array

C_GRID = (0.001, 0.01, 0.1, 1, 10, 100)
LOG_FIELDS = ("C", "val_top1", "val_mpca", "n_iter", "converged")


TIE_DECIMALS = 9  # accuracies are percentages; float noise (~1e-14) must not decide between two C values


def top1(pred, y):
    return compute_classification_metrics(y, pred)["top1_acc"]


def mpca(pred, y):
    return compute_classification_metrics(y, pred)["mean_per_class_acc"]


def choose(rows):
    """Best row by (val Top-1, val mean per-class accuracy, smaller C)."""
    # both metrics are rounded: two equal accuracies can differ by float noise and would otherwise beat the smaller C
    return max(rows, key=lambda r: (round(r["val_top1"], TIE_DECIMALS), round(r["val_mpca"], TIE_DECIMALS), -r["C"]))


def _check_split(X, y, name):
    """Feature contract (float32, (N, 512), finite, L2) plus one label per row."""
    validate_feature_array(X, name=name)
    if np.ndim(y) != 1 or len(y) != len(X):
        raise ValueError(f"{name}: need one label per row, got {len(X)} rows and labels of shape {np.shape(y)}")


def sweep_c(X, y, Xv, yv, grid=C_GRID, max_iter=1000, seed=2026):
    """Fit one logistic regression along an ascending C grid with warm_start; return all rows and the chosen one."""
    _check_split(X, y, "support")
    _check_split(Xv, yv, "validation")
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
        m = compute_classification_metrics(yv, pv)
        rows.append({
            "C": c, "val_top1": m["top1_acc"], "val_mpca": m["mean_per_class_acc"],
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
