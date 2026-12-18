"""Single-frame physical-angle ridge and four-class logistic decoding.

The caller supplies spatially centered signals on a training-defined parcel mask.
Only training frames enter fitting. The target matrix contains no time or phase column.
"""
import warnings

import numpy as np
from scipy.linalg import solve
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression


# Best physical-only circular ridge in the archived discovery grid (604/800).
RIDGE_PENALTY = 3.0
LOGISTIC_C_GRID = (0.1, 1.0, 10.0)


def _unit_rows(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def _training_data(cycles, physical):
    cycles = np.asarray(cycles, dtype=np.float64)
    physical = np.asarray(physical, dtype=np.float64)
    if cycles.ndim != 4 or physical.shape != (16,) or cycles.shape[2] != len(physical):
        raise ValueError("Expected person × cycle × 16 phase positions × parcels")
    frames = _unit_rows(cycles.reshape(-1, cycles.shape[-1]))
    angles = np.tile(physical, cycles.shape[0] * cycles.shape[1])
    quadrants = (np.floor((np.rad2deg(angles) % 360) / 90).astype(int)) % 4
    if not np.array_equal(np.unique(quadrants), np.arange(4)):
        raise ValueError("Training angles must span all four physical quadrants")
    return frames, angles, quadrants


def _logistic_labels(train, quadrants, test, c):
    # L2 multinomial log loss with intercept; all four training classes are balanced.
    model = LogisticRegression(C=c, penalty="l2", solver="lbfgs", fit_intercept=True,
                               tol=1e-8, max_iter=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(train, quadrants)
    return model.predict(test)


def predict_regression(cycles, physical, x, logistic_c):
    """Predict continuous ridge angles (radians) and integer logistic quadrants (0–3)."""
    train, angles, quadrants = _training_data(cycles, physical)
    test = _unit_rows(x)
    targets = np.column_stack([np.cos(angles), np.sin(angles)])
    x_mean = train.mean(axis=0)
    y_mean = targets.mean(axis=0)
    centered = train - x_mean
    gram = centered.T @ centered
    gram.flat[::gram.shape[0] + 1] += RIDGE_PENALTY * np.trace(gram) / gram.shape[0]
    coefficients = solve(gram, centered.T @ (targets - y_mean), assume_a="pos")
    intercept = y_mean - x_mean @ coefficients
    scores = test @ coefficients + intercept
    return {"ridge": np.arctan2(scores[:, 1], scores[:, 0]),
            "logistic": _logistic_labels(train, quadrants, test, logistic_c)}


def tune_logistic(folds):
    """Choose C by pooled hits in five-person, five-cycle opposite-direction LOPO.

    Each fold consists of (training cycles, training physical angles, test frames,
    opposite-direction test quadrant labels). Exact ties favour the smaller C.
    """
    hits = {c: 0 for c in LOGISTIC_C_GRID}
    count = 0
    for cycles, physical, x, target_quadrants in folds:
        train, _, quadrants = _training_data(cycles, physical)
        test = _unit_rows(x)
        truth = np.asarray(target_quadrants)
        if truth.shape != (len(test),) or not np.isin(truth, np.arange(4)).all():
            raise ValueError("Expected one zero-based quadrant for every validation frame")
        for c in LOGISTIC_C_GRID:
            prediction = _logistic_labels(train, quadrants, test, c)
            hits[c] += int(np.count_nonzero(prediction == truth))
        count += len(test)
    if not count:
        raise ValueError("No labeled discovery validation frames")
    selected = min(LOGISTIC_C_GRID, key=lambda c: (-hits[c], c))
    rows = [{"C": c, "hits": hits[c], "frames": count, "accuracy": hits[c] / count}
            for c in LOGISTIC_C_GRID]
    return selected, rows
