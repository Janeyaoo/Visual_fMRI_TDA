"""Circular ridge readout of either physical angles or the training-set H1 coordinate."""
import numpy as np
from scipy.linalg import solve

import inference15 as base


def candidates():
    return [dict(penalty=p, topology_weight=w) for p in (0.03, 0.3, 3.0) for w in (0.5, 1.0)]


def fit(scans, train, source, params, use_tda):
    mask = np.logical_and.reduce([scans[s, source].valid for s in train])
    frames = [base.centered_for_decoder(scans[s, source], mask) for s in train]
    angle = base.quad.phase_radians(source)
    if use_tda:
        patterns = [base.quad.unit(x.reshape(5, 16, -1).mean(axis=0)) for x in frames]
        h1, info = base.quad.circular_coordinates(base.quad.unit(np.mean(patterns, axis=0)), angle)
        if not info["usable"]:
            raise ValueError("No usable circular coordinate in source fold")
        angle = angle + params["topology_weight"] * np.angle(np.exp(1j * (h1 - angle)))
    x = np.concatenate([base.quad.unit(f) for f in frames])
    targets = np.tile(np.column_stack([np.cos(angle), np.sin(angle)]), (5 * len(train), 1))
    x_mean, target_mean = x.mean(axis=0), targets.mean(axis=0)
    x -= x_mean
    gram = x.T @ x
    penalty = params["penalty"] * np.trace(gram) / gram.shape[0]
    gram.flat[::gram.shape[0] + 1] += penalty
    coefficients = solve(gram, x.T @ (targets - target_mean), assume_a="pos")
    return dict(mask=mask, coefficients=coefficients, intercept=target_mean - x_mean @ coefficients)


def predict(model, scan):
    x = base.quad.unit(base.centered_for_decoder(scan, model["mask"]))
    scores = x @ model["coefficients"] + model["intercept"]
    return np.arctan2(scores[:, 1], scores[:, 0])
