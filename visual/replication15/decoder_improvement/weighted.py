"""Single-frame distance-weighted template decoding with source-only regional reliability."""
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference15 import centered_for_decoder, quad


def candidates():
    return [dict(reliability_power=p, kernel=k, h1_fraction=f)
            for p, k, f in product((0, 1, 2), ("knn3", "softmax4", "softmax12"), (0.35, 1.0))]


def _reliability(cycles):
    """Fraction of frame-level variation explained by tuning shared across people."""
    centered = cycles - cycles.mean(axis=(1, 2), keepdims=True)
    rms = np.sqrt((centered**2).mean(axis=(1, 2)))
    tuning = centered.mean(axis=1) / np.maximum(rms[:, None, :], 1e-12)
    covariances = [(tuning[a] * tuning[b]).mean(axis=0) for a, b in combinations(range(len(tuning)), 2)]
    return np.clip(np.mean(covariances, axis=0), 0, 1)


@lru_cache(maxsize=80)
def _coordinate(shape, template_bytes, source):
    # Several kernels and shrinkage values reuse the identical source geometry.
    templates = np.frombuffer(template_bytes, dtype=np.float64).reshape(shape)
    return quad.circular_coordinates(templates, quad.phase_radians(source))


def fit(scans, train, source, params, use_tda):
    if len(set(train)) < 2 or len(set(train)) != len(train):
        raise ValueError("Regional reliability needs at least two distinct source participants")
    mask = np.logical_and.reduce([scans[s, source].valid for s in train])
    cycles = np.stack([centered_for_decoder(scans[s, source], mask).reshape(5, 16, -1)
                       for s in train])
    reliability = _reliability(cycles)
    # Floor 0.05 prevents discarding poorly synchronized parcels entirely.
    # Square roots convert the intended squared-distance weight into a feature multiplier.
    multiplier = (0.05 + reliability)**(params["reliability_power"] / 2)
    person_templates = quad.unit(cycles.mean(axis=1) * multiplier)
    templates = np.ascontiguousarray(quad.unit(person_templates.mean(axis=0)), dtype=np.float64)
    angles = quad.phase_radians(source)
    usable = False
    if use_tda:
        coordinates, info = _coordinate(templates.shape, templates.tobytes(), source)
        usable = info["usable"]
        if usable:
            circular_residual = np.angle(np.exp(1j * (coordinates - angles)))
            angles = angles + params["h1_fraction"] * circular_residual
        else:
            # Follow the original constant-angle fallback if the training templates yield no ring.
            angles = np.zeros_like(angles)
    return dict(mask=mask, multiplier=multiplier, reliability=reliability, templates=templates,
                angles=angles, kernel=params["kernel"], h1_usable=usable)


def predict(model, scan):
    frames = quad.unit(centered_for_decoder(scan, model["mask"]) * model["multiplier"])
    templates = model["templates"]
    angles = model["angles"]
    kernel = str(model["kernel"])
    if kernel == "knn3":
        distances = cdist(frames, templates)
        neighbors = np.argsort(distances, axis=1)[:, :3]
        distances = np.take_along_axis(distances, neighbors, axis=1)
        votes = np.exp(1j * angles[neighbors]) / np.maximum(distances, 1e-10)
        return np.angle(votes.sum(axis=1))
    concentration = {"softmax4": 4, "softmax12": 12}[kernel]
    scores = concentration * (frames @ templates.T)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return np.angle(weights @ np.exp(1j * angles))
