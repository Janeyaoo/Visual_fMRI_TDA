"""Use parcel deletion effects on training H1 to weight a supervised periodic decoder."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np
from ripser import ripser
from scipy.stats import rankdata

REPLICATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPLICATION))
from decoder_improvement import curve, weighted
import inference15 as base


def candidates():
    return [dict(harmonics=h, noise_shrinkage=s, weight_power=p)
            for h, s, p in product((2, 3), (0.2, 0.5), (0.5, 1.0))]


def _lifetime(squared_distances):
    distance = np.sqrt(np.maximum(squared_distances, 0))
    diagram = ripser(distance, distance_matrix=True, maxdim=1)["dgms"][1]
    return float(np.max(diagram[:, 1] - diagram[:, 0], initial=0))


@lru_cache(maxsize=96)
def _influence(shape, template_bytes):
    """Keep the scale and all other features fixed when removing one parcel."""
    templates = np.frombuffer(template_bytes, dtype=np.float64).reshape(shape)
    edges = (templates[:, None, :] - templates[None, :, :]) ** 2
    total = edges.sum(axis=2)
    full = _lifetime(total)
    if full <= 0:
        return full, np.zeros(shape[1])
    effect = np.array([full - _lifetime(total - e) for e in np.moveaxis(edges, 2, 0)])
    # Centered midranks handle ties, including a zero effect shared by every ROI.
    ranks = (rankdata(effect) - (len(effect) + 1) / 2) / ((len(effect) - 1) / 2)
    return full, ranks


def _topology_weight(cycles):
    ranks = []
    lifetimes = []
    for repeats in [slice(None), slice(0, None, 2), slice(1, None, 2)]:
        personal_templates = base.quad.unit(cycles[:, repeats].mean(axis=1))
        group_templates = np.ascontiguousarray(base.quad.unit(personal_templates.mean(axis=0)))
        lifetime, impact = _influence(group_templates.shape, group_templates.tobytes())
        lifetimes.append(lifetime)
        ranks.append(impact)
    return np.exp2(np.mean(ranks, axis=0)), np.asarray(lifetimes)


def fit(scans, train, source, params, use_tda):
    mask = np.logical_and.reduce([scans[s, source].valid for s in train])
    cycles = np.stack([base.centered_for_decoder(scans[s, source], mask).reshape(5, 16, -1)
                       for s in train])
    reliability = weighted._reliability(cycles)
    if use_tda:
        topology_weights, h1 = _topology_weight(cycles)
    else:
        topology_weights, h1 = np.ones_like(reliability), np.zeros(3)
    weights = ((0.05 + reliability) * topology_weights) ** params["weight_power"]
    multiplier = np.sqrt(weights / weights.mean())
    whitening = curve._whitener(cycles * multiplier, params["noise_shrinkage"])
    transform = multiplier[:, None] * whitening
    individual = base.quad.unit(cycles.mean(axis=1) @ transform)
    templates = base.quad.unit(individual.mean(axis=0))
    physical = base.quad.phase_radians(source)
    basis = curve._fourier(physical, params["harmonics"])
    penalty = np.eye(basis.shape[1]) * 0.01 * len(physical)
    penalty[0, 0] = 0
    coefficients = np.linalg.solve(basis.T @ basis + penalty, basis.T @ templates)
    angles = (np.arange(720) + 0.5) * (2 * np.pi / 720)
    tuning_curve = base.quad.unit(curve._fourier(angles, params["harmonics"]) @ coefficients)
    return dict(mask=mask, whitening=transform, curve=tuning_curve, physical_grid=angles,
                training_reliability=reliability, topology_weights=topology_weights,
                training_h1_lifetimes=h1, h1_used=bool(use_tda and np.any(h1>0)))


def predict(model, scan):
    return curve.predict(model, scan)
