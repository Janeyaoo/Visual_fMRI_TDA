"""Matched phase-template decoders for the training-cycle benchmark.

The H1 computation and 3-neighbour readout follow the original StudyForrest
quadrants/decode.py. Each model assigns angles to the very same 16 templates.
The input frames have already been centred over the source-fold parcel mask.
"""
from dataclasses import dataclass

import numpy as np
from ripser import ripser
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist, pdist, squareform


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def _calibrate(raw, physical):
    """Fit only the orientation and origin using the 16 source phase labels."""
    fits = np.array([np.mean(np.exp(1j * (physical - sign * raw))) for sign in (1, -1)])
    best = int(np.argmax(np.abs(fits)))
    sign = (1, -1)[best]
    intercept = float(np.angle(fits[best]))
    return sign * raw + intercept, {
        "phase_fit": float(abs(fits[best])), "sign": sign, "intercept": intercept,
    }


def _h1_angles(templates, physical):
    distances = squareform(pdist(templates))
    persistence = ripser(distances, distance_matrix=True, maxdim=1, coeff=47, do_cocycles=True)
    diagram = persistence["dgms"][1]
    info = {"usable": False, "reason": "no_H1", "birth": np.nan, "death": np.nan,
            "lifetime": 0., "phase_fit": np.nan, "edges": 0}
    if not len(diagram):
        return physical, info

    largest = int(np.argmax(diagram[:, 1] - diagram[:, 0]))
    birth, death = diagram[largest].astype(float)
    graph = distances <= (birth + death) / 2
    i, j = np.nonzero(np.triu(graph, k=1))
    info.update(birth=float(birth), death=float(death), lifetime=float(death-birth), edges=len(i))
    if connected_components(graph, directed=False)[0] != 1:
        info["reason"] = "disconnected"
        return physical, info

    lift = np.zeros_like(distances)
    for u, v, value in persistence["cocycles"][1][largest]:
        if graph[u, v]:
            centered = (value + 23) % 47 - 23
            lift[u, v] = centered
            lift[v, u] = -centered
    for u, v in zip(i, j):
        common = graph[u] & graph[v]
        if np.any(lift[u, v] + lift[v, common] + lift[common, u]):
            info["reason"] = "integral_triangle_closure"
            return physical, info

    incidence = np.zeros((len(i), len(templates)))
    incidence[np.arange(len(i)), i] = -1
    incidence[np.arange(len(i)), j] = 1
    primitive = np.linalg.lstsq(incidence, lift[i, j], rcond=None)[0]
    angles, calibration = _calibrate(2 * np.pi * primitive, physical)
    info.update(calibration, usable=True, reason="")
    return angles, info


def _pca_angles(templates, physical):
    # The PCA origin and principal subspace are fitted to the same source templates.
    centered = templates - templates.mean(axis=0)
    u, singular, _ = np.linalg.svd(centered, full_matrices=False)
    tolerance = np.finfo(float).eps * max(centered.shape) * singular[0]
    energy = float(singular @ singular)
    info = {"usable": False, "reason": "", "phase_fit": np.nan,
            "explained_fraction": float(singular[:2] @ singular[:2] / energy) if energy else 0.}
    if len(singular) < 2 or singular[1] <= tolerance:
        info["reason"] = "rank_below_two"
        return physical, info
    if len(singular) > 2 and singular[1] - singular[2] <= tolerance:
        info["reason"] = "nonunique_two_dimensional_subspace"
        return physical, info
    plane = u[:, :2] * singular[:2]
    if np.any(np.linalg.norm(plane, axis=1) <= tolerance):
        info["reason"] = "zero_radius_template"
        return physical, info
    angles, calibration = _calibrate(np.arctan2(plane[:, 1], plane[:, 0]), physical)
    info.update(calibration, usable=True)
    return angles, info


@dataclass
class CoordinateModels:
    templates: np.ndarray
    angles: dict
    diagnostics: dict

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.templates.shape[1] or not np.isfinite(x).all():
            raise ValueError("Expected finite target frames on the source parcel mask")
        distances = cdist(_unit(x), self.templates)
        neighbours = np.argsort(distances, axis=1)[:, :3]
        weights = 1 / np.maximum(np.take_along_axis(distances, neighbours, axis=1), 1e-10)
        return {
            name: np.angle((weights * np.exp(1j * template_angles[neighbours])).sum(axis=1))
            for name, template_angles in self.angles.items()
        }


def fit_coordinates(cycles, physical):
    """Fit the three coordinate assignments to [people, repeats, 16, parcels]."""
    cycles = np.asarray(cycles, dtype=float)
    physical = np.asarray(physical, dtype=float)
    if cycles.ndim != 4 or cycles.shape[2] != 16 or min(cycles.shape) < 1 or physical.shape != (16,):
        raise ValueError("Expected nonempty source cycles [people, repeats, 16, parcels] and 16 angles")
    if not np.isfinite(cycles).all() or not np.isfinite(physical).all():
        raise ValueError("Nonfinite source frames or physical angles")
    templates = _unit(np.mean(_unit(np.mean(cycles, axis=1)), axis=0))
    h1, h1_info = _h1_angles(templates, physical)
    pca, pca_info = _pca_angles(templates, physical)
    diagnostics = {"h1_" + key: value for key, value in h1_info.items()}
    diagnostics.update({"pca_" + key: value for key, value in pca_info.items()})
    diagnostics["reason"] = h1_info["reason"]
    return CoordinateModels(templates, {"h1": h1, "pca": pca, "physical": physical.copy()}, diagnostics)


def predict_coordinates(cycles, physical, x):
    model = fit_coordinates(cycles, physical)
    return model.predict(x), model.diagnostics
