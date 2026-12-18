"""Estimate phase from persistent cohomology across five repeated rings of training landmarks."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np

LEGACY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEGACY))
sys.path.insert(0, str(LEGACY / "decoder_improvement"))
import inference15 as experiment
import curve as single_ring


def candidates():
    return [dict(noise_shrinkage=s, harmonics=k, h1_fraction=f)
            for s, k, f in product((0.15, 0.5), (2, 3), (0.5, 1.0))]


@lru_cache(maxsize=12)
def _landmark_phase(landmark_bytes, direction):
    points = np.frombuffer(landmark_bytes, dtype=np.float64).reshape(80, -1)
    reference = np.tile(experiment.quad.phase_radians(direction), 5)
    try:
        coordinate, info = experiment.quad.circular_coordinates(points, reference)
    except ValueError as exc:
        if "triangle closure" not in str(exc):
            raise
        return reference, False, "nonclosed_lift"
    if not info["usable"]:
        return reference, False, info["reason"]
    return coordinate, True, ""


def fit(scans, train, source, params, use_tda):
    mask = np.logical_and.reduce([scans[s, source].valid for s in train])
    cycles = np.stack([experiment.centered_for_decoder(scans[s, source], mask).reshape(5, 16, -1)
                       for s in train])
    whitening = single_ring._whitener(cycles, params["noise_shrinkage"])
    # Equalize the scale of each subject's noisy patterns before across-subject averaging.
    population = experiment.quad.unit(cycles @ whitening).mean(axis=0)
    landmarks = experiment.quad.unit((population + population.mean(axis=0, keepdims=True)) / 2)
    landmarks = np.ascontiguousarray(landmarks.reshape(80, -1), dtype=np.float64)
    physical = np.tile(experiment.quad.phase_radians(source), 5)
    phase = physical
    active, reason = False, ""
    if use_tda:
        coordinate, active, reason = _landmark_phase(landmarks.tobytes(), source)
        if active:
            # Use the shortest signed displacement so that interpolation respects the circle.
            phase = physical + params["h1_fraction"] * np.angle(np.exp(1j * (coordinate-physical)))
    basis = single_ring._fourier(phase, params["harmonics"])
    penalty = np.eye(basis.shape[1]) * 0.01 * len(physical)
    penalty[0, 0] = 0
    coefficients = np.linalg.solve(basis.T @ basis + penalty, basis.T @ landmarks)
    grid = (np.arange(720) + 0.5) * (2*np.pi / 720)
    physical_grid = single_ring._physical_coordinate(grid, phase, physical) if active else grid
    return dict(mask=mask, whitening=whitening,
                curve=experiment.quad.unit(single_ring._fourier(grid, params["harmonics"]) @ coefficients),
                physical_grid=physical_grid, training_landmark_phase=phase,
                h1_active=np.asarray(active), fallback_reason=np.asarray(reason))


def predict(model, scan):
    return single_ring.predict(model, scan)
