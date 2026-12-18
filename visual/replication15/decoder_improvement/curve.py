"""Decode a single visual response by projecting it onto a fitted periodic tuning curve."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inference15 as experiment


def candidates():
    return [{"harmonics": k, "noise_shrinkage": shrinkage}
            for k in (1, 2, 3) for shrinkage in (1.0, 0.5)]


def _fourier(angle, order):
    phases = np.outer(angle, np.arange(1, order + 1))
    return np.column_stack((np.ones(len(angle)), np.cos(phases), np.sin(phases)))


def _whitener(cycles, shrinkage):
    features = cycles.shape[-1]
    if shrinkage == 1.0:
        return np.eye(features)
    # Remove the subject's average response at each repeated stimulus position.
    noise = cycles - cycles.mean(axis=1, keepdims=True)
    # Equalize participant contributions before estimating the spatial noise covariance.
    power = np.mean(noise ** 2, axis=(1, 2, 3), keepdims=True)
    pooled = (noise / np.sqrt(np.maximum(power, 1e-12))).reshape(-1, features)
    cov = pooled.T @ pooled / len(pooled)
    cov = (1 - shrinkage) * cov + shrinkage * np.eye(features)
    vals, vectors = np.linalg.eigh(cov)
    return (vectors / np.sqrt(vals)) @ vectors.T


def _physical_coordinate(grid, coordinate, physical):
    # Fit a smooth correction to the initial orientation and origin, using the
    # training anchors only. A two-harmonic fit of the unit-vector discrepancy
    # accommodates distances on the circle without unwrapping angular differences.
    correction = np.exp(1j * (physical - coordinate))
    anchor_basis = _fourier(coordinate, 2)
    ridge = np.diag([0, 1, 1, 1, 1]) * (0.05 * len(physical))
    coef = np.linalg.solve(anchor_basis.T @ anchor_basis + ridge, anchor_basis.T @ correction)
    return np.angle(np.exp(1j * grid) * (_fourier(grid, 2) @ coef))


def fit(scans, train, source, params, use_tda):
    mask = np.logical_and.reduce([scans[s, source].valid for s in train])
    cycles = np.stack([experiment.centered_for_decoder(scans[s, source], mask).reshape(5, 16, -1)
                       for s in train])
    whitening = _whitener(cycles, params["noise_shrinkage"])
    individual = experiment.quad.unit(cycles.mean(axis=1) @ whitening)
    templates = experiment.quad.unit(individual.mean(axis=0))
    physical = experiment.quad.phase_radians(source)
    coordinate = physical
    if use_tda:
        coordinate, topology = experiment.quad.circular_coordinates(templates, physical)
        if not topology["usable"]:
            return {"mask": mask, "whitening": whitening, "physical_grid": np.zeros(1),
                    "curve": np.zeros((1, int(mask.sum()))), "usable": np.array(False)}
    basis = _fourier(coordinate, params["harmonics"])
    # 16 phase anchors constrain the smooth curve. Penalize only its oscillating terms.
    penalty = np.eye(basis.shape[1]) * 0.01 * len(coordinate)
    penalty[0, 0] = 0
    coeff = np.linalg.solve(basis.T @ basis + penalty, basis.T @ templates)
    grid = (np.arange(720) + 0.5) * (2 * np.pi / 720)
    curve = experiment.quad.unit(_fourier(grid, params["harmonics"]) @ coeff)
    physical_grid = _physical_coordinate(grid, coordinate, physical) if use_tda else grid
    return {"mask": mask, "whitening": whitening, "curve": curve,
            "physical_grid": physical_grid, "usable": np.array(True)}


def predict(model, scan):
    features = experiment.centered_for_decoder(scan, model["mask"])
    unit = experiment.quad.unit(features @ model["whitening"])
    closest = np.argmax(unit @ model["curve"].T, axis=1)
    return model["physical_grid"][closest]
