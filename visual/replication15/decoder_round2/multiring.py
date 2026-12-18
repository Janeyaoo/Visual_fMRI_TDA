"""Combine group and individual phase-tuning curves to predict the quadrant of one frame."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inference15 as experiment
from decoder_improvement import curve


def candidates():
    return [dict(harmonics=h, noise_shrinkage=s, individual_weight=w)
            for h, s, w in product((2, 3), (0.15, 0.5), (0.25, 0.75))]


def _circular_coordinate(templates, physical):
    try:
        coord, info = experiment.quad.circular_coordinates(templates, physical)
    except ValueError as error:
        if "triangle closure" not in str(error):
            raise
        return None
    return coord if info["usable"] else None


def _tuning_curve(templates, physical, coordinate, grid, harmonics):
    # Each row of the result corresponds to the same known physical angle for every
    # source person. Map that angle to this individual's H1 coordinate before evaluation.
    latent_grid = grid if coordinate is None else curve._physical_coordinate(grid, physical, coordinate)
    anchors = physical if coordinate is None else coordinate
    basis = curve._fourier(anchors, harmonics)
    ridge = np.eye(basis.shape[1]) * (0.01 * len(physical))
    ridge[0, 0] = 0.0
    coefficients = np.linalg.solve(basis.T @ basis + ridge, basis.T @ templates)
    return experiment.quad.unit(curve._fourier(latent_grid, harmonics) @ coefficients)


def fit(scans, train, source, params, use_tda):
    mask = np.logical_and.reduce([scans[s, source].valid for s in train])
    cycles = np.stack([experiment.centered_for_decoder(scans[s, source], mask).reshape(5, 16, -1)
                       for s in train])
    whitening = curve._whitener(cycles, params["noise_shrinkage"])
    persons = experiment.quad.unit(cycles.mean(axis=1) @ whitening)
    group = experiment.quad.unit(persons.mean(axis=0))
    physical = experiment.quad.phase_radians(source)
    grid = (np.arange(720) + 0.5) * (2*np.pi/720)
    group_coord = _circular_coordinate(group, physical) if use_tda else None
    group_curve = _tuning_curve(group, physical, group_coord, grid, params["harmonics"])
    individual = np.zeros_like(group_curve)
    individual_valid = []
    for templates in persons:
        coord = _circular_coordinate(templates, physical) if use_tda else None
        individual_valid.append(coord is not None)
        # An unavailable subject coordinate is replaced by the source-group coordinate.
        # If neither is usable this component uses the physical-angle chart.
        individual += _tuning_curve(templates, physical, group_coord if coord is None else coord,
                                    grid, params["harmonics"])
    w = params["individual_weight"]
    mixed = (1-w)*group_curve + w*individual/len(persons)
    return dict(mask=mask, whitening=whitening, curve=mixed, grid=grid,
                h1_group=np.asarray(group_coord is not None),
                h1_individual=np.asarray(individual_valid, dtype=bool))


def predict(model, scan):
    x = experiment.centered_for_decoder(scan, model["mask"])
    scores = 32 * (experiment.quad.unit(x @ model["whitening"]) @ model["curve"].T)
    weighted = np.exp(scores - scores.max(axis=1, keepdims=True)).reshape(len(x), 4, -1)
    # Quadrant posterior mass is the loss-aligned decision. Its within-quadrant
    # circular mean gives an angular prediction consistent with that decision.
    quadrant = weighted.sum(axis=2).argmax(axis=1)
    grid = model["grid"].reshape(4, -1)
    return np.angle((weighted[np.arange(len(x)), quadrant] * np.exp(1j * grid[quadrant])).sum(axis=1))
