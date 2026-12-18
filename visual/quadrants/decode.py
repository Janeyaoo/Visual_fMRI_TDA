"""Decode physical wedge quadrant from single held-out frames with a circular coordinate."""
import argparse
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from ripser import ripser
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist, pdist, squareform

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retinotopy"))
from analyze import DIRECTIONS, PHASE, SUBJECTS, read_run


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def phase_radians(direction):
    sign = -1 if direction == "retmapclw" else 1
    return np.deg2rad(sign * (11.25 + 22.5 * PHASE))


def quadrant(angle):
    return (np.floor((np.rad2deg(angle) % 360) / 90).astype(int)) % 4


def circular_coordinates(templates, angles):
    distances = squareform(pdist(templates))
    persistence = ripser(distances, distance_matrix=True, maxdim=1, coeff=47, do_cocycles=True)
    diagram = persistence["dgms"][1]
    if not len(diagram):
        return np.zeros(len(templates)), dict(usable=False, reason="no_H1")
    largest = np.argmax(diagram[:, 1] - diagram[:, 0])
    birth, death = diagram[largest].astype(float)
    connected = distances <= (birth + death) / 2
    if connected_components(connected, directed=False)[0] != 1:
        return np.zeros(len(templates)), dict(usable=False, reason="disconnected")
    i, j = np.nonzero(np.triu(connected, k=1))
    lift = np.zeros_like(distances)
    for u, v, value in persistence["cocycles"][1][largest]:
        if connected[u, v]:
            centered = (value + 23) % 47 - 23
            lift[u, v] = centered
            lift[v, u] = -centered
    for u, v in zip(i, j):
        common = connected[u] & connected[v]
        if np.any(lift[u, v] + lift[v, common] + lift[common, u]):
            raise ValueError("The integral representative fails triangle closure")
    incidence = np.zeros((len(i), len(templates)))
    incidence[np.arange(len(i)), i] = -1
    incidence[np.arange(len(i)), j] = 1
    primitive = np.linalg.lstsq(incidence, lift[i, j], rcond=None)[0]
    raw_angle = 2 * np.pi * primitive
    fits = [np.mean(np.exp(1j * (angles - sign * raw_angle))) for sign in (1, -1)]
    best = int(np.argmax(np.abs(fits)))
    sign = (1, -1)[best]
    intercept = np.angle(fits[best])
    return (sign * raw_angle + intercept,
            dict(usable=True, reason="", birth=birth, death=death, sign=sign,
                 intercept=intercept, phase_fit=abs(fits[best]), edges=len(i)))


def decode_frames(x, templates, template_angles):
    distances = cdist(unit(x), templates)
    indices = np.argsort(distances, axis=1)[:, :3]
    weights = 1 / np.maximum(np.take_along_axis(distances, indices, axis=1), 1e-10)
    return np.angle((weights * np.exp(1j * template_angles[indices])).sum(axis=1))


def evaluate(table, test_direction):
    scores = []
    people = []
    source_angles = phase_radians(test_direction)
    for person, data in table.groupby("subject"):
        truth = data.target_rad.to_numpy()
        pred = data.pred_rad.to_numpy()
        counts = [np.sum(quadrant(pred) == quadrant(source_angles[(data.frame.to_numpy() + k) % 16]))
                  for k in range(16)]
        assert counts[0] == np.sum(quadrant(truth) == quadrant(pred))
        scores.append(np.array(counts))
        people.append(dict(subject=person, ba=counts[0] / len(pred),
                           circular_mae_deg=np.rad2deg(np.abs(np.angle(np.exp(1j*(pred-truth))))).mean()))
    null = np.array([0])
    for counts in scores:
        null = np.add.outer(null, counts).ravel()
    observed = sum(x[0] for x in scores)
    return people, (null >= observed).mean()


def main(archive_path):
    # A regular 16-gon should recover its angle up to a global rotation and reflection.
    a = phase_radians("retmapccw")
    _, ideal = circular_coordinates(np.column_stack([np.cos(a), np.sin(a)]), a)
    if not ideal["usable"] or ideal["phase_fit"] < .99:
        raise ValueError("Ideal-ring coordinate validation failed")
    data = {}
    with ZipFile(archive_path) as archive:
        for person in SUBJECTS:
            for d in DIRECTIONS:
                x, valid, _ = read_run(archive, person, d)
                if not valid.all():
                    raise ValueError("Atlas correspondence changed")
                data[person, d] = x - x.mean(axis=1, keepdims=True)
    rows, locks = [], []
    for source, target in [DIRECTIONS, DIRECTIONS[::-1]]:
        source_angles, target_angles = phase_radians(source), phase_radians(target)
        for test in SUBJECTS:
            train = [s for s in SUBJECTS if s != test]
            subject_templates = [unit(data[s, source].reshape(5, 16, -1).mean(axis=0)) for s in train]
            templates = unit(np.mean(subject_templates, axis=0))
            coords, info = circular_coordinates(templates, source_angles)
            locks.append(dict(test=test, train="|".join(train), source=source, target=target, **info))
            for model, angle in [("H1_coordinate", coords), ("ROI_template", source_angles)]:
                estimates = decode_frames(data[test, target], templates, angle)
                for frame, estimate in enumerate(estimates):
                    rows.append(dict(subject=test, source=source, target=target, frame=frame, model=model,
                                     target_rad=target_angles[frame % 16], pred_rad=estimate))
    pred = pd.DataFrame(rows)
    individual, overall = [], []
    for (source, target, model), block in pred.groupby(["source", "target", "model"]):
        people, p = evaluate(block, target)
        details = dict(source=source, target=target, model=model)
        individual.extend([{**details, **row} for row in people])
        overall.append(dict(**details, n_subjects=len(people), frames=len(block),
                            ba=np.mean([r["ba"] for r in people]),
                            circular_mae_deg=np.mean([r["circular_mae_deg"] for r in people]), p_shift=p))
    summary = pd.DataFrame(overall)
    for model, g in summary.groupby("model"):
        p = g.p_shift.sort_values()
        summary.loc[p.index, "p_holm_two"] = np.maximum.accumulate(np.minimum(1, p * [2, 1]))
    indiv = pd.DataFrame(individual)
    delta = indiv.pivot(index=["source","target","subject"], columns="model", values="ba")
    delta["delta_h1_minus_roi"] = delta.H1_coordinate - delta.ROI_template
    delta.reset_index().to_csv(HERE/"individual_differences.csv", index=False)
    pred.to_csv(HERE/"predictions.csv.gz", index=False)
    pd.DataFrame(locks).to_csv(HERE/"fold_parameters.csv", index=False)
    indiv.to_csv(HERE/"participants.csv", index=False)
    summary.to_csv(HERE/"summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regional_zip", type=Path)
    main(parser.parse_args().regional_zip)
