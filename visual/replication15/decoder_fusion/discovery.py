"""Recover the three fixed decoders' five-person out-of-fold angles from source archives."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DIRECTIONS = {"retmapclw": "retmapccw", "retmapccw": "retmapclw"}
PEOPLE = {"01", "03", "14", "15", "19"}
ROLES = {"physical_rad": "original_template", "h1_rad": "tda_selected", "ablation_rad": "matched_ablation"}
FIELDS = ["subject", "source", "target", "frame", "target_rad", *ROLES]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(results, hashes, name):
    path = results / name
    require(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name], f"Archive digest differs: {path}")
    return path


def quadrants(angles):
    return np.floor((np.rad2deg(angles) % 360) / 90).astype(int) % 4


def recover(project_root):
    parent = project_root / "visual/replication15"
    first = parent / "decoder_improvement/results"
    second = parent / "decoder_round2/results"
    initial = json.loads((first / "lock.json").read_text())
    lock = json.loads((second / "lock.json").read_text())
    require(set(initial["train"]) == set(lock["train"]) == PEOPLE, "Discovery participant sets differ")
    roles = lock["roles"]
    ordinary = initial["models"]["ordinary_selected"]
    ordinary_config = [ordinary["family"], ordinary["params"]]
    physical = roles["original_template"]
    require(not ordinary["use_tda"] and not physical["tda"] and physical["offset"] == 0
            and [lock["configs"][j] for j in physical["members"]] == [ordinary_config]
            and ordinary_config == ["curve", {"harmonics": 2, "noise_shrinkage": 0.5}],
            "Physical curve differs between the first and second model locks")
    h1 = roles["tda_selected"]
    require(h1["tda"] and dict(h1, tda=False) == roles["matched_ablation"]
            and [lock["configs"][j][0] for j in h1["members"]] == ["curve","landmarks","multiring","topoweight"]
            and h1["offset"] == 11.25, "Unexpected ensemble or ablation")
    hashes = lock["development_files"]
    with checked(second, hashes, "discovery_fold_index.csv").open() as f:
        folds = list(csv.DictReader(f))
    with np.load(checked(second, hashes, "discovery_predictions.npz"), allow_pickle=False) as pack:
        angles = pack["angles"]
        configs = pack["configs"].tolist()
    ids = [name + ":" + json.dumps(params, sort_keys=True, separators=(",", ":")) for name, params in lock["configs"]]
    require(configs == ids and angles.shape == (len(folds), 2, len(ids), 80), "Discovery array axes differ")
    ordinary_id = ids[physical["members"][0]]
    first_checks = {}
    with gzip.open(checked(first, initial["discovery_files"], "discovery_folds.csv.gz"), "rt") as f:
        for r in csv.DictReader(f):
            if r["n_train"] == "4" and r["tda"] == "False" and r["config"] == ordinary_id:
                first_checks[(r["subject"], r["target"])] = (int(r["hits"]), float(r["error_deg_sum"]))
    require(len(first_checks) == 10, "Missing first-round physical-curve fold checks")
    rows, seen_scans = [], set()
    hits = dict.fromkeys(ROLES, 0)
    for k, fold in enumerate(folds):
        training = fold["train"].split("|")
        if len(training) != 4:
            continue
        person, target = fold["subject"], fold["target"]
        key = person, target
        require(key not in seen_scans and person in PEOPLE and target in DIRECTIONS
                and set(training) == PEOPLE - {person}, f"Invalid leave-one-person-out fold: {fold}")
        seen_scans.add(key)
        # Five rotations, each with 16 known wedge positions centred between phase boundaries.
        sign = 1 if target == "retmapclw" else -1
        truth = -sign * np.deg2rad(11.25 + 22.5 * (np.arange(80) % 16))
        require(np.all(np.bincount(quadrants(truth), minlength=4) == 20), "Unbalanced true quadrants")
        predictions = {}
        for column, name in ROLES.items():
            role = roles[name]
            vectors = angles[k, int(role["tda"])][role["members"]]
            mean = vectors[0] if len(vectors) == 1 else np.angle(np.exp(1j * vectors).mean(axis=0))
            pred = mean + sign * np.deg2rad(role["offset"])
            require(np.isfinite(pred).all(), f"Non-finite {name} angle")
            predictions[column] = pred
            n_correct = int((quadrants(pred) == quadrants(truth)).sum())
            hits[column] += n_correct
            if column == "physical_rad":
                error = np.rad2deg(np.abs(np.angle(np.exp(1j * (pred - truth))))).sum()
                expected, expected_error = first_checks[key]
                require(n_correct == expected and np.isclose(error, expected_error, rtol=0, atol=1e-7),
                        f"First-round physical-curve labels or predictions disagree in fold {key}")
        for i in range(len(truth)):
            rows.append(dict(subject=person, source=DIRECTIONS[target], target=target, frame=i, target_rad=truth[i],
                             **{col: values[i] for col, values in predictions.items()}))
    require(seen_scans == {(s, t) for s in PEOPLE for t in DIRECTIONS}, "Missing discovery subject or direction")
    require(len(rows) == len({(r["subject"], r["target"], r["frame"]) for r in rows}) == 800,
            "Frame count or uniqueness check failed")
    require(hits == {"physical_rad": 662, "h1_rad": 667, "ablation_rad": 663}, f"Locked hit counts differ: {hits}")
    return sorted(rows, key=lambda r: (r["subject"], r["target"], r["frame"]))


def write(rows, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    content = text.getvalue().encode("utf-8")
    output.write_bytes(gzip.compress(content, mtime=0) if output.suffix == ".gz" else content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=HERE.parents[3], help="Folder containing visual/")
    parser.add_argument("--output", type=Path, default=HERE / "results/discovery_predictions.csv.gz")
    args = parser.parse_args()
    write(recover(args.project_root), args.output)
    print(f"800 discovery frames verified. Physical curve 662, H1 ensemble 667, matched ablation 663. {args.output}")
