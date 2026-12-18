"""Independently reproduce all ten-person and external scores from archived source angles."""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
VISUAL = HERE.parents[1]
ROLE = {"original_template": "physical", "tda_selected": "h1", "matched_ablation": "ablation"}
DIRECTIONS = ("retmapclw", "retmapccw")
REFERENCE = {
    "studyforrest10": {"physical": 1381, "h1": 1371, "ablation": 1362},
    "cneuromod4": {"physical": 2732, "h1": 2776, "ablation": 2782},
}


def source_frames(path, cohort):
    archive = {}
    with gzip.open(path, "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] not in ROLE:
                continue
            if r["target"] not in DIRECTIONS or r["source"] != next(d for d in DIRECTIONS if d != r["target"]):
                raise ValueError(f"Invalid source/target pairing in {path}: {r}")
            key = (r["subject"], r.get("session", ""), r["target"], int(r["frame"]))
            truth = float(r["target_deg"]) if cohort == "cneuromod4" else math.degrees(float(r["target_rad"]))
            if key not in archive:
                archive[key] = (truth, {})
            first_truth, models = archive[key]
            name = ROLE[r["model"]]
            angle = float(r["pred_rad"])
            if first_truth != truth or name in models or not math.isfinite(truth) or not math.isfinite(angle):
                raise ValueError(f"Duplicate, nonfinite, or inconsistent frame {key} in {path}")
            models[name] = angle
    subjects = {key[0] for key in archive}
    if (len(subjects), len(archive)) != ((4, 3696) if cohort == "cneuromod4" else (10, 1600)):
        raise ValueError(f"Unexpected source cohort in {path}")
    if any(set(angles) != set(ROLE.values()) for _, angles in archive.values()):
        raise ValueError(f"Missing model angles in {path}")
    return archive


def combine(physical, branch, w):
    if w == 0:
        return physical
    if w == 1:
        return branch
    x = (1 - w) * math.cos(physical) + w * math.cos(branch)
    y = (1 - w) * math.sin(physical) + w * math.sin(branch)
    return physical if math.hypot(x, y) < 1e-12 else math.atan2(y, x)


def frame_scores(archive, weight_h1, weight_plain):
    summary = defaultdict(list)
    for (subject, _, direction, _), (truth, original) in archive.items():
        angles = dict(original)
        specs = {"fusion_h1": ("h1", weight_h1),
                 "fusion_ablation_same": ("ablation", weight_h1),
                 "fusion_ablation_tuned": ("ablation", weight_plain),
                 "fusion_equal_h1": ("h1", 0.5),
                 "fusion_equal_ablation": ("ablation", 0.5)}
        for model, (branch, weight) in specs.items():
            angles[model] = combine(angles["physical"], angles[branch], weight)
        quadrant = int((truth % 360) // 90) % 4
        for model, rad in angles.items():
            degrees = math.degrees(rad)
            correct = quadrant == int((degrees % 360) // 90) % 4
            error = abs((degrees - truth + 180) % 360 - 180)
            observation = (subject, quadrant, correct, error)
            summary[(direction, model)].append(observation)
            summary[("both", model)].append(observation)
    return summary


def expected_metrics(observations):
    recall = defaultdict(lambda: defaultdict(list))
    errors = defaultdict(list)
    for subject, quadrant, correct, error in observations:
        recall[subject][quadrant].append(correct)
        errors[subject].append(error)
    if any(set(quads) != set(range(4)) for quads in recall.values()):
        raise ValueError("Missing quadrant for a participant")
    balanced = fmean(fmean(fmean(q) for q in qs.values()) for qs in recall.values())
    return sum(r[2] for r in observations), len(observations), balanced, fmean(fmean(e) for e in errors.values())


def verify(results, forrest, cneuromod):
    lock = json.loads((results / "lock.json").read_text())
    weight_h1, weight_plain = float(lock["weight_h1"]), float(lock["weight_plain"])
    if not all(0 <= weight <= 1 for weight in (weight_h1, weight_plain)):
        raise ValueError("Invalid locked weights")
    with (results / "scores.csv").open(newline="", encoding="utf-8-sig") as f:
        requested = list(csv.DictReader(f))
    total_checked = 0
    for name, path in (("studyforrest10", forrest), ("cneuromod4", cneuromod)):
        archive = source_frames(path, name)
        expected = frame_scores(archive, weight_h1, weight_plain)
        selected = [r for r in requested if r["cohort"] == name]
        scores = {(r["target"], r["model"]): r for r in selected}
        if len(selected) != len(scores) or scores.keys() != expected.keys():
            raise ValueError(f"Missing, extra or duplicated scores for {name}: {scores.keys() ^ expected.keys()}")
        for (target, model), observations in expected.items():
            n, frames, balanced, mae = expected_metrics(observations)
            if target == "both" and model in REFERENCE[name] and n != REFERENCE[name][model]:
                raise ValueError(f"Base model not replicated: {name} {model} {n}")
            metric = balanced if name == "cneuromod4" else n / frames
            row = scores[(target, model)]
            if (int(row["hits"]), int(row["frames"])) != (n, frames):
                raise ValueError(f"{name} {target} {model}: expected {n} / {frames}, got {row}")
            for key, value in (("metric", metric), ("mae_deg", mae)):
                if not math.isclose(float(row[key]), value, abs_tol=1e-9, rel_tol=0):
                    raise ValueError(f"{name} {target} {model}: expected {key}={value}, got {row[key]}")
            total_checked += 1
        print(f"{name}: verified {len(archive)} aligned frames, {len(scores)} score rows")
    print(f"Verified {total_checked} rows from archived angle predictions using the locked weights.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--forrest", type=Path,
                        default=VISUAL / "replication15/decoder_round2/results/predictions.csv.gz")
    parser.add_argument("--cneuromod", type=Path,
                        default=VISUAL / "cneuromod_retinotopy_external/results/external_predictions.csv.gz")
    args = parser.parse_args()
    verify(args.results, args.forrest, args.cneuromod)
