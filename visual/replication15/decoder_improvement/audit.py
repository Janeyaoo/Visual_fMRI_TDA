"""Independently score a frozen ten-subject prediction file and paired model comparisons."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


SUBJECTS = ("02", "04", "05", "06", "09", "10", "16", "17", "18", "20")
CW = "retmapclw"
CCW = "retmapccw"
MODELS = ("tda_selected", "ordinary_selected", "matched_ablation", "original_tda", "original_template")
BENCHMARKS = {("original_tda", CW): 632, ("original_tda", CCW): 621,
              ("original_template", CW): 632, ("original_template", CCW): 658}
BOOTSTRAP_SEED = 20261202
BOOTSTRAP_DRAWS = 100_000


def validate_and_score(path):
    raw = pd.read_csv(path, dtype={"subject": str})
    required = {"subject", "source", "target", "frame", "model", "target_rad", "pred_rad"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing columns: {required - set(raw.columns)}")
    if raw[list(required)].isna().any().any():
        raise ValueError("Missing values in prediction records")
    keys = ["subject", "target", "frame", "model"]
    observed = pd.MultiIndex.from_frame(raw[keys])
    expected = pd.MultiIndex.from_product([SUBJECTS, (CW, CCW), range(80), MODELS], names=keys)
    if (not observed.is_unique or len(observed) != len(expected)
            or len(expected.difference(observed)) or len(observed.difference(expected))):
        raise ValueError("Expected each of 10 subjects × 2 directions × 80 frames × 5 models exactly once")
    if not raw.source.eq(raw.target.map({CW: CCW, CCW: CW})).all():
        raise ValueError("Source and target must be the opposite scanning directions")
    angles = raw[["target_rad", "pred_rad"]].to_numpy(dtype=float)
    if not np.isfinite(angles).all():
        raise ValueError("Non-finite angle")
    expected_truth = np.deg2rad(11.25 + 22.5 * (raw.frame.to_numpy() % 16))
    expected_truth *= np.where(raw.target.eq(CW), -1, 1)
    if not np.all(np.abs(np.angle(np.exp(1j * (angles[:, 0] - expected_truth)))) < 1e-9):
        raise ValueError("Physical phase disagrees with the stimulus clock")
    quadrants = (np.floor(np.rad2deg(angles) % 360 / 90).astype(int)) % 4
    raw["correct"] = quadrants[:, 0] == quadrants[:, 1]
    raw["error_deg"] = np.abs(np.rad2deg(np.angle(np.exp(1j * (angles[:, 1] - angles[:, 0])))))
    hits = raw.groupby(["model", "target"]).correct.sum()
    for k, count in BENCHMARKS.items():
        if hits[k] != count:
            raise ValueError(f"Original model benchmark differs for {k}: {hits[k]} vs {count}")
    return raw


def aggregate(rows, keys):
    table = rows.groupby(keys, as_index=False).agg(hits=("correct", "sum"), frames=("correct", "size"),
                                                  accuracy=("correct", "mean"), mean_angular_error_deg=("error_deg", "mean"))
    return table


def holm(p_values):
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted


def paired_comparisons(subject_scores):
    signs = np.array(list(itertools.product((-1, 1), repeat=len(SUBJECTS))), dtype=int)
    sampled = np.random.default_rng(BOOTSTRAP_SEED).integers(len(SUBJECTS), size=(BOOTSTRAP_DRAWS, len(SUBJECTS)))
    summaries = []
    people = []
    for scope, group in subject_scores.groupby("target", sort=False):
        hits = group.pivot(index="subject", columns="model", values="hits").loc[list(SUBJECTS)]
        frames = 160 if scope == "both" else 80
        if not group.frames.eq(frames).all():
            raise ValueError("Inconsistent denominator per participant")
        for comparator in MODELS[1:]:
            differences = (hits.tda_selected - hits[comparator]).to_numpy(dtype=int)
            delta_pp = 100 * differences / frames
            boot_means = delta_pp[sampled].mean(axis=1)
            low, high = np.percentile(boot_means, [2.5, 97.5])
            swaps = signs @ differences
            observed_sum = int(differences.sum())
            summaries.append(dict(target=scope, tda="tda_selected", comparator=comparator, n_subjects=len(SUBJECTS),
                                  frames_per_subject=frames, total_hit_difference=observed_sum,
                                  mean_delta_pp=delta_pp.mean(), bootstrap95_low_pp=low, bootstrap95_high_pp=high,
                                  wins=int(np.sum(differences > 0)), ties=int(np.sum(differences == 0)),
                                  losses=int(np.sum(differences < 0)), n_swaps=len(signs),
                                  p_tda_greater=float(np.mean(swaps >= observed_sum)),
                                  p_two_sided=float(np.mean(np.abs(swaps) >= abs(observed_sum)))))
            for i, subject in enumerate(SUBJECTS):
                people.append(dict(target=scope, subject=subject, comparator=comparator,
                                   tda_hits=int(hits.loc[subject, "tda_selected"]),
                                   comparator_hits=int(hits.loc[subject, comparator]),
                                   frames=frames, hit_difference=int(differences[i]), delta_pp=delta_pp[i]))
    table = pd.DataFrame(summaries)
    table["holm_family"] = np.where(table.target.eq("both"), "both_directions_4", "direction_specific_8")
    table["p_tda_greater_holm"] = table.groupby("holm_family").p_tda_greater.transform(holm)
    return table, pd.DataFrame(people)


def main(input_file, output):
    scores = validate_and_score(input_file)
    scopes = pd.concat([scores, scores.assign(target="both")], ignore_index=True)
    models = aggregate(scopes, ["target", "model"])
    subjects = aggregate(scopes, ["target", "subject", "model"])
    comparisons, participant_differences = paired_comparisons(subjects)
    output.mkdir(parents=True, exist_ok=True)
    for name, p in [("model_scores", models), ("subject_scores", subjects), ("paired_comparisons", comparisons),
                    ("paired_by_subject", participant_differences)]:
        p.to_csv(output / f"{name}.csv", index=False)
    audit = dict(rows=len(scores), unique_test_frames=len(scores) // len(MODELS), subjects=SUBJECTS,
                 sha256=hashlib.sha256(input_file.read_bytes()).hexdigest(), benchmark_agreement=True,
                 bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_unit="participant",
                 bootstrap_interval="pointwise paired percentile, not simultaneous",
                 p_value_null="Within-participant labels of the paired methods are exchangeable under the null.",
                 holm_families={"both_directions_4": 4, "direction_specific_8": 8})
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(models[models.target.eq("both")].to_string(index=False))
    print(comparisons[comparisons.target.eq("both")].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.predictions, args.output)
