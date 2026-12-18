"""Audit the previously frozen controls and subject-paired quadrant accuracy differences."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decoder_improvement import audit

FRAME_KEY = ["subject", "target", "frame"]
CONTROL_MAP = {"original_tda": "tda_selected", "original_template": "ordinary_selected"}
OLD_BEST_COUNTS = {
    ("tda_selected", audit.CW): 680, ("tda_selected", audit.CCW): 685,
    ("ordinary_selected", audit.CW): 687, ("ordinary_selected", audit.CCW): 694,
}


def compare_to_reference(path, previous):
    keys = FRAME_KEY + ["model"]
    reference = previous.set_index(keys).sort_index()
    current = pd.read_csv(path, dtype={"subject": str})
    required = set(keys + ["source", "pred_rad", "target_rad"])
    if not required.issubset(current.columns) or current[list(required)].isna().any().any():
        raise ValueError("Missing columns or values in current prediction file")
    current = current.set_index(keys).sort_index()
    if not current.index.is_unique or not current.index.equals(reference.index):
        raise ValueError("Frame, model or participant index differs from the validated reference")
    if not current.source.equals(reference.source):
        raise ValueError("Training and test direction mapping differs from the validated reference")
    radians = current[["target_rad", "pred_rad"]].to_numpy(dtype=float)
    if not np.isfinite(radians).all():
        raise ValueError("Nonfinite angle")
    if np.abs(np.angle(np.exp(1j*(radians[:, 0]-reference.target_rad.to_numpy())))).max() > 1e-10:
        raise ValueError("Phase of the test stimulus differs from the validated clock")
    errors = {}
    for new, old in CONTROL_MAP.items():
        x = current.xs(new, level="model").pred_rad
        y = reference.xs(old, level="model").pred_rad
        errors[new] = float(np.abs(np.angle(np.exp(1j*(x-y)))).max())
        if errors[new] > 1e-10:
            raise ValueError(f"Frozen control {new} differs from previous {old}")
    quadrants = np.floor((np.degrees(radians) % 360) / 90).astype(int) % 4
    current["correct"] = quadrants[:, 0] == quadrants[:, 1]
    current["error_deg"] = np.degrees(np.abs(np.angle(np.exp(1j*(radians[:, 1]-radians[:, 0])))))
    return current.reset_index(), errors


def cycle_intervals(scores):
    # Descriptive within-person intervals: resample paired complete 16-frame cycles
    # independently within each direction. All 5^5 bootstrap draws per scan have
    # the integer count distribution obtained by five convolutions.
    cycles = scores.assign(cycle=scores.frame // 16).groupby(
        ["subject", "target", "cycle", "model"]).correct.sum().unstack()
    rows = []
    for person, data in cycles.groupby(level="subject"):
        for control in audit.MODELS[1:]:
            diffs = data.tda_selected - data[control]
            distributions = {}
            for direction in (audit.CW, audit.CCW):
                paired = diffs.xs(direction, level="target").to_numpy(dtype=int)
                if len(paired) != 5:
                    raise ValueError("A directional run lacks five complete cycles")
                mass = np.bincount(paired + 16, minlength=33)
                counts = np.array([1], dtype=np.int64)
                for _ in range(5):
                    counts = np.convolve(counts, mass)
                distributions[direction] = counts
            distributions["both"] = np.convolve(distributions[audit.CW], distributions[audit.CCW])
            for name, counts in distributions.items():
                n = 160 if name == "both" else 80
                cumulative = np.cumsum(counts)
                q = np.searchsorted(cumulative, cumulative[-1]*np.array([.025, .975]))
                low, high = (q - n) * 100 / n
                rows.append(dict(subject=person, target=name, comparator=control,
                                 within_person_cycle95_low_pp=low, within_person_cycle95_high_pp=high))
    return pd.DataFrame(rows)


def main(path, previous_path, out):
    previous = audit.validate_and_score(previous_path)
    hits = previous.groupby(["model", "target"]).correct.sum()
    if any(hits[k] != expected for k, expected in OLD_BEST_COUNTS.items()):
        raise ValueError("Previous file does not reproduce the frozen 85.31% and 86.31% controls")
    current, errors = compare_to_reference(path, previous)
    all_scopes = pd.concat([current, current.assign(target="both")], ignore_index=True)
    models = audit.aggregate(all_scopes, ["target", "model"])
    subjects = audit.aggregate(all_scopes, ["target", "subject", "model"])
    comparisons, pairs = audit.paired_comparisons(subjects)
    comparisons["p_two_sided_holm"] = comparisons.groupby("holm_family").p_two_sided.transform(audit.holm)
    pairs = pairs.merge(cycle_intervals(current), on=["subject", "target", "comparator"],
                        validate="one_to_one")
    out.mkdir(parents=True, exist_ok=True)
    for name, table in [("model_scores", models), ("subject_scores", subjects),
                        ("paired_comparisons", comparisons), ("paired_by_subject", pairs)]:
        table.to_csv(out/(name+".csv"), index=False)
    report = dict(rows=len(current), unique_test_frames=len(current)//len(audit.MODELS),
                  subjects=audit.SUBJECTS, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  previous_sha256=hashlib.sha256(previous_path.read_bytes()).hexdigest(),
                  benchmark_agreement=True, max_reference_error_radians=errors, controls=CONTROL_MAP,
                  bootstrap_draws=audit.BOOTSTRAP_DRAWS, bootstrap_seed=audit.BOOTSTRAP_SEED,
                  bootstrap_unit="Participant. Percentile intervals are pointwise.",
                  within_person_intervals="Exploratory exact percentile bootstrap of five paired cycles within each direction. Assumes cycle exchangeability and does not estimate population uncertainty.",
                  p_value_null="The paired models are exchangeable within a participant.",
                  holm_families={"both_directions_4": 4, "direction_specific_8": 8})
    (out/"audit.json").write_text(json.dumps(report, indent=2)+"\n")
    print(models[models.target.eq("both")].to_string(index=False))
    print(comparisons[comparisons.target.eq("both")].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("previous_predictions", type=Path)
    parser.add_argument("audit_output", type=Path)
    a = parser.parse_args()
    main(a.predictions, a.previous_predictions, a.audit_output)
