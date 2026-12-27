"""Complete Table A.4 from the Visual_fMRI_TDA archive, preserving existing cells.

Use Python 3.11 and NumPy 1.26.4. All paths are relative to the supplied repository.
Both directions are pooled within participant. The one-sided alternative is a higher score for the first model.
"""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import platform
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np


SF, CN = "studyforrest10", "cneuromod4"
COHORTS = {
    SF: ("02", "04", "05", "06", "09", "10", "16", "17", "18", "20"),
    CN: ("01", "02", "03", "05"),
}
MODEL_NAMES = {
    "tda_selected": "h1", "original_template": "physical",
    "original_tda": "single_h1", "ordinary_selected": "weighted",
    "matched_ablation": "ablation",
}
COMPARISONS = {
    "h1": ("physical", "single_h1", "weighted", "ablation"),
    "fusion_h1": ("physical", "fusion_ablation_same", "fusion_ablation_tuned"),
    "fusion_equal_h1": ("physical", "h1", "fusion_equal_ablation"),
}
SOURCE = {
    "table": "generated/Table_A4.csv",  # Generated on the fly from archived model scores.
    "sf": "visual/replication15/decoder_round2/results/audit/subject_scores.csv",
    "cn": "visual/cneuromod_retinotopy_external/results/external_subject_scores.csv",
    "cn_q": "visual/cneuromod_retinotopy_external/results/external_quadrant_scores.csv",
    "blends": "visual/replication15/decoder_fusion/results/subjects.csv",
    "frames": "visual/replication15/decoder_fusion/results/frame_predictions.csv.gz",
}
OLD_SEED, NEW_SEED = 20261202, 20261227


def require(condition, label):
    if not condition:
        raise ValueError(label)


def close(x, y, label):
    require(math.isclose(float(x), float(y), rel_tol=0, abs_tol=1e-10),
            f"{label}: {x} versus {y}")


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def write(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def participant_scores(paths):
    """Validate participant summaries and retain exact count ratios for ties."""
    scores, denominators = {}, {}
    quadrants = defaultdict(dict)
    for row in rows(paths["cn_q"]):
        if row["target"] == "both":
            key = (CN, row["subject"], MODEL_NAMES[row["model"]])
            quadrants[key][int(row["quadrant"])] = (int(row["sum"]), int(row["size"]))

    # Check the two blend cohorts independently against archived frame predictions.
    counts = defaultdict(lambda: [[0, 0] for _ in range(4)])
    for row in rows(paths["frames"]):
        if row["cohort"] not in COHORTS:
            continue
        key = (row["cohort"], row["subject"], row["model"])
        q = int(row["true_q"])
        hit = (row["hit"] == "True")
        require(hit == (q == int(row["pred_q"])), f"Hit mismatch {key}")
        counts[key][q][0] += int(hit)
        counts[key][q][1] += 1

    for kind in ("sf", "cn", "blends"):
        for row in rows(paths[kind]):
            if row["target"] != "both":
                continue
            cohort = row.get("cohort", SF if kind == "sf" else CN)
            if cohort not in COHORTS:
                continue
            person = row["subject"]
            require(person in COHORTS[cohort], f"Unknown subject {person} in {cohort}")
            name = MODEL_NAMES.get(row["model"], row["model"])
            key = (cohort, person, name)
            hits, frames = int(row["hits"]), int(row["frames"])
            require(denominators.setdefault(key[:2], frames) == frames, f"Frames {key}")
            if kind == "blends" or cohort == CN:
                q = counts[key] if kind == "blends" else [quadrants[key][i] for i in range(4)]
                require(sum(x for x, _ in q) == hits and sum(n for _, n in q) == frames,
                        f"Frame counts {key}")
            if cohort == SF:
                require(frames == 160, f"StudyForrest denominator {key}")
                metric = Fraction(hits, frames)
            else:
                metric = sum(Fraction(x, n) for x, n in q) / 4
            field = {"sf": "accuracy", "cn": "ba", "blends": "metric"}[kind]
            close(row[field], metric, key)
            require(scores.setdefault(key, metric) == metric, f"Inconsistent model {key}")
    for cohort, expected in ((SF, 1600), (CN, 3696)):
        require(sum(denominators[cohort, i] for i in COHORTS[cohort]) == expected,
                f"Total frames for {cohort}")
    return scores


def exact_tail(deltas):
    """Exhaust all signs on exact paired differences, including ties in the tail."""
    unit = math.lcm(*(d.denominator for d in deltas))
    weights = [int(d * unit) for d in deltas]
    observed = sum(weights)
    tail = sum(sum(s * x for s, x in zip(signs, weights)) >= observed
               for signs in itertools.product((-1, 1), repeat=len(weights)))
    return tail, 2 ** len(weights)


def holm(pairs):
    adjusted, last = {}, 0.0
    for rank, (key, raw) in enumerate(sorted(pairs, key=lambda item: item[1])):
        last = max(last, min(1.0, (len(pairs) - rank) * raw))
        adjusted[key] = last
    return adjusted


def bootstrap_indices():
    for cohort, ids in COHORTS.items():
        seed = OLD_SEED if cohort == SF else NEW_SEED
        rng = np.random.default_rng(seed)
        yield (cohort, "h1"), (seed, rng.integers(len(ids), size=(100_000, len(ids))))
    # The two historical blend analyses used identical seeds and cohort order.
    rng = np.random.default_rng(OLD_SEED)
    for cohort, ids in COHORTS.items():
        draws = rng.integers(len(ids), size=(20_000, len(ids)))
        for model in ("fusion_h1", "fusion_equal_h1"):
            yield (cohort, model), (OLD_SEED, draws)


def complete(repo, out, baseline):
    paths = {k: repo / name for k, name in SOURCE.items()}
    paths["table"] = baseline
    original = list(rows(paths["table"]))
    old = {(r["cohort"], r["model"], r["comparator"]): r for r in original}
    expected = [(c, m, r) for c in COHORTS for m, refs in COMPARISONS.items() for r in refs]
    require(len(original) == len(old) == 20 and set(old) == set(expected), "Table A.4 keys")
    scores = participant_scores(paths)
    indices = dict(bootstrap_indices())
    family_tests, metrics, details, persons = defaultdict(list), {}, {}, []
    for key in expected:
        cohort, model, ref = key
        family = cohort + "_ensemble" if model == "h1" else model + "_both_cohorts"
        metric = "frame_accuracy" if cohort == SF else "balanced_accuracy"
        deltas = []
        for person in COHORTS[cohort]:
            first, second = scores[cohort, person, model], scores[cohort, person, ref]
            delta = 100 * (first - second)
            deltas.append(delta)
            persons.append(dict(cohort=cohort, model=model, comparator=ref,
                                subject=person, metric=metric, model_fraction=float(first),
                                comparator_fraction=float(second), delta_pp=float(delta),
                                exact_delta_pp=str(delta)))
        tail, total = exact_tail(deltas)
        seed, draws = indices[cohort, model]
        d = np.array(deltas, dtype=float)
        low, high = np.percentile(d[draws].mean(axis=1), [2.5, 97.5], method="linear")
        metrics[key] = dict(delta_pp=float(sum(deltas) / len(deltas)), ci_low_pp=float(low),
                            ci_high_pp=float(high), p_one_sided=tail / total)
        family_tests[family].append((key, tail / total))
        details[key] = dict(metric=metric, participants=len(deltas), resamples=len(draws),
                            seed=seed, tail=tail, signs=total, holm_family=family,
                            added="CI" if cohort == CN and model == "h1" else
                            "p_one_sided and p_holm" if model == "fusion_equal_h1" else "none")
    require(sorted(map(len, family_tests.values())) == [4, 4, 6, 6], "Holm families")
    for tests in family_tests.values():
        for key, adjusted in holm(tests).items():
            metrics[key]["p_holm"] = adjusted

    completed, inserted = {}, 0
    for key, row in old.items():
        c, m, r = key
        additions = ({"ci_low_pp", "ci_high_pp"} if c == CN and m == "h1" else
                     {"p_one_sided", "p_holm"} if m == "fusion_equal_h1" else set())
        updated = row.copy()
        for column, result in metrics[key].items():
            if row[column] == "":
                require(column in additions, f"Unexpected blank {key} {column}")
                updated[column] = repr(result)
                inserted += 1
            else:
                close(row[column], result, (key, column))
        completed[key] = updated

    require(inserted == 20, "Expected eight bounds and twelve p-values")
    out.mkdir(parents=True, exist_ok=False)
    write(out / "Table_A4.csv", list(completed.values()))
    write(out / "A4_inference.csv", [dict(completed[k], **details[k]) for k in expected])
    write(out / "A4_participant_differences.csv", persons)
    meta = dict(python=platform.python_version(), numpy=np.__version__,
                added_cells=inserted, verified_original_numeric_cells=100-inserted,
                inputs_sha256={SOURCE[k]: hashlib.sha256(p.read_bytes()).hexdigest()
                               for k, p in paths.items()})
    (out / "A4_run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    for key in expected:
        if details[key]["added"] != "none":
            print(*key, metrics[key], details[key]["tail"], "/", details[key]["signs"])
    print(f"Verified {100-inserted} existing cells, filled {inserted} blanks, "
          f"exported {len(persons)} paired participant differences.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Visual_fMRI_TDA repository root")
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    parser.add_argument("--baseline", type=Path, required=True, help="Provisional table generated by tables.py")
    args = parser.parse_args()
    complete(args.repo, args.out, args.baseline)
