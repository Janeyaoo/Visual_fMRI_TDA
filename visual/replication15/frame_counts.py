"""Tabulate quadrant judgments, including descriptive leave-one-out decoding in the unified five."""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

import inference15 as experiment


def aggregate(predictions):
    keys = ["cohort", "subject", "target", "frame"]
    counts_per_frame = predictions.groupby(keys).model.agg(["size", "nunique"])
    assert (counts_per_frame == 2).all().all()
    assert predictions.groupby(keys).target_rad.nunique().eq(1).all()
    predictions = predictions.copy()
    predictions["quadrant"] = experiment.quad.quadrant(predictions.target_rad) + 1
    predictions["correct"] = predictions.quadrant == experiment.quad.quadrant(predictions.pred_rad) + 1
    counts = predictions.groupby(["cohort", "model", "subject", "target", "quadrant"]).size()
    assert len(counts) == 15 * 2 * 2 * 4 and counts.eq(20).all()
    all_subjects = predictions.assign(cohort="combined_descriptive15")
    records = pd.concat([predictions, all_subjects], ignore_index=True)
    tables = []
    for detail in [[], ["target"], ["quadrant"]]:
        sub = records.groupby(["cohort", "model", *detail]).correct.agg(hits="sum", frames="size").reset_index()
        if "target" not in detail:
            sub["target"] = "both"
        if "quadrant" not in detail:
            sub["quadrant"] = "all"
        sub["accuracy"] = sub.hits / sub.frames
        tables.append(sub)
    return pd.concat(tables, ignore_index=True)[["cohort", "model", "target", "quadrant", "hits", "frames", "accuracy"]]


def main(regional, heldout_file, out):
    out.mkdir(parents=True, exist_ok=True)
    first = experiment.DISCOVERY
    scans = {(s, d): experiment.from_regional(regional, s, d)
             for s, d in itertools.product(first, experiment.DIRECTIONS)}
    assert len({scan.labels for scan in scans.values()}) == 1
    rows = []
    for source, target in (experiment.DIRECTIONS, experiment.DIRECTIONS[::-1]):
        for test in first:
            train = tuple(s for s in first if s != test)
            fold, _, _ = experiment.predict(scans, source, target, train, [test])
            rows.extend(fold)
    discovery = pd.DataFrame(rows)
    heldout = pd.read_csv(heldout_file, dtype={"subject": str})
    assert set(heldout.subject) == set(experiment.TEST) and not set(first).intersection(heldout.subject)
    assert len(discovery) == 1600 and len(heldout) == 3200
    q = pd.concat([discovery.assign(cohort="discovery5_leave_one_out"),
                   heldout.assign(cohort="replication10_frozen")], ignore_index=True)
    summary = aggregate(q)
    discovery.to_csv(out/"discovery5_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    summary.to_csv(out/"quadrant_counts.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regional", type=Path)
    parser.add_argument("heldout_predictions", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.regional, args.heldout_predictions, args.out)
