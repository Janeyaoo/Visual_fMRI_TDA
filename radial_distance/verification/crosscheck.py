"""Independent construction of the archived shifts using explicit per-cycle roll."""
from pathlib import Path
from csv import DictReader
import json
import sys

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from analyze_radial_agreement import load_scaled_scan

records = list(DictReader((root / "inputs/scan_qc.csv").open()))
values = {(r["direction"], int(r["draw"])): float(r["rho"])
          for r in DictReader((root / "results/group_cycle_shift_distribution.csv").open())}
max_error = 0.0
exceedances = {}
with np.load(root / "inputs/shifts.npz", allow_pickle=False) as batch:
    people = list(batch["subjects"])
    conditions = list(batch["tasks"])
    shifts = batch["shifts"]
    for task, direction in (("retmapexp", "Expansion"), ("retmapcon", "Contraction")):
        sequences = []
        for p in people:
            row = next(r for r in records if r["task"] == task and r["subject"] == p)
            sequences.append(load_scaled_scan(root / f"inputs/data/regional/sub-{p}/{task}.npz", row))
        ordinal_radius = np.arange(1, 17) if direction == "Expansion" else np.arange(16, 0, -1)
        gap = pdist(ordinal_radius.reshape(-1, 1), metric="cityblock")
        reference = []
        for draw, shift in enumerate(shifts[:, conditions.index(task)]):
            matrices = []
            for cycles, offsets in zip(sequences, shift):
                rolled = [np.roll(v, -int(k), axis=0) for v, k in zip(cycles, offsets)]
                matrices.append(pdist(np.mean(rolled, axis=0), metric="euclidean"))
            expected = float(spearmanr(np.mean(matrices, axis=0), gap).statistic)
            error = abs(values[direction, draw] - expected)
            assert error < 1e-13
            max_error = max(max_error, error)
            reference.append(expected)
        exceedances[direction] = int(np.sum(np.asarray(reference[1:]) >= reference[0]))
assert exceedances == {"Expansion": 0, "Contraction": 25}
print(json.dumps({"all_group_spearman_values_checked":len(values),
                  "max_absolute_difference":max_error,
                  "null_exceedances":exceedances}, indent=2))
