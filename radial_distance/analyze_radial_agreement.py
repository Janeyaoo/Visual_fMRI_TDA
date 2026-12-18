"""Compute group radial-distance Spearman correlations from archived StudyForrest scans."""
from argparse import ArgumentParser
from csv import DictReader, DictWriter
import gzip
import hashlib
from pathlib import Path
import json

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
CONDITIONS = {"retmapexp": "Expansion", "retmapcon": "Contraction"}
PAIR_I, PAIR_J = np.triu_indices(16, 1)
GAP = PAIR_J - PAIR_I
BOOTSTRAP_SEED = 20261207
BOOTSTRAP_COUNT = 10_000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_table(path, rows):
    with path.open("w", newline="") as handle:
        writer = DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_scaled_scan(path, record):
    """Match the archived percentage-change, nuisance and distance preprocessing."""
    assert sha(path) == record["sha256"], path
    with np.load(path, allow_pickle=False) as data:
        roi = data["roi"].astype(float)
        motion = data["motion"].astype(float)
        wm, csf = (data[key].astype(float).reshape(-1) for key in ("wm", "csf"))
        available = data["valid"].astype(bool)
        labels = tuple(data["labels"].tolist())
    assert roi.shape == (90, 162) and motion.shape == (90, 6)
    assert len(set(labels)) == 162 and all("_Vis_" in label for label in labels)
    good = available & np.isfinite(roi).all(axis=0)
    good[good] &= (roi[:, good].std(axis=0) > 1e-9) & (roi[:, good].mean(axis=0) > 1e-9)
    assert good.sum() == int(record["available"])
    mask = np.fromstring(record["mask_idx_zero_based"], dtype=int, sep="|")
    assert len(mask) == int(record["shared_all4"]) and len(mask) >= 8 and np.all(good[mask])

    # The fit is columnwise. Regress on all parcels valid in this scan, then
    # apply the frozen four-scan common mask before spatial centring.
    nuisance = np.column_stack([np.ones(90), np.arange(90), motion, wm, csf])
    signals = 100 * (roi[:, good] / roi[:, good].mean(axis=0) - 1)
    residual = np.zeros((80, 162))
    residual[:, good] = (signals - nuisance @ np.linalg.lstsq(nuisance, signals, rcond=None)[0])[5:85]
    residual = residual[:, mask]
    residual -= residual.mean(axis=1, keepdims=True)
    scale = np.median(pdist(residual))
    np.testing.assert_allclose(scale, float(record["run_scale_80frames"]), atol=1e-10, rtol=0)
    return (residual / scale).reshape(5, 16, -1)


def response_edges(cycles, shifts):
    positions = (np.arange(16)[None, None, :] + shifts[:, :, None]) % 16
    stage_centroids = cycles[np.arange(5)[None, :, None], positions, :].mean(axis=1)
    return np.stack([pdist(row) for row in stage_centroids])


def spearman_rows(values):
    ranks = rankdata(values, axis=-1)
    ranks -= ranks.mean(axis=-1, keepdims=True)
    model = rankdata(GAP)
    model -= model.mean()
    norm = np.linalg.norm(ranks, axis=-1) * np.linalg.norm(model)
    if np.any(norm == 0):
        raise ValueError("Cannot calculate Spearman correlation for a constant distance matrix")
    return (ranks @ model) / norm


def holm(p):
    values = np.asarray(p, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(p), 0, -1)))
    return adjusted


def archive_reference(path):
    refs = {}
    with gzip.open(path, "rt", newline="") as handle:
        for row in DictReader(handle):
            if row["task"] in CONDITIONS:
                key = (row["task"], row["subject"])
                slot = (int(row["first_bin"])-1, int(row["second_bin"])-1)
                refs.setdefault(key, {})[slot] = float(row["distance"])
    assert all(len(val) == 120 for val in refs.values())
    return {key: np.array([val[i, j] for i, j in zip(PAIR_I, PAIR_J)]) for key, val in refs.items()}


def analyze(source, output):
    provenance = json.loads((source / "provenance.json").read_text())
    for name, checksum in provenance["sha256"].items():
        assert sha(source / name) == checksum, name
    original = json.loads((source / "complete.json").read_text())
    people = original["people"]
    assert len(people) == 10 and len(set(people)) == 10
    with (source / "scan_qc.csv").open(newline="") as handle:
        quality = {(row["task"], row["subject"]): row for row in DictReader(handle)}
    with np.load(source / "shifts.npz", allow_pickle=False) as raw:
        assert raw["subjects"].tolist() == people
        assert raw["axes"].tolist() == ["iteration", "task", "subject", "cycle"]
        assert raw["shifts"].shape == (1000, 4, 10, 5)
        assert not np.any(raw["shifts"][0]) and np.max(raw["shifts"]) < 16
        shifts = {task: raw["shifts"][:, list(raw["tasks"]).index(task)].astype(int)
                  for task in CONDITIONS}
    archived = archive_reference(source / "observed_pair_distances.csv.gz")
    bootstrap = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(people), size=(BOOTSTRAP_COUNT, len(people)))
    summary, draws, pairs, individual = [], [], [], []
    max_distance_error = max_rho_error = 0.0
    for task, name in CONDITIONS.items():
        personal_rdm = np.stack([
            response_edges(load_scaled_scan(source / "data/regional" / f"sub-{person}" / f"{task}.npz",
                                           quality[task, person]), shifts[task][:, j])
            for j, person in enumerate(people)])
        group_rdm = personal_rdm.mean(axis=0)
        for person, matrix in zip([*people, "group_RDM"], [*personal_rdm, group_rdm]):
            ref = archived[task, person]
            np.testing.assert_allclose(matrix[0], ref, atol=1e-10, rtol=0)
            max_distance_error = max(max_distance_error, float(np.max(np.abs(matrix[0] - ref))))
        rho = spearman_rows(group_rdm)
        for b in (0, 1, 17, 127, 500, 999):
            expected = spearmanr(group_rdm[b], GAP).statistic
            np.testing.assert_allclose(rho[b], expected, atol=1e-13, rtol=0)
            max_rho_error = max(max_rho_error, abs(float(rho[b] - expected)))

        sampled_rdm = personal_rdm[:, 0, :][bootstrap].mean(axis=1)
        lower, upper = np.quantile(spearman_rows(sampled_rdm), [.025, .975])
        null = rho[1:]
        null_median = float(np.median(null))
        exceed = int(np.count_nonzero(null >= rho[0]))
        summary.append(dict(direction=name, n_participants=len(people), n_pairs=len(GAP),
                            n_cycles=shifts[task].shape[-1], n_permutations=len(null),
                            observed_rho=float(rho[0]), null_median_rho=null_median,
                            null_95th_percentile=float(np.quantile(null, .95)),
                            observed_minus_null_median=float(rho[0])-null_median, null_at_or_above=exceed,
                            p_one_sided=(1+exceed)/(len(null)+1),
                            group_rho_bootstrap95_low=float(lower), group_rho_bootstrap95_high=float(upper)))
        draws.extend(dict(direction=name, draw=j, rho=float(value)) for j, value in enumerate(rho))
        radius = np.arange(1, 17) if task == "retmapexp" else np.arange(16, 0, -1)
        pairs.extend(dict(direction=name, sweep_bin_a=i+1, sweep_bin_b=j+1,
                          radius_level_a=radius[i], radius_level_b=radius[j],
                          radial_gap_levels=radius_gap, group_response_distance=dist)
                     for i, j, radius_gap, dist in zip(PAIR_I, PAIR_J, GAP, group_rdm[0]))
        individual.extend(dict(direction=name, participant=person, observed_rho=float(value))
                          for person, value in zip(people, spearman_rows(personal_rdm[:, 0])))

    for row, p in zip(summary, holm([r["p_one_sided"] for r in summary])):
        row["p_holm_two_directions"] = float(p)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("group_summary.csv", summary), ("group_cycle_shift_distribution.csv", draws),
                       ("group_pair_distances.csv", pairs), ("participant_observed_rho.csv", individual)]:
        write_table(output / name, rows)
    results = dict(observed_person_and_group_distance_values_checked=len(CONDITIONS)*(len(people)+1)*len(GAP),
                   max_absolute_archive_distance_error=max_distance_error,
                   spearman_reference_checks=12, max_absolute_spearman_error=max_rho_error,
                   bootstrap_draws=BOOTSTRAP_COUNT, bootstrap_seed=BOOTSTRAP_SEED, summary=summary)
    (output / "verification.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "inputs")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    analyze(args.inputs, args.out)
