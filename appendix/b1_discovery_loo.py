"""Reconstruct the two arc distances in Table B.1, with leave-one-out discovery fits.

Run with Python 3.11 and the dependencies of the Visual_fMRI_TDA repository.
The input checkout is read-only. All products are written to a new output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import ripser
import scipy


SEED = 20261208
MEASURES = ["radius_error_deg", "phase_error_deg", "advantage_deg"]
TOL = 1e-8


def read_csv(path):
    return pd.read_csv(path, dtype={"subject": str}, float_precision="round_trip")


def archived_functions(repo):
    # The public archive stores shared vendor files once, under visual/.
    # The original analyze.py parses its CLI at import. Supply its two input
    # paths and run under a non-main name to expose the original functions.
    sys.path.insert(0, str(repo / "visual/replication15"))
    driver = repo / "ring_phase/analyze.py"
    saved = sys.argv
    try:
        sys.argv = [str(driver), str(repo / "rings"),
                    str(repo / "followup/withheld_angles/templates/fit_blind.py")]
        return runpy.run_path(str(driver), run_name="ring_reference")
    finally:
        sys.argv = saved


def fit(alg, training, scans, source):
    """Use the training participants' coverage masks and source-run responses only."""
    subset = {(p, source): scans[p, source] for p in training}
    mask, templates, _ = alg["radial"].fit(training, subset, source)
    np.testing.assert_array_equal(mask, np.logical_and.reduce([x.valid for x in subset.values()]))
    order = np.random.default_rng(SEED).permutation(16)
    theta, birth, death, edges, classes = alg["angle_only"](templates[order])
    coords = np.empty(16, dtype=complex)
    coords[order] = np.exp(1j * theta)
    diagnosis = dict(training="|".join(training), source=source, n_training=len(training),
                     n_parcels=int(mask.sum()), birth=birth, death=death,
                     midpoint_edges=int(edges), h1_classes=int(classes))
    return mask, templates, coords, diagnosis


def score(alg, person, source, target, scan, model):
    mask, templates, coords, _ = model
    radial = alg["radial"]
    x = radial.sf.centered_for_decoder(scan, mask)
    # The archived loader regresses all 90 volumes and selects [5:85] at 6 s.
    assert x.shape == (80, int(mask.sum()))
    pred = alg["project"](x, templates, coords)
    # No target labels or indices are available to the projection.
    step = np.tile(np.arange(16), 5)
    matched = 15 - step if source != target else step
    np.testing.assert_array_equal(radial.ranks(source)[matched], radial.ranks(target)[step])
    return pd.DataFrame(dict(
        subject=person, source=source, target=target,
        transfer="opposite" if source != target else "same",
        cycle=np.repeat(np.arange(1, 6), 16), step=step + 1, radius=radial.ranks(target)[step],
        predicted_rad=np.angle(pred),
        radius_error_deg=alg["circular_error"](pred, coords[matched]),
        phase_error_deg=alg["circular_error"](pred, coords[step]),
    ))


def summarize(frames):
    columns = ["subject", "transfer", "target"]
    assert frames.groupby(columns).size().eq(80).all()
    assert not frames.duplicated(columns + ["cycle", "step"]).any()
    assert np.isfinite(frames[MEASURES[:2]].to_numpy()).all()
    by_dir = frames.groupby(columns, as_index=False)[MEASURES[:2]].mean()
    by_dir["advantage_deg"] = by_dir.phase_error_deg - by_dir.radius_error_deg
    opposite = by_dir[by_dir.transfer == "opposite"]
    assert opposite.groupby("subject").size().eq(2).all()
    paired = opposite.groupby("subject", as_index=False)[MEASURES].mean()
    return by_dir, paired


def check_rows(result, reference, keys, values):
    a = result.set_index(keys)[values].sort_index()
    b = reference.set_index(keys)[values].sort_index()
    assert a.index.is_unique and a.index.equals(b.index)
    errors = (a - b).abs()
    np.testing.assert_allclose(a, b, atol=TOL, rtol=0, equal_nan=False)
    return {key: float(value) for key, value in errors.max().items()}


def main(repo, out, baseline):
    alg = archived_functions(repo)
    radial = alg["radial"]
    reference = repo / "ring_phase"
    frozen = repo / "rings/decoding/results/frozen"
    meta = json.loads((frozen / "record.json").read_text())
    ref = json.loads((reference / "summary.json").read_text())
    discovery, test = meta["training"], meta["test"]
    assert discovery == list(radial.sf.DISCOVERY) == ref["discovery"]
    assert test == list(radial.sf.TEST) == ref["evaluation"]
    assert len(set(discovery)) == 5 and len(set(test)) == 10 and set(discovery).isdisjoint(test)
    inputs = (repo / "rings/data/regional", repo / "visual/replication15/regional")
    scans, digests = radial.load(discovery, *inputs)
    assert digests == meta["input_sha256"]
    assert all(list(s.labels) == meta["labels"] for s in scans.values())

    frames, folds, coordinates = [], [], []
    for hold in discovery:
        training = [p for p in discovery if p != hold]
        assert len(training) == 4 and hold not in training
        for source, target in (radial.REG, radial.REG[::-1]):
            model = fit(alg, training, scans, source)
            mask, _, coords, diagnostic = model
            x = scans[hold, target]
            folds.append(dict(subject=hold, target=target, **diagnostic,
                              available_target_parcels=int(x.valid[mask].sum())))
            for k, z in enumerate(coords):
                coordinates.append(dict(subject=hold, source=source, step=k+1, coordinate_rad=np.angle(z)))
            frames.append(score(alg, hold, source, target, x, model))
    loo_frames = pd.concat(frames, ignore_index=True)
    loo_directions, loo_paired = summarize(loo_frames)
    assert len(loo_frames) == 800 and len(loo_directions) == 10 and len(loo_paired) == 5
    loo_directions.insert(1, "source", loo_directions.target.map(dict(zip(radial.REG, radial.REG[::-1]))))
    means = loo_directions.groupby("target", as_index=False)[MEASURES].mean()
    means.loc[len(means)] = ["both", *loo_paired[MEASURES].mean()]
    means.insert(1, "n_participants", len(discovery))

    # Only now load the original test runs. Refit using all five discovery
    # people and verify the same implementation on every archived frame.
    held, test_digests = radial.load(test, *inputs)
    assert test_digests == ref["input_digests"]
    assert all(list(s.labels) == meta["labels"] for s in held.values())
    test_frames = []
    for source in radial.REG:
        model = fit(alg, discovery, scans, source)
        path = frozen / (source + ".npz")
        assert radial.checksum(path) == meta["models"][source]["sha256"]
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(model[0], saved["mask"])
            np.testing.assert_allclose(model[1], saved["templates"], rtol=0, atol=1e-10)
        for person in test:
            for target in radial.REG:
                test_frames.append(score(alg, person, source, target, held[person, target], model))
    test_frames = pd.concat(test_frames, ignore_index=True)
    by_direction, paired = summarize(test_frames)
    assert len(test_frames) == 3200 and len(by_direction) == 40 and len(paired) == 10
    checks = {
        "all_frames": check_rows(test_frames, read_csv(reference / "frames.csv.gz"),
                                 ["subject", "source", "target", "transfer", "cycle", "step", "radius"],
                                 ["predicted_rad", *MEASURES[:2]]),
        "all_directions": check_rows(by_direction, read_csv(reference / "direction_by_person.csv"),
                                     ["subject", "target", "transfer"], MEASURES),
        "opposite_paired": check_rows(paired, read_csv(reference / "paired.csv"), ["subject"], MEASURES),
    }
    table = read_csv(baseline)
    assert table.loc[table.cohort == "discovery", MEASURES].isna().all().all()
    checks["table_heldout"] = check_rows(paired, table[table.cohort == "heldout"], ["subject"], MEASURES)
    table = table.set_index("subject")
    assert set(table.index[table.cohort == "discovery"]) == set(discovery)
    table.loc[discovery, MEASURES] = loo_paired.set_index("subject").loc[discovery, MEASURES]
    assert not table[MEASURES].isna().any().any()
    sources = ["ring_phase/analyze.py", "rings/decoding/radial.py",
               "followup/withheld_angles/templates/fit_blind.py", "visual/replication15/inference15.py",
               "visual/quadrants/decode.py", "visual/retinotopy/analyze.py",
               "rings/decoding/results/frozen/record.json", "ring_phase/summary.json"]
    validation = dict(
        python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
        pandas=pd.__version__, ripser=ripser.__version__, seed=SEED, lag_s=6, neighbours=3,
        discovery=discovery, independent_test=test, training_per_discovery_fold=4,
        n_discovery_opposite_frames=len(loo_frames), n_validation_frames=len(test_frames),
        n_input_scan_digests_checked=sum(map(len, [*digests.values(), *test_digests.values()])),
        max_abs_differences=checks, absolute_tolerance=TOL,
        validation_means_deg=paired[MEASURES].mean().to_dict(),
        source_sha256={s: hashlib.sha256((repo / s).read_bytes()).hexdigest() for s in sources},
    )
    out.mkdir(exist_ok=False, parents=True)
    for name, df in [
        ("discovery_by_direction", loo_directions), ("discovery_paired", loo_paired),
        ("discovery_means", means), ("folds", pd.DataFrame(folds)),
        ("source_coordinates", pd.DataFrame(coordinates)), ("test10_paired", paired),
        ("Table_B1_completed", table.reset_index()),
    ]:
        df.to_csv(out / f"{name}.csv", index=False)
    loo_frames.to_csv(out / "discovery_frames.csv.gz", index=False,
                      compression={"method": "gzip", "mtime": 0})
    (out / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(loo_paired.to_string(index=False))
    print(means.to_string(index=False))
    print("Validated 3,200 original frames. Maximum absolute differences:", checks)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to retain all validation checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Visual_fMRI_TDA checkout")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--baseline", type=Path, required=True, help="Provisional table generated by tables.py")
    args = parser.parse_args()
    main(args.repo.resolve(), args.out.resolve(), args.baseline.resolve())
