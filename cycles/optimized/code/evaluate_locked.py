"""Apply the discovery-selected H1 readout and its matched physical-coordinate control."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def run(base, visual, out):
    model_code = base.resolve() / "code"
    os.environ["H1OPT_BASE_CODE"] = str(model_code)
    sys.path.insert(0, str(model_code))
    import run_benchmark as benchmark
    from h1_optimize import fit_inputs, predict_from_fit

    lock_path = out / "h1_selection.json"
    lock = json.loads(lock_path.read_text())
    here = Path(__file__).resolve().parent
    verify = {"protocol":here.parent/"h1_development_protocol.md",
              "h1_optimize.py":here/"h1_optimize.py", "coordinates.py":model_code/"coordinates.py",
              "run_benchmark.py":model_code/"run_benchmark.py",
              "discovery_inputs.csv":model_code/"reference/discovery_inputs.csv",
              "h1_dev_folds.csv":out/"h1_dev_folds.csv","h1_dev_grid.csv":out/"h1_dev_grid.csv"}
    assert set(verify) == set(lock["sha256"])
    assert all(benchmark.digest(path) == lock["sha256"][name] for name,path in verify.items())
    selected = lock["selected"]
    assert set(selected) == {"2", "3", "5"}
    sf = benchmark.sf
    train = benchmark.load_sf(visual, "discovery", sf.DISCOVERY)
    test = benchmark.load_sf(visual, "test", sf.TEST)
    labels = next(iter(train.values())).labels
    ext = {}
    for person, session, direction, scan, frames, _truth in benchmark.external_runs(visual, labels):
        ext[person, session, direction] = (scan, frames)

    index = pd.read_csv(base / "results/frame_index.csv.gz", dtype={"subject": str})
    subsets = pd.read_csv(base / "results/subsets.csv")
    assert np.array_equal(index.frame_id, np.arange(5296))
    assert np.array_equal(subsets.subset_id, np.arange(21))
    y = np.full((len(subsets), len(index)), np.nan)
    control = np.full_like(y, np.nan)
    fits = []
    for source, target in (sf.DIRECTIONS, sf.DIRECTIONS[::-1]):
        mask, cycles = benchmark.source_cycles(train, sf.DISCOVERY, source)
        phase = sf.quad.phase_radians(source)
        data = index.loc[index.source.eq(source), ["cohort","subject","session","frame","target","frame_id"]]
        assert data.target.eq(target).all()
        matrices, columns = [], []
        for (cohort, person, session), block in data.groupby(["cohort","subject","session"],sort=False):
            frames = block.frame.to_numpy(int)
            if cohort == "StudyForrest":
                scan = test[person, target]
                assert np.array_equal(frames, np.arange(80))
            else:
                assert cohort == "CNeuroMod"
                scan, eligible = ext[person, session, target]
                assert np.array_equal(frames, eligible)
            assert scan.labels == labels
            matrices.append(sf.centered_for_decoder(scan, mask)[frames])
            columns.extend(block.frame_id)
        signals = np.concatenate(matrices)
        assert len(set(columns)) == len(columns) and np.isfinite(signals).all()
        for subset in subsets.itertuples():
            indices = [int(c)-1 for c in subset.cycles.split("-")]
            assert len(indices) == subset.n_cycles
            config = selected[str(subset.n_cycles)]
            subset_cycles = cycles[:, indices, :, :]
            fit = fit_inputs(subset_cycles,phase)
            angles, info = predict_from_fit(fit, phase, signals, config, coordinate="h1")
            ctrl, _ = predict_from_fit(fit, phase, signals, config, coordinate="physical")
            y[subset.subset_id, columns] = angles
            control[subset.subset_id, columns] = ctrl
            fits.append(dict(subset_id=subset.subset_id,n_cycles=subset.n_cycles,source=source,
                             n_features=int(mask.sum()),**info))
    assert np.isfinite(y).all() and np.isfinite(control).all()
    np.savez_compressed(out / "optimized_predictions.npz", h1_opt=y)
    np.savez_compressed(out / "matched_physical_predictions.npz", physical_matched=control)
    pd.DataFrame(fits).to_csv(out / "optimized_fit_status.csv", index=False)
    inputs = {name:benchmark.digest(base/"results"/name) for name in
              ("frame_index.csv.gz", "subsets.csv", "predictions.npz", "summary.csv", "subject_scores.csv")}
    fingerprint = {"selection_file_sha256":benchmark.digest(lock_path),
                   "method_file_sha256":benchmark.digest(Path(__file__).with_name("h1_optimize.py")),
                   "protocol_sha256":benchmark.digest(Path(__file__).resolve().parents[1]/"protocol.md"),
                   "base_inputs_sha256":inputs}
    (out / "evaluation_lock.json").write_text(json.dumps(fingerprint, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--visual", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.base, args.visual, args.results)
