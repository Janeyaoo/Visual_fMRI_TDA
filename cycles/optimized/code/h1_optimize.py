"""Select an H1-only circular decoder from StudyForrest discovery participants."""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
BASE_CHOICES = [Path(os.environ["H1OPT_BASE_CODE"])] if "H1OPT_BASE_CODE" in os.environ else []
BASE_CHOICES.extend([HERE, HERE.parent.parent / "cycle_benchmark" / "code",
                     HERE.parent.parent / "训练圈数与解码基准" / "code"])
BASE = next(path for path in BASE_CHOICES if (path / "coordinates.py").is_file())
sys.path.insert(0, str(BASE))
from coordinates import CoordinateModels, _calibrate, _unit, fit_coordinates
from run_benchmark import DIRECTIONS, digest, load_sf, sf, source_cycles

READOUTS = ("knn3", "fourier1", "fourier2", "fourier3")
CANDIDATES = tuple(f"{space}_{readout}" for space in ("native","rank") for readout in READOUTS)
GRID = np.deg2rad(np.arange(720) * 0.5 + 0.25)
TIE_TOL = 1e-8


def equal_rank_angles(angles):
    """Space H1-derived circular ranks uniformly, treating numerically tied templates equally."""
    circle = np.remainder(angles, 2 * np.pi)
    ordered = np.sort(circle)
    gaps = np.diff(np.r_[ordered, ordered[0] + 2 * np.pi])
    gap_index = int(np.argmax(gaps))
    origin = ordered[gap_index] + gaps[gap_index] / 2
    shifted = (circle - origin) % (2 * np.pi)
    order = np.argsort(shifted)
    boundaries = np.r_[0, np.flatnonzero(np.diff(shifted[order]) > TIE_TOL) + 1, len(order)]
    ranks = np.empty(len(order), dtype=float)
    for low, high in zip(boundaries[:-1], boundaries[1:]):
        ranks[order[low:high]] = (low + high - 1) / 2
    return ranks * (2 * np.pi / len(order))


def harmonic_basis(theta, order):
    cols = [np.ones_like(theta)]
    for k in range(1, order + 1):
        cols.extend([np.cos(k * theta), np.sin(k * theta)])
    return np.stack(cols, axis=1)


def shortest_deg(a, b):
    return np.abs(np.rad2deg(np.angle(np.exp(1j * (a - b)))))


def fit_inputs(cycles, physical):
    return fit_coordinates(cycles, physical)


def predict_from_fit(fit, physical, x, config, *, coordinate="h1"):
    """Read a fitted set of source templates and coordinates. Returns radians and fit diagnostics."""
    if config not in CANDIDATES or coordinate not in ("h1", "physical"):
        raise ValueError(f"Unknown readout or coordinate: {config}, {coordinate}")
    if not np.isfinite(x).all() or x.ndim != 2 or x.shape[1] != fit.templates.shape[1]:
        raise ValueError("Test frames must be finite and use the source parcel mask")
    space, readout = config.split("_")
    original = fit.angles[coordinate]
    usable = bool(fit.diagnostics["h1_usable"])
    fallback = ""
    if coordinate == "h1" and not usable:
        angles = physical.copy()
        readout = "knn3"
        fallback = "unavailable_h1"
    elif space == "rank":
        angles, _ = _calibrate(equal_rank_angles(original), physical)
    else:
        angles = original

    if readout != "knn3":
        order = int(readout[-1])
        basis = harmonic_basis(angles, order)
        coefficients, _, rank, _ = np.linalg.lstsq(basis, fit.templates, rcond=None)
        if rank < basis.shape[1]:
            fallback = "rank_deficient_curve"
            readout = "knn3"
        else:
            curve = _unit(harmonic_basis(GRID, order) @ coefficients)
            pred = GRID[np.argmax(_unit(x) @ curve.T, axis=1)]
    if readout == "knn3":
        model = CoordinateModels(fit.templates, {"selected":angles}, {})
        pred = model.predict(x)["selected"]
    error = shortest_deg(angles, physical)
    return pred, {
        "h1_usable":usable, "fallback":fallback,
        "actual_readout":readout, "coordinate":coordinate, "config":config,
        "h1_lifetime":fit.diagnostics["h1_lifetime"],
        "h1_phase_fit":fit.diagnostics["h1_phase_fit"],
        "coordinate_mae_to_physical_deg":float(error.mean()),
        "coordinate_max_abs_to_physical_deg":float(error.max()),
        "coordinate_matches_physical":bool(error.max() < 1e-6),
        "template_angles_rad":json.dumps([float(v) for v in np.angle(np.exp(1j*angles))]),
    }


def predict_selected(cycles, physical, x, config, *, coordinate="h1"):
    """Predict on new single frames from one source direction. No test labels are accepted."""
    return predict_from_fit(fit_inputs(cycles, physical), physical, x, config, coordinate=coordinate)


def select(visual, out):
    out.mkdir(parents=True, exist_ok=True)
    train = load_sf(visual, "discovery", sf.DISCOVERY)
    rows = []
    for held in sf.DISCOVERY:
        others = [s for s in sf.DISCOVERY if s != held]
        for source, target in (DIRECTIONS, DIRECTIONS[::-1]):
            mask, cycles = source_cycles(train, others, source)
            physical = sf.quad.phase_radians(source)
            target_deg = np.tile(sf.quad.phase_radians(target), 5)
            truth = sf.quad.quadrant(target_deg)
            x = sf.centered_for_decoder(train[held,target], mask)
            for n_cycles in (2,3,5):
                for subset in combinations(range(5), n_cycles):
                    fit = fit_inputs(cycles[:,subset], physical)
                    for config in CANDIDATES:
                        pred, diag = predict_from_fit(fit,physical,x,config)
                        hits = int(np.count_nonzero(sf.quad.quadrant(pred) == truth))
                        error = shortest_deg(pred, target_deg)
                        rows.append(dict(subject=held,source=source,target=target,n_cycles=n_cycles,
                                         cycles="-".join(str(i+1) for i in subset),config=config,
                                         hits=hits,frames=len(x),error_sum_deg=error.sum(),
                                         h1_usable=diag["h1_usable"],fallback=diag["fallback"]))
    folds = pd.DataFrame(rows)
    folds.to_csv(out / "h1_dev_folds.csv", index=False)
    grid = []
    selected = {}
    for n in (2,3,5):
        by_n = []
        for cfg in CANDIDATES:
            part = folds.loc[(folds.n_cycles == n) & (folds.config == cfg)]
            hits = int(part.hits.sum())
            exposures = int(part.frames.sum())
            n_subsets = part.cycles.nunique()
            if len(part) != n_subsets * 10 or exposures != 800 * n_subsets:
                raise ValueError("Incomplete discovery validation folds")
            by_n.append(dict(n_cycles=n,config=cfg,n_subsets=n_subsets,n_participants=5,hits=hits,
                             frame_evaluations=exposures,mean_accuracy_pct=100*hits/exposures,
                             mae_deg=part.error_sum_deg.sum()/exposures,
                             n_unavailable_h1=int((~part.h1_usable).sum()),
                             n_fallback=int((part.fallback!="").sum())))
        winner = min(by_n, key=lambda row:(-row["hits"],row["mae_deg"],CANDIDATES.index(row["config"])))
        selected[str(n)] = winner["config"]
        for row in by_n:
            row["selected"] = row["config"] == winner["config"]
        grid.extend(by_n)
    pd.DataFrame(grid).to_csv(out / "h1_dev_grid.csv", index=False)
    record = {"selected":selected,"candidates":list(CANDIDATES),"training_subjects":list(sf.DISCOVERY),
              "source_directions":list(DIRECTIONS),"unique_discovery_frames":800,
              "selection_order":["highest_hits","lowest_circular_mae","candidate_order"],
              "readout_grid_centers_deg":{"start":0.25,"step":0.5,"length":len(GRID)},
              "circular_rank_tie_tolerance_rad":TIE_TOL,
              "sha256":{"protocol":digest(HERE.parent/"h1_development_protocol.md"),"h1_optimize.py":digest(Path(__file__)),
                        "coordinates.py":digest(BASE/"coordinates.py"),"run_benchmark.py":digest(BASE/"run_benchmark.py"),
                        "discovery_inputs.csv":digest(BASE/"reference/discovery_inputs.csv"),
                        "h1_dev_folds.csv":digest(out/"h1_dev_folds.csv"),"h1_dev_grid.csv":digest(out/"h1_dev_grid.csv")}}
    (out/"h1_selection.json").write_text(json.dumps(record,indent=2)+"\n")
    print("Selected on the five StudyForrest discovery participants:",selected)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--visual", type=Path, required=True)
    args.add_argument("--results", type=Path, default=HERE.parent/"results")
    options = args.parse_args()
    with threadpool_limits(limits=1):
        select(options.visual,options.results)
