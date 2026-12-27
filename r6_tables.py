"""Recompute Tables 2 and 3. Check archived CSVs by default or export to a directory.

    python r6_tables.py
    python r6_tables.py my_output
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent


def table_2(summary, data_dir):
    """Use complete StudyForrest sweeps and the H1 coordinate at each lag."""
    e = pd.read_csv(data_dir / "geometry_results/endpoint.csv", dtype={"ID": str})
    s = pd.read_csv(data_dir / "reversal_results/by_person.csv", dtype={"ID": str})
    e = e[e.omitted_cycle == "none"]
    s = s[s.coordinate == "H1"]
    rows = []
    for lag, ref in summary.iterrows():
        x = e[e.lag_s == lag].set_index("ID").ring_minus_wedge_E
        a = s[s.lag_s == lag].set_index("ID").time_minus_radius_deg
        if not (len(a) == len(x) == len(set(x.index) & set(a.index)) == 10):
            raise ValueError(f"Unexpected StudyForrest participant pairs at {lag} s")
        # Keep archived row order and reset the seed per lag as in study/controls.py.
        draws = np.random.default_rng(20261219).choice(a.to_numpy(), (100_000, len(a)))
        low, high = np.percentile(draws.mean(axis=1), [2.5, 97.5])
        positive = int((x > 0).sum())
        p = binomtest(positive, int((x != 0).sum())).pvalue
        values = [x.median(), positive, p, a.mean(), low, high, (a > 0).sum()]
        fields = ["median_E", "positive_E", "raw_sign_p", "SF_mean",
                  "SF_low", "SF_high", "SF_positive"]
        np.testing.assert_allclose(values, ref[fields], rtol=1e-9, atol=1e-11)
        rows.append([lag, len(x), *values])
    return pd.DataFrame(rows, columns=[
        "lag_s", "participants", "median_delta_E", "positive_delta_E_n",
        "delta_E_sign_p_two_sided", "mean_radius_advantage_deg",
        "ci95_low_deg", "ci95_high_deg", "positive_radius_advantage_n",
    ])


def table_3(summary, data_dir):
    """Average opposite directions, then sessions, then participants equally."""
    scores = pd.read_csv(data_dir / "external/results/scores.csv",
                         dtype={"person": str, "session": str})
    s = scores[scores.method == "H1"]
    keys = ["person", "session", "lag"]
    if s.duplicated(keys + ["test_direction"]).any() or not s.groupby(keys).size().eq(2).all():
        raise ValueError("Expected exactly two directions per session and lag")
    # Positive means equal radius matched more closely than equal elapsed time.
    by_session = (s.time - s.radius).groupby([s[k] for k in keys]).mean()
    wide = by_session.unstack("lag")
    if wide.isna().any().any() or list(wide.columns) != list(summary.index):
        raise ValueError("Inconsistent sessions across lags")
    per_person = wide.groupby(level="person").mean()
    sessions = wide.groupby(level="person").size()
    frames = s.groupby("lag").n.sum()
    means = per_person.mean()
    np.testing.assert_allclose(means, summary.CN_mean, rtol=1e-9)
    np.testing.assert_array_equal(frames, summary.CN_frames)
    np.testing.assert_array_equal((per_person > 0).sum(), summary.CN_positive)
    archived = pd.read_csv(data_dir / "external/results/people.csv", dtype={"person": str})
    expected = archived[archived.method == "H1"].pivot(
        index="person", columns="lag", values="time_minus_radius")
    pd.testing.assert_frame_equal(per_person, expected, rtol=1e-9, atol=1e-10)
    rows = [["radius_advantage", pid, sessions[pid], "degrees", *row]
            for pid, row in per_person.iterrows()]
    rows.append(["participant_mean", "", "", "degrees", *means])
    rows.append(["eligible_frames", "", "", "frames", *frames])
    return pd.DataFrame(rows, columns=[
        "measure", "participant", "sessions", "unit", *[f"lag_{lag}s" for lag in wide.columns],
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, help="Write Tables 2 and 3 here")
    parser.add_argument("--results", type=Path, default=ROOT / "analysis",
                        help="Archived or freshly refitted supplement directory")
    args = parser.parse_args()
    out, data_dir = args.output, args.results
    summary = pd.read_csv(data_dir / "checks/lag_summary.csv", index_col="lag_s").sort_index()
    if list(summary.index) != [4, 6, 8]:
        raise ValueError("Expected lags of 4, 6 and 8 seconds")
    for name, data in [("Table_2.csv", table_2(summary, data_dir)), ("Table_3.csv", table_3(summary, data_dir))]:
        # Keep the precision used in the released lag summary.
        text = data.to_csv(index=False, float_format="%.12g", lineterminator="\n")
        if out is None:
            if (ROOT / "tables" / name).read_text(encoding="utf-8") != text:
                raise ValueError(f"Archive mismatch in {name}")
            print("Verified", name)
        else:
            out.mkdir(parents=True, exist_ok=True)
            (out / name).write_text(text, encoding="utf-8")
            print("Wrote", out / name)


if __name__ == "__main__":
    main()
