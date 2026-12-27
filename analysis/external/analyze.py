"""Leave one session out within each CNeuroMod participant. See PLAN.md."""

import argparse, os, subprocess, json, tempfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from ripser import ripser
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("regional", nargs="?", type=Path, help="Source regional HDF5 directory")
parser.add_argument("display", nargs="?", type=Path, help="Source display event and mask directory")
parser.add_argument("out", type=Path, help="New results directory")
parser.add_argument("--offline", action="store_true", help="Use the distributed visual time series and flip onsets")
parser.add_argument("--export-inputs", type=Path, help="Extract the open subset into a new directory")
args = parser.parse_args()
REG, LOG, OUT = args.regional, args.display, args.out
if args.offline:
    if REG or LOG or args.export_inputs:
        parser.error("--offline expects only an output directory")
elif not (REG and LOG):
    parser.error("Supply both source directories or use --offline")
if not __debug__:
    parser.error("Enable Python assertions")
OUT.mkdir(exist_ok=False, parents=True)
if args.export_inputs:
    args.export_inputs.mkdir(parents=True, exist_ok=False)



def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


assert sha(HERE / "PLAN.md") == (HERE / "PLAN.sha256").read_text().split()[0]
if not args.offline:
    for src in json.loads((HERE / "display_sources.json").read_text()):
        assert sha(LOG / src["name"]) == src["sha256"]


def readh5(path, ses, task="rings"):
    key = f"ses-{ses}/ses-{ses}_task-{task}_timeseries"
    if os.environ.get("H5DUMP"):
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            dest = Path(tmp) / "series.bin"
            subprocess.run(
                [
                    os.environ["H5DUMP"],
                    "-d",
                    key,
                    "-b",
                    "LE",
                    "-o",
                    str(dest),
                    str(path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            x = np.fromfile(dest, dtype="<f4").reshape(202, 1000)
    else:
        import h5py

        with h5py.File(path, "r") as f:
            x = f[key][:]
    assert x.shape == (202, 1000)
    return x[:, np.r_[0:81, 500:581]].astype(float)


def clock(prefix):
    side = json.loads((LOG / (prefix + "_part-mag_bold.json")).read_text())
    assert side["RepetitionTime"] == 1.49
    r = pd.read_csv(LOG / (prefix + "_events.tsv"), sep="\t")
    f = r[r.trial_type == "flip"]
    assert (r.trial_type == "cycle").sum() == 8 and (f.condition == "RETRINGS").all()
    a = f.aperture.to_numpy().reshape(8, 420)
    assert (a[:4] == np.arange(420)).all() and (a[4:] == np.arange(419, -1, -1)).all()
    t = f.onset.to_numpy().reshape(8, 420)
    assert (np.diff(t.ravel()) > 0).all()
    assert (np.abs(t[:, -1] - t[:, 0] - 419 / 15) < 0.15).all()
    return a, t


def frames(ap, t, lag, d):
    ref = (np.arange(202) + 0.5) * 1.49 - lag
    pieces = []
    for c in range(4 * d, 4 * d + 4):
        i = np.flatnonzero((ref >= t[c, 0]) & (ref <= t[c, -1]))
        flip = np.searchsorted(t[c], ref[i], side="right") - 1
        b = ap[c, flip].astype(int) // 30
        assert np.array_equal(np.unique(b), np.arange(14))
        pieces.append(np.column_stack([i, b, flip]))
    return np.vstack(pieces).T


def unit(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    assert np.all(norm > 1e-10)
    return x / norm


def template(x, i, b):
    return unit(np.array([x[i[b == j]].mean(0) for j in range(14)]))


def h1(t):
    pi = np.random.default_rng(20261208).permutation(14)
    dist = cdist(t[pi], t[pi])
    ph = ripser(dist, distance_matrix=True, maxdim=1, coeff=47, do_cocycles=True)
    bars = ph["dgms"][1].astype(float)
    if not len(bars):
        return None, "no_loop", np.nan, np.nan, 0
    k = np.argmax(bars[:, 1] - bars[:, 0])
    b, e = bars[k]
    g = dist <= (b + e) / 2
    nc = connected_components(g, directed=False)[0]
    if nc != 1:
        return None, "disconnected", b, e, nc
    a = np.zeros_like(dist)
    for i, j, v in ph["cocycles"][1][k]:
        if g[i, j]:
            a[i, j] = (int(v) + 23) % 47 - 23
            a[j, i] = -a[i, j]
    ii, jj = np.triu(g, 1).nonzero()
    for i, j in zip(ii, jj):
        w = g[i] & g[j]
        if np.any(a[i, j] + a[j, w] + a[w, i]):
            return None, "nonclosed", b, e, nc
    f = np.linalg.lstsq(np.eye(14)[jj] - np.eye(14)[ii], a[ii, jj], rcond=None)[0]
    return (2 * np.pi * f)[np.argsort(pi)], "ok", b, e, nc


def score(t, q, b):
    dist = cdist(unit(q), t)
    ii = np.arange(len(q))
    result = {"direct": (dist[ii, b], dist[ii, 13 - b])}
    u, s, _ = np.linalg.svd(t - t.mean(0), full_matrices=False)
    theta, status, birth, death, nc = h1(t)
    maps = {
        "H1": theta,
        "PCA": np.arctan2(u[:, 1] * s[1], u[:, 0] * s[0]),
        "step": np.pi * np.arange(14) / 7,
    }
    j = dist.argsort(axis=1)[:, :3]
    w = 1 / np.maximum(1e-10, np.take_along_axis(dist, j, axis=1))
    for name, ang in maps.items():
        if ang is None:
            continue
        z = (w * np.exp(1j * ang[j])).sum(1) / w.sum(1)
        assert np.min(np.abs(z)) > 1e-9
        result[name] = tuple(
            np.degrees(np.abs(np.angle(z * np.exp(-1j * ang[k])))) for k in (b, 13 - b)
        )
    return result, (status, birth, death, nc)


# A monotonicity audit, independent of the projection and scoring steps.
# The source-only mode uses the full masks. The offline run needs no images.
if not args.offline:
    m = np.load(LOG / "apertures_ring.npz")["apertures"]
    assert m.shape == (768, 768, 420)
    v = np.arange(768) - 383.5
    r = np.hypot(v, v[:, None])
    radius = np.array([np.average(r, weights=mask) for mask in m.transpose(2, 0, 1).copy()])
    assert np.min(np.diff(radius)) > 0
    pd.DataFrame({"index": range(420), "weighted_radius_px": radius}).to_csv(
        OUT / "aperture_radii.csv", index=False
    )
    del m


def session_inputs(prefix, path, sid):
    """Use the same 162 columns and eight flip trains for either input route."""
    if args.offline:
        with np.load(HERE / "regional" / (prefix + ".npz"), allow_pickle=False) as data:
            x, t = data["roi"].astype(float), data["onset_s"]
        # Exact index order is checked in clock() before packaging the onsets.
        cycle = np.arange(420)
        ap = np.array([cycle] * 4 + [cycle[::-1]] * 4)
        assert x.shape == (202, 162) and t.shape == ap.shape
        assert np.all(np.diff(t.ravel()) > 0)
        assert np.all(np.abs(t[:, -1] - t[:, 0] - 419 / 15) < 0.15)
    else:
        ap, t = clock(prefix)
        x = readh5(path, sid)
        if args.export_inputs:
            # Validate lossless extraction from the float32 source.
            roi = x.astype("<f4")
            np.testing.assert_array_equal(x, roi)
            np.savez_compressed(args.export_inputs / (prefix + ".npz"),
                                roi=roi, onset_s=t.astype("<f8"))
    return x, ap, t


qc = []
folds = []
scores = []
labels = []
for row in pd.read_csv(
    HERE / "regional_sources.csv", dtype={"subject": str}
).itertuples():
    pid = row.subject
    if pid not in {"01", "02", "03", "05"}:
        raise ValueError("Unexpected participant in the retinotopy subset")
    path = None
    if not args.offline:
        path = REG / Path(row.relative_path).name
        assert sha(path) == row.sha256
    runs = {}
    clocks = {}
    for sid in (
        f"{k:03d}" for k in range(1, 7) if (pid, k) not in [("03", 1), ("05", 2)]
    ):
        pre = f"sub-{pid}_ses-{sid}_task-rings"
        x, ap, t = session_inputs(pre, path, sid)
        assert np.isfinite(x).all() and (x.std(0) > 1e-9).all()
        runs[sid] = x - x.mean(1, keepdims=True)
        clocks[sid] = ap, t
        qc.append(
            (
                pid,
                sid,
                len(x),
                x.shape[1],
                ap.size,
                t[0, 0],
                t[4, 0],
                t[-1, -1],
                np.max(np.diff(t, axis=1)),
            )
        )
    for lag in [6, 4, 8]:
        fr = {(sid, d): frames(*clocks[sid], lag, d) for sid in runs for d in [0, 1]}
        tm = {
            (sid, d): template(x, *fr[sid, d][:2])
            for sid, x in runs.items()
            for d in [0, 1]
        }
        for sid, test in runs.items():
            for d, name in enumerate(["expansion", "contraction"]):
                train = [k for k in runs if k != sid]
                T = unit(np.mean([tm[k, 1 - d] for k in train], axis=0))
                i, b, flip = fr[sid, d]
                s, info = score(T, test[i], b)
                key = pid, sid, lag, name
                labels.extend([(*key, k, h, a) for k, h, a in zip(i, b, flip)])
                folds.append((*key, len(i), "|".join(train), *info))
                for method, (radius_err, time_err) in s.items():
                    scores.append(
                        (
                            *key,
                            method,
                            len(i),
                            np.mean(radius_err),
                            np.mean(time_err),
                            np.mean(time_err - radius_err),
                        )
                    )
keys = ["person", "session", "lag", "test_direction"]


def save(data, cols, name):
    df = pd.DataFrame(data, columns=cols)
    df.to_csv(OUT / (name + ".csv"), index=False)
    return df


save(
    qc,
    [
        "person",
        "session",
        "volumes",
        "parcels",
        "flips",
        "first_onset",
        "reverse_onset",
        "last_onset",
        "max_flip_gap_s",
    ],
    "runs",
)
save(
    labels,
    keys
    + ["volume_zero_based", "radius_bin_zero_based", "flip_within_sweep_zero_based"],
    "alignment",
)
ff = save(
    folds,
    keys + ["n", "training_sessions", "h1_status", "birth", "death", "components"],
    "fits",
)
sc = save(
    scores, keys + ["method", "n", "radius", "time", "time_minus_radius"], "scores"
)
print(ff.groupby(["lag", "h1_status"]).n.agg(["count", "sum"]))
dirs = sc.groupby(["lag", "method", "person", "session"])
paired = (
    dirs[["radius", "time", "time_minus_radius"]].mean()[dirs.size() == 2].reset_index()
)
people = (
    paired.groupby(["lag", "method", "person"])
    .agg(
        sessions=("session", "size"),
        radius=("radius", "mean"),
        time=("time", "mean"),
        time_minus_radius=("time_minus_radius", "mean"),
    )
    .reset_index()
)
people.to_csv(OUT / "people.csv", index=False)
print(people[people.lag == 6].to_string(index=False))
summary = people.groupby(["lag", "method"]).agg(
    n=("person", "size"),
    sessions=("sessions", "sum"),
    radius=("radius", "mean"),
    time=("time", "mean"),
    time_minus_radius=("time_minus_radius", "mean"),
    positive=("time_minus_radius", lambda x: (x > 0).sum()),
)
print(summary.to_string())
summary.to_csv(OUT / "summary.csv")
