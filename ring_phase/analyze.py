"""Compare two correspondences on the same frozen H1 ring coordinate."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import binomtest

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("ring_archive", type=Path, help="Ring analysis directory")
parser.add_argument("blind_fit", type=Path, help="Path to original withheld-angles templates/fit_blind.py")
parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
sys.path.insert(0, str(args.ring_archive.resolve() / "decoding"))
sys.path.insert(0, str(args.blind_fit.resolve().parent))
import radial
from fit_blind import angle_only

def circular_error(z, reference):
    return np.rad2deg(np.abs(np.angle(z * np.conj(reference))))

def project(x, templates, coords):
    dist = cdist(radial.UNIT(x), templates)
    neighbours = dist.argsort(axis=1)[:, :3]
    weight = 1 / np.maximum(np.take_along_axis(dist, neighbours, axis=1), 1e-10)
    z = (weight * coords[neighbours]).sum(axis=1) / weight.sum(axis=1)
    assert np.all(np.abs(z) > 1e-8)
    return z / np.abs(z)

def main():
    archive = args.ring_archive
    meta = json.loads((archive / "decoding/results/frozen/record.json").read_text())
    scans, digests = radial.load(meta["test"], archive / "data/regional", archive.resolve().parent / "visual/replication15/regional")
    train, _ = radial.load(meta["training"], archive / "data/regional", archive.resolve().parent / "visual/replication15/regional")
    models, frames = [], []
    for source, target in (radial.REG, radial.REG[::-1]):
        path = archive / "decoding/results/frozen" / (source + ".npz")
        assert radial.checksum(path) == meta["models"][source]["sha256"]
        with np.load(path) as a:
            template, mask = a["templates"], a["mask"]
        fitted_mask, fitted_t, _ = radial.fit(meta["training"], train, source)
        np.testing.assert_array_equal(fitted_mask, mask)
        np.testing.assert_allclose(fitted_t, template, atol=1e-10)
        # Coordinates are fitted to anonymized discovery template rows in a fixed random order.
        shuffle = np.random.default_rng(20261208).permutation(16)
        theta, birth, death, _, _ = angle_only(template[shuffle])
        coords = np.empty(16, dtype=complex)
        coords[shuffle] = np.exp(1j * theta)
        for step, z in enumerate(coords):
            models.append(dict(source=source, step=step+1, coordinate_rad=np.angle(z), birth=birth, death=death))
        for person in meta["test"]:
            for test in (source, target):
                x = radial.sf.centered_for_decoder(scans[person,test], mask)
                z = project(x, template, coords)
                step = np.tile(np.arange(16), 5)
                radius_step = 15-step if test != source else step
                frames.append(pd.DataFrame(dict(subject=person, source=source, target=test,
                    transfer="opposite" if test != source else "same", cycle=np.repeat(np.arange(1,6),16),
                    step=step+1, radius=radial.ranks(test)[step], predicted_rad=np.angle(z),
                    radius_error_deg=circular_error(z, coords[radius_step]),
                    phase_error_deg=circular_error(z, coords[step]))))
    f = pd.concat(frames, ignore_index=True)
    assert len(f)==3200 and len(meta["test"])==10 and not set(meta["test"]) & set(meta["training"])
    p = f.groupby(["subject","transfer","target"])[["radius_error_deg","phase_error_deg"]].mean().reset_index()
    p["advantage_deg"] = p.phase_error_deg - p.radius_error_deg
    paired = p[p.transfer=="opposite"].groupby("subject")[["radius_error_deg","phase_error_deg","advantage_deg"]].mean()
    wins = int((paired.advantage_deg>0).sum())
    nonzero = int((paired.advantage_deg!=0).sum())
    out=args.out
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(models).to_csv(out/"source_coordinates.csv",index=False)
    f.to_csv(out/"frames.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    p.to_csv(out/"direction_by_person.csv",index=False)
    paired.to_csv(out/"paired.csv")
    summary=dict(discovery=meta["training"],evaluation=meta["test"],means_deg=paired.mean().to_dict(),
        median_advantage_deg=float(paired.advantage_deg.median()), radius_wins=wins,
        two_sided_sign_p=binomtest(wins,nonzero).pvalue,
        direction_means=p.groupby(["transfer","target"])[["radius_error_deg","phase_error_deg"]].mean().reset_index().to_dict("records"),
        input_digests=digests)
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(paired.round(2))
    print(json.dumps({k:v for k,v in summary.items() if k!="input_digests"},indent=2))
if __name__=="__main__":
    main()
