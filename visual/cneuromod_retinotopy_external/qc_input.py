"""Read author-standardized CNeuroMod visual parcel series without accessing stimulus labels."""
import argparse
import csv
from functools import lru_cache
import hashlib
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np


ATLAS_TSV_HASH = "f0fe4a0db6bac7dce520ef0ff7550ae3960a651b499f2b464f8d761da3a533e2"
DSEG_MD5 = {
    "sub-01": "c6929b4f97ddc45eafb8c0e5947cc046", "sub-02": "6c625e87f5be6a312e8260e87e9b4036",
    "sub-03": "aa64c4742ac633c675ba440444126e08", "sub-05": "e6b6f4866626da76c028119986fe91ba",
}


def visual_labels(path):
    """Accept either authoritative TSV (index, name, color) or the training CBIG order file."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        lines = stream.readlines()
    if lines[0].startswith("index\t"):
        rows = [(int(row["index"]), row["name"]) for row in csv.DictReader(lines, delimiter="\t")]
    else:
        rows = [(int(a[0]), a[1]) for a in (line.split() for line in lines if line.strip())]
    if len(rows) != 1000 or {i for i, _ in rows} != set(range(1, 1001)):
        raise ValueError("Expected a complete 1,000-region Schaefer seven-network lookup table")
    vis = sorted((i, label) for i, label in rows if "_Vis_" in label)
    expected = [(offset+j, f"7Networks_{hemi}_Vis_{j}") for hemi, offset in [("LH",0),("RH",500)]
                for j in range(1,82)]
    if vis != expected:
        raise ValueError("The visual labels do not match the tested training atlas")
    return vis


@lru_cache(maxsize=8)
def _indices(dseg_path, lookup):
    if hashlib.md5(dseg_path.read_bytes()).hexdigest() != DSEG_MD5[dseg_path.name.split("_")[0]]:
        raise ValueError("Subject dseg checksum does not match its author-published git-annex key")
    image = nib.load(dseg_path)
    if image.shape!=(97,115,97) or not np.allclose(image.header.get_zooms(),2):
        raise ValueError("Unexpected Schaefer parcel space")
    raw = np.asarray(image.dataobj)
    values,counts = np.unique(raw, return_counts=True)
    if not np.array_equal(values, values.astype(int)) or values.min()!=0 or values.max()>1000:
        raise ValueError("Invalid parcel labels")
    names = visual_labels(lookup)
    # NiftiLabelsMasker -> nilearn.regions.img_to_signals_labels uses unique integer
    # region labels in ascending order, omitting background and parcels lost on resampling.
    by_id = dict(zip(values[1:].astype(int), range(len(values)-1)))
    columns = np.array([by_id.get(i,-1) for i,_ in names])
    return columns, tuple(label for _,label in names), len(by_id), dict(zip(values,counts))


def list_runs(h5_path):
    with h5py.File(h5_path, "r") as src:
        runs = []
        def visit(name, obj):
            if isinstance(obj,h5py.Dataset):
                runs.append(name)
        src.visititems(visit)
    return sorted(runs)


def read_visual(h5_path, run_key, dseg_path, schaefer_order_path):
    """Return unmodified author units as time x 162, label names and valid-column mask."""
    h5_path,dseg_path = Path(h5_path),Path(dseg_path)
    if h5_path.name.replace("_timeseries.h5","_dseg.nii.gz") != dseg_path.name:
        raise ValueError("Series and dseg must be matching subject/atlas derivatives")
    columns, labels, n, _ = _indices(dseg_path,Path(schaefer_order_path))
    available = columns>=0
    with h5py.File(h5_path,"r") as src:
        dataset = src[run_key]
        if dataset.ndim!=2 or dataset.shape[1]!=n or dataset.shape[0]<2:
            raise ValueError("Time series has a different parcel dimension from its own dseg")
        signal = np.zeros((dataset.shape[0],len(labels)), dtype=float)
        signal[:,available] = np.asarray(dataset)[:,columns[available]]
    valid = available & np.isfinite(signal).all(axis=0) & (np.std(signal,axis=0)>1e-9)
    signal[:,~valid] = 0.0
    return signal, labels, valid


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",type=Path)
    parser.add_argument("training_lookup",type=Path)
    a=parser.parse_args()
    author=a.inputs/"cneuro_atlas_qc_1000.tsv"
    assert hashlib.sha256(author.read_bytes()).hexdigest()==ATLAS_TSV_HASH
    assert visual_labels(author)==visual_labels(a.training_lookup)
    for sub in DSEG_MD5:
        h5,=a.inputs.glob(sub+"*Schaefer18*timeseries.h5")
        seg,=a.inputs.glob(sub+"*Schaefer18*dseg.nii.gz")
        _,_,n,counts=_indices(seg,a.training_lookup)
        voxel_counts=[counts.get(i,0) for i,_ in visual_labels(author)]
        for key in list_runs(h5):
            if "task-wedges" in key:
                x,_,valid=read_visual(h5,key,seg,a.training_lookup)
                print(sub,key,*x.shape,n,valid.sum(),min(voxel_counts),
                      f"{np.max(np.abs(x.mean(axis=0))):.9g}", f"{np.median(x.std(axis=0)):.6f}")
