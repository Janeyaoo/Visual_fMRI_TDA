"""Extract the small measured examples for the study-design figure from existing archives."""
import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from ripser import ripser

HERE = Path(__file__).resolve().parent

def clean(path):
    with np.load(path) as run:
        mask = run["valid"].astype(bool)
        roi = run["roi"][:, mask].astype(float)
        X = np.column_stack([np.ones(90), np.arange(90), run["motion"], run["wm"], run["csf"]])
        roi = 100 * (roi / roi.mean(axis=0) - 1)
        resid = (roi - X @ np.linalg.lstsq(X, roi, rcond=None)[0])[5:85]
        assert mask.all() and resid.shape == (80,162)
        return resid - resid.mean(axis=1, keepdims=True), run["roi_ids"].copy(), run["labels"].astype(str)

def main(archive, results, out):
    paths = {}
    def source(p):
        root=archive if p.is_relative_to(archive) else results
        key=("archive/" if root==archive else "results/") + str(p.relative_to(root))
        paths[key]=hashlib.sha256(p.read_bytes()).hexdigest()
        return p
    def canonical(p):
        return nib.as_closest_canonical(nib.load(source(p)))
    anat = canonical(archive/"independent_anatomical_references/01_t1brain_in_native.nii.gz")
    atlas = canonical(archive/"spatial/sub-01/parcels.nii.gz")
    assert np.allclose(atlas.affine,anat.affine)
    labels=np.asarray(atlas.dataobj); img=np.asarray(anat.dataobj)
    k=np.count_nonzero(labels,axis=(0,1)).argmax()
    B = img[:,:,k].T
    R = labels[:,:,k].T
    xx=np.flatnonzero((B>0.04*B.max()).any(axis=0))
    yy=np.flatnonzero((B>0.04*B.max()).any(axis=1))
    B=B[yy.min():yy.max()+1,xx.min():xx.max()+1]
    R=R[yy.min():yy.max()+1,xx.min():xx.max()+1]
    y,ids,regions = clean(source(archive/"regional/sub-01/retmapclw.npz"))
    selected=np.array([12,516])
    index=np.array([np.flatnonzero(ids==n).item() for n in selected])
    assert np.all(np.isin(selected,R))
    pat=y.reshape(5,16,162).mean(axis=0).T
    group=[]; bars=[]
    for d in ["retmapclw","retmapccw"]:
        dist=np.loadtxt(source(results/"replication10"/(d+"_group_distances.csv")),delimiter=",")
        h=ripser(dist,distance_matrix=True,coeff=2,maxdim=1)['dgms'][1]
        assert h.shape==(1,2)
        group.append(dist);bars.append(h[0])
    summary=pd.read_csv(source(results/"replication10/summary.csv"))
    hobs=summary[(summary.subject=="group") & (summary.metric=="fullrun_scaled_h1")].set_index("direction")
    for b,d in zip(bars,["retmapclw","retmapccw"]):
        assert np.isclose(np.diff(b).item(),hobs.loc[d,"observed"],atol=1e-6)
    model=np.load(source(results/"source_models/retmapclw.npz"))
    co=model["coordinates"]; templates=model["templates"]
    z, ids2, _=clean(source(archive/"regional/sub-02/retmapccw.npz"))
    assert np.array_equal(ids,ids2) and model['mask'].all()
    unit=z[0]/np.linalg.norm(z[0]); ds=np.linalg.norm(templates-unit,axis=1)
    nearest=np.argsort(ds)[:3]
    physical=-np.deg2rad(11.25 + 22.5*np.arange(16))
    est=np.array([np.angle(np.sum(np.exp(1j*a[nearest])/ds[nearest])) for a in [co,physical]])
    predictions=pd.read_csv(source(results/"quadrants5to10/predictions.csv.gz"), dtype={"subject":str})
    check=predictions[(predictions.subject=="02") & (predictions.source=="retmapclw") & (predictions.frame==0)].set_index("model")
    assert np.allclose(est,check.loc[["H1_coordinate","ROI_template"],"pred_rad"])
    stored=dict(anatomy=B.astype("float32"), parcels=R.astype("int16"), selected=selected,
                roi_names=regions[index], roi_rows=index, traces=y[:,index], centroids=pat,
                distances=np.stack(group), bars=np.stack(bars), angles=co, template_angles=physical,
                nearest=nearest, estimates=est, target=check.target_rad.iloc[0])
    np.savez_compressed(out/"workflow_data.npz",**stored)
    (out/"provenance.json").write_text(json.dumps(dict(source_sha256=paths,axial_index_RAS=int(k),
            orientation="Anatomical left on image left. Native functional space, canonical axial plane.",
            discovery_example="sub-01 clockwise", test_example="sub-02 counterclockwise, first retained frame",
            highlighted_atlas_ids=selected.tolist(), template_index_zero_based=nearest.tolist(),
            estimated_degrees=(np.rad2deg(est)%360).tolist()),indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path,help="Mobile drive visual/replication15")
    p.add_argument("results",type=Path,help="Project visual/replication15/results/unified")
    args=p.parse_args();main(args.archive.resolve(),args.results.resolve(),HERE)
