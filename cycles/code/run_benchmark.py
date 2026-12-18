"""Train only on StudyForrest discovery participants and transfer each direction to the opposite rotation."""
import argparse
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
VISUAL = HERE.parents[1] / "visual"
sys.path.insert(0, str(VISUAL / "replication15"))
sys.path.insert(0, str(VISUAL / "cneuromod_retinotopy_external"))
sys.path.insert(0, str(HERE/"vendor"/"replication15"))
sys.path.insert(0, str(HERE/"vendor"/"cneuromod"))
import inference15 as sf
from qc_input import list_runs, read_visual
from coordinates import predict_coordinates
from regression import predict_regression, tune_logistic, RIDGE_PENALTY

DIRECTIONS = sf.DIRECTIONS
MODELS = ("h1","pca","physical","ridge","logistic")


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sf(visual, group, people):
    expected = pd.read_csv(HERE/"reference"/(group+"_inputs.csv"), dtype={"subject":str}).set_index(["subject","direction"])
    scans = {}
    for s in people:
        for d in DIRECTIONS:
            scan = sf.from_regional(visual/"replication15"/"regional",s,d)
            assert scan.digest == expected.loc[(s,d),"source_sha256"]
            scans[s,d] = scan
    assert len({scan.labels for scan in scans.values()})==1
    return scans


def source_cycles(scans, train, d):
    mask = np.logical_and.reduce([scans[s,d].valid for s in train])
    return mask, np.stack([sf.centered_for_decoder(scans[s,d],mask).reshape(5,16,-1) for s in train])


def discovery_folds(scans):
    for hold in sf.DISCOVERY:
        train = [s for s in sf.DISCOVERY if s!=hold]
        for source,target in (DIRECTIONS, DIRECTIONS[::-1]):
            mask, cycles = source_cycles(scans,train,source)
            x = sf.centered_for_decoder(scans[hold,target],mask)
            yield cycles, sf.quad.phase_radians(source), x, np.tile(sf.quad.quadrant(sf.quad.phase_radians(target)),5)


def original_external_runs(visual, expected_labels):
    root = visual/"cneuromod_retinotopy_external"
    lock = HERE/"reference/external_lock.json"
    if not lock.is_file():
        lock = VISUAL/"cneuromod_retinotopy_external/results/external_lock.json"
    locked = json.loads(lock.read_text())
    lookup = root/"inputs/cneuro_atlas_qc_1000.tsv"
    assert digest(lookup) == locked["order"] and digest(root/"clock.csv") == locked["clock"]
    for name,checksum in locked["inputs"].items():
        assert digest(root/name)==checksum,name
    clock = pd.read_csv(root/"clock.csv",dtype={"subject":str})
    assert len(clock)==3696 and not clock.duplicated(["subject","session","frame"]).any()
    grouped = clock.groupby(["subject","session"],sort=True)
    assert len(grouped)==22 and set(clock.subject)==set(locked["people"])
    for (subject,session), block in grouped:
        h5, = (root/"inputs").glob(f"sub-{subject}*timeseries.h5")
        dseg, = (root/"inputs").glob(f"sub-{subject}*dseg.nii.gz")
        key, = [key for key in list_runs(h5) if f"ses-{session:03d}/" in key and "task-wedge" in key]
        matrix,labels,valid = read_visual(h5,key,dseg,lookup)
        assert tuple(labels)==expected_labels and matrix.shape==(202,162)
        scan=sf.Scan(matrix,valid,tuple(labels),np.nan,np.nan,key,"")
        for target, group in block.groupby("direction"):
            yield subject,session,target,scan,group.frame.to_numpy(int),group.physical_deg.to_numpy(float)


def external_runs(visual, expected_labels):
    """Read the exact 162-column slices in this distribution."""
    root = visual/"cneuromod_retinotopy_external"
    lock = HERE/"reference/external_lock.json"
    if not lock.is_file():
        lock = VISUAL/"cneuromod_retinotopy_external/results/external_lock.json"
    locked = json.loads(lock.read_text())
    assert digest(root/"clock.csv") == locked["clock"]
    clock = pd.read_csv(root/"clock.csv",dtype={"subject":str})
    assert len(clock)==3696 and not clock.duplicated(["subject","session","frame"]).any()
    assert set(clock.subject)==set(locked["people"])
    for (sub,ses), block in clock.groupby(["subject","session"],sort=True):
        with np.load(root/"regional"/f"{sub}_{ses:03d}.npz",allow_pickle=False) as a:
            assert tuple(a["labels"])==expected_labels and a["x"].shape==(202,162)
            scan=sf.Scan(a["x"],a["valid"],expected_labels,np.nan,np.nan,str(a["key"]),"")
        for target,g in block.groupby("direction"):
            yield sub,ses,target,scan,g.frame.to_numpy(int),g.physical_deg.to_numpy(float)


def evaluate(visual,out):
    out.mkdir(exist_ok=True, parents=True)
    train = load_sf(visual,"discovery",sf.DISCOVERY)
    c,tuning = tune_logistic(discovery_folds(train))
    pd.DataFrame(tuning).to_csv(out/"tuning.csv",index=False)
    config = dict(logistic_c=c,ridge_penalty=RIDGE_PENALTY,training_subjects=list(sf.DISCOVERY),
                  test_subjects=list(sf.TEST),external_subjects=["01","02","03","05"],
                  logistic_grid=[0.1,1.0,10.0],source_directions=list(DIRECTIONS),
                  protocol_sha256=digest(HERE.parent/"protocol.md"),
                  versions={n:version(n) for n in ("numpy","scipy","pandas","scikit-learn","ripser","nibabel","h5py")})
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    test = load_sf(visual,"test",sf.TEST)
    subsets = [(k,idx) for k in (2,3,5) for idx in combinations(range(5),k)]
    pd.DataFrame([dict(subset_id=i,n_cycles=k,cycles="-".join(str(j+1) for j in idx))
                  for i,(k,idx) in enumerate(subsets)]).to_csv(out/"subsets.csv",index=False)
    ext = list(external_runs(visual,next(iter(train.values())).labels))
    metadata, diagnostics = [], []
    predictions = {m:[] for m in MODELS}
    for source,target in (DIRECTIONS, DIRECTIONS[::-1]):
        mask, all_cycles = source_cycles(train,sf.DISCOVERY,source)
        xs = []
        source_phi = sf.quad.phase_radians(source)
        def append(cohort,sub,ses,frames,truth,x):
            assert np.isfinite(x).all() and len(x)==len(frames)==len(truth)
            xs.append(x)
            metadata.extend(dict(cohort=cohort,subject=sub,session=ses,frame=int(i),target=target,source=source,
                                 truth_deg=float(angle%360),truth_quadrant=int(np.floor((angle%360)/90))%4)
                            for i,angle in zip(frames,truth))
        for s in sf.TEST:
            assert train[sf.DISCOVERY[0],source].labels==test[s,target].labels
            append("StudyForrest",s,1,np.arange(80),np.tile(np.rad2deg(sf.quad.phase_radians(target)),5),
                   sf.centered_for_decoder(test[s,target],mask))
        for s,session,d,scan,frames,truth in ext:
            if d==target:
                append("CNeuroMod",s,session,frames,truth,sf.centered_for_decoder(scan,mask)[frames])
        x = np.concatenate(xs)
        arrays = {m:[] for m in MODELS}
        for i,(k,idx) in enumerate(subsets):
            cycles=all_cycles[:,idx,:,:]
            pred,info = predict_coordinates(cycles,source_phi,x)
            pred.update(predict_regression(cycles,source_phi,x,c))
            diagnostics.append(dict(subset_id=i,n_cycles=k,source=source,n_features=int(mask.sum()),**info))
            for m in MODELS:
                y=pred[m]
                assert y.shape==(len(x),) and np.isfinite(y).all()
                if m=="logistic":
                    assert np.isin(y,[0,1,2,3]).all()
                    y=y.astype(np.uint8)
                arrays[m].append(y)
        for m in MODELS:
            predictions[m].append(np.stack(arrays[m]))
        print(f"Finished {source}, {len(subsets)} training subsets, {len(x)} scored frames.",flush=True)
    df=pd.DataFrame(metadata)
    df.index.name="frame_id"
    df.to_csv(out/"frame_index.csv.gz",compression={"method":"gzip","mtime":0})
    assert not df.duplicated(["cohort","subject","session","target","frame"]).any()
    np.savez_compressed(out/"predictions.npz",**{m:np.concatenate(vals,axis=1) for m,vals in predictions.items()})
    pd.DataFrame(diagnostics).to_csv(out/"fit_status.csv",index=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--visual",type=Path,required=True,help="Study input directory (visual)")
    ap.add_argument("--results",type=Path,default=HERE.parent/"results")
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        evaluate(args.visual,args.results)
