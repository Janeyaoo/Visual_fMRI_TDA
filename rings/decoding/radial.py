"""Opposite-direction, out-of-participant StudyForrest eccentricity decoding.

Use the primary sign/offset (temporal rank 0 maps to step 1 in expansion and
16 in contraction) without target-data calibration, and a linear, not wrapped,
distance between radii. All predictions are generated before the scorer receives
test labels or frame IDs. Uses the archived nuisance and unit-template functions.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "vendor" / "replication15"))
import inference15 as sf
REG = ("retmapcon","retmapexp")
WEDGE = ("retmapclw","retmapccw")
ARCHIVE = ROOT.parent / "visual/replication15/regional"
UNIT = sf.quad.unit
def checksum(p):
    return sha256(Path(p).read_bytes()).hexdigest()
def hashes():
    return {p.relative_to(ROOT).as_posix():checksum(p) for p in [
        HERE/"radial.py", ROOT/"vendor/replication15/inference15.py",
        ROOT/"vendor/quadrants/decode.py", ROOT/"vendor/retinotopy/analyze.py"]}
def ranks(d):
    if d == "retmapexp": return np.arange(1,17,dtype=float)
    if d == "retmapcon": return np.arange(16,0,-1,dtype=float)
    raise ValueError(d)
def load(people, rings, wedge):
    scans,info={},{};
    for person in people:
        four={d:sf.from_regional(wedge if d in WEDGE else rings,person,d) for d in REG+WEDGE}
        assert len({a.labels for a in four.values()})==1
        valid=np.logical_and.reduce([a.valid for a in four.values()])
        assert valid.sum()>=8
        for d in REG: scans[person,d]=replace(four[d],valid=valid)
        info[person]={d:four[d].digest for d in four}
    assert len({a.labels for a in scans.values()})==1
    return scans,info

def fit(train,scans,source):
    mask=np.logical_and.reduce([scans[p,source].valid for p in train])
    patterns=[sf.centered_for_decoder(scans[p,source],mask).reshape(5,16,-1).mean(axis=0) for p in train]
    template=UNIT(np.mean([UNIT(x) for x in patterns],axis=0))
    assert template.shape==(16,int(mask.sum())) and int(mask.sum())>=8
    return mask,template,ranks(source)
def predict(frames,templates,r):
    # Only measured brain frames and source model are arguments; no frame timing.
    D=cdist(UNIT(frames),templates)
    I=np.argsort(D,axis=1)[:,:3]
    W=1/np.maximum(np.take_along_axis(D,I,axis=1),1e-10)
    pred=np.sum(W*r[I],axis=1)/W.sum(axis=1)
    assert np.isfinite(pred).all() and (pred>=1-1e-12).all() and (pred<=16+1e-12).all()
    return pred,I
def evaluate_one(person,source,target,scan,model):
    mask,T,r=model
    x=sf.centered_for_decoder(scan,mask)
    pred,I=predict(x,T,r)
    truth=np.tile(ranks(target),5)
    assert pred.shape==truth.shape==(80,)
    return pd.DataFrame(dict(subject=person,source=source,target=target,frame=np.arange(5,85),
        cycle=np.repeat(np.arange(1,6),16),phase_step=np.tile(np.arange(1,17),5),
        truth=truth,predicted=pred,midpoint=8.5,absolute_error=np.abs(pred-truth),
        midpoint_error=np.abs(8.5-truth),n_available=int(scan.valid[mask].sum()),
        neighbour_rank_1=r[I[:,0]],neighbour_rank_2=r[I[:,1]],neighbour_rank_3=r[I[:,2]]))
def scores(frames):
    pred=frames.predicted; truth=frames.truth
    return dict(frames=len(frames),mae=frames.absolute_error.mean(),baseline_mae=frames.midpoint_error.mean(),
        improvement_over_midpoint=frames.midpoint_error.mean()-frames.absolute_error.mean(),
        descriptive_spearman=float(spearmanr(pred,truth).statistic) if len(np.unique(pred))>1 else np.nan)
def save(dfs,out,npeople):
    out.mkdir(parents=True,exist_ok=True)
    rows=pd.concat(dfs,ignore_index=True)
    assert len(rows)==160*npeople and rows.subject.nunique()==npeople
    assert not rows.duplicated(["subject","target","frame"]).any()
    rows.to_csv(out/"frame_predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    byperson=[]
    for (p,t),g in rows.groupby(["subject","target"]): byperson.append(dict(subject=p,target=t,**scores(g)))
    for p,g in rows.groupby("subject"): byperson.append(dict(subject=p,target="both",**scores(g)))
    people=pd.DataFrame(byperson); people.to_csv(out/"participant_scores.csv",index=False)
    groups=[]
    for t in (*REG,"both"):
        g=people.loc[people.target==t]
        groups.append(dict(target=t,participants=len(g),frames=int(g.frames.sum()),mean_person_mae=g.mae.mean(),
             baseline_mae=g.baseline_mae.mean(),improvement_over_midpoint=g.improvement_over_midpoint.mean(),
             participants_below_midpoint=int((g.mae<g.baseline_mae).sum())))
    pd.DataFrame(groups).to_csv(out/"summary.csv",index=False)
def run(args):
    fout=args.out/"frozen"
    if args.stage=="train":
        scans,inputs=load(sf.DISCOVERY,args.rings,args.wedge)
        ds=[]
        for hold in sf.DISCOVERY:
            train=[p for p in sf.DISCOVERY if p!=hold]
            for source,target in (REG,REG[::-1]):
                ds.append(evaluate_one(hold,source,target,scans[hold,target],fit(train,scans,source)))
        save(ds,args.out/"discovery5_loo",5)
        fout.mkdir(parents=True,exist_ok=True)
        record=dict(training=list(sf.DISCOVERY),test=list(sf.TEST),input_sha256=inputs,code_sha256=hashes(),
                    labels=list(scans[sf.DISCOVERY[0],REG[0]].labels),models={})
        for source in REG:
            mask,T,r=fit(sf.DISCOVERY,scans,source)
            path=fout/(source+".npz"); np.savez_compressed(path,mask=mask,templates=T,rank=r)
            record["models"][source]=dict(sha256=checksum(path),n_source_regions=int(mask.sum()))
        (fout/"record.json").write_text(json.dumps(record,indent=2)+"\n")
        print("Discovery-only 5-subject models frozen:",json.dumps(record["models"]))
    elif args.stage=="test":
        if args.release is None or not args.release.is_file(): raise RuntimeError("Recorded prior release is required")
        meta=json.loads((fout/"record.json").read_text())
        assert meta["code_sha256"]==hashes() and meta["test"]==list(sf.TEST)
        models={}
        for source in REG:
            path=fout/(source+".npz")
            assert checksum(path)==meta["models"][source]["sha256"]
            with np.load(path,allow_pickle=False) as a:
                models[source]=tuple(a[n].copy() for n in ("mask","templates","rank"))
        scans,inputs=load(sf.TEST,args.rings,args.wedge)
        assert all(list(a.labels)==meta["labels"] for a in scans.values())
        ds=[evaluate_one(p,src,tgt,scans[p,tgt],models[src]) for p in sf.TEST for src,tgt in (REG,REG[::-1])]
        out=args.out/"test10"; save(ds,out,10)
        (out/"run_record.json").write_text(json.dumps(dict(prior_release_sha256=checksum(args.release),
            model_record_sha256=checksum(fout/"record.json"),inputs=inputs),indent=2)+"\n")
        print((out/"summary.csv").read_text())
if __name__=="__main__":
    a=argparse.ArgumentParser(); a.add_argument("stage",choices=("train","test")); a.add_argument("--release",type=Path)
    a.add_argument("--rings",type=Path,default=ROOT/"data/regional"); a.add_argument("--wedge",type=Path,default=ARCHIVE)
    a.add_argument("--out",type=Path,default=HERE/"results"); run(a.parse_args())
