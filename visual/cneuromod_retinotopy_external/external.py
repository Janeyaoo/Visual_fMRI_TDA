"""Transfer the StudyForrest model with locked angles and individually verified atlas columns."""
import argparse
import hashlib
import itertools
import json
from datetime import datetime
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROUND=HERE.parent/"replication15"/"decoder_round2"
sys.path.insert(0,str(ROUND))
import experiment as exp
from qc_input import list_runs, read_visual

SUBJECTS=("01","02","03","05")
LOCK="b3e48e48f883eb70c8008768d6c73272cf3b39aac71c03ee7b26e5994c4a84ee"
ROLES=("tda_selected","original_template","matched_ablation","ordinary_selected","original_tda")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique(files):
    paths=list(files)
    if len(paths)!=1:
        raise ValueError(f"Expected one file, found {paths}")
    return paths[0]


def check_clock(clock_file):
    frame=pd.read_csv(clock_file,dtype={"subject":str})
    frame["session"]=frame.session.astype(int)
    if set(frame.subject)!=set(SUBJECTS) or set(frame.direction)!=set(exp.base.DIRECTIONS):
        raise ValueError("Unexpected participants or directions")
    if frame.duplicated(["subject","session","frame"]).any() or frame[["subject","session","frame","physical_deg"]].isna().any().any():
        raise ValueError("Missing or duplicate scored volume")
    if not np.isfinite(frame.physical_deg).all() or not (frame.frame.astype(int)==frame.frame).all():
        raise ValueError("Invalid volume index or phase")
    runs=frame.groupby(["subject","session"]).direction.nunique()
    expected={(s,i) for s in SUBJECTS for i in range(1,7)}-{("03",1),("02",4)}
    if set(runs.index)!=expected or not runs.eq(2).all():
        raise ValueError("Expected 22 wedge runs with verified logs in both directions")
    return frame


def get_data_files(root,s):
    h5=unique(f for f in root.rglob(f"sub-{s}*.h5") if not f.name.startswith("._"))
    dseg=unique(f for f in root.rglob(f"sub-{s}*dseg.nii.gz") if not f.name.startswith("._"))
    return h5,dseg


def source_hashes():
    return {p.name:sha(p) for p in [Path(__file__),HERE/"protocol.md",HERE/"qc_input.py",HERE/"clock.py"]}


def freeze(args):
    args.out.mkdir(parents=True,exist_ok=True)
    target=args.out/"external_lock.json"
    if target.exists():
        raise FileExistsError(target)
    clock=check_clock(args.clock)
    if sha(args.models/"lock.json")!=LOCK:
        raise ValueError("StudyForrest model lock differs")
    source=json.loads((args.models/"lock.json").read_text())
    if source["codes"]!=exp.code_hashes():
        raise ValueError("StudyForrest model code differs from frozen versions")
    inputs={}
    for s in SUBJECTS:
        for path in get_data_files(args.data,s):
            inputs[str(path.relative_to(args.data))]=sha(path)
    lock=dict(time=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),studyforrest_lock=LOCK,
              code=source_hashes(),clock=sha(args.clock),order=sha(args.order),inputs=inputs,
              runs=22,people=list(SUBJECTS),eligible_frames=len(clock))
    target.write_text(json.dumps(lock,ensure_ascii=False,indent=2)+"\n")
    print("External freeze",sha(target),"eligible frames",len(clock))


def predict(args):
    lock=json.loads((args.out/"external_lock.json").read_text())
    if (lock["code"]!=source_hashes() or sha(args.clock)!=lock["clock"] or sha(args.order)!=lock["order"]
            or sha(args.models/"lock.json")!=LOCK):
        raise ValueError("External data adapter, stimulus clock, or original model changed")
    for name,checksum in lock["inputs"].items():
        if sha(args.data/name)!=checksum:
            raise ValueError(name)
    orig=json.loads((args.models/"lock.json").read_text())
    if orig["codes"]!=exp.code_hashes():
        raise ValueError("StudyForrest classifier implementation changed")
    states={}
    for key,record in orig["fitted"].items():
        path=args.models/record["file"]
        if sha(path)!=record["sha256"]:
            raise ValueError(path)
        with np.load(path,allow_pickle=False) as items:
            states[key]=dict(items)
    clock=check_clock(args.clock)
    rows=[]
    for (s,session),group in clock.groupby(["subject","session"],sort=True):
        h5,dseg=get_data_files(args.data,s)
        run=unique(k for k in list_runs(h5) if f"ses-{session:03d}/" in k and "task-wedge" in k)
        matrix,labels,valid=read_visual(h5,run,dseg,args.order)
        if list(labels)!=orig["label_order"] or matrix.shape!=(202,162) or len(valid)!=162:
            raise ValueError((run,matrix.shape,"unexpected parcel labels or coverage"))
        scan=exp.base.Scan(matrix,np.asarray(valid,dtype=bool),tuple(labels),np.nan,np.nan,run,"")
        for target,g in group.groupby("direction"):
            idx=g.frame.to_numpy(dtype=int)
            if np.any(idx<0) or np.any(idx>=len(matrix)):
                raise ValueError("Clock volume index is outside the timeseries")
            source=next(d for d in exp.base.DIRECTIONS if d!=target)
            for role in ROLES:
                r=orig["roles"][role]
                pred=[]
                for j in r["members"]:
                    key=f"{int(r['tda'])}_{j}_{source}"
                    mod=exp.FAMILIES[exp.CONFIG[j][0]]
                    pred.append(mod.predict(states[key],scan)[idx])
                signal=exp.combine(np.stack(pred)[None,:,:],list(range(len(pred))))
                angles=exp.corrected(signal,[target],r["offset"])[0]
                if not np.isfinite(angles).all():
                    raise ValueError("Invalid model output")
                rows.extend(dict(subject=s,session=session,frame=int(fr),target=target,source=source,
                                 model=role,target_deg=phi,pred_rad=a)
                            for fr,phi,a in zip(idx,g.physical_deg,angles))
    results=pd.DataFrame(rows)
    if len(results)!=len(clock)*len(ROLES):
        raise ValueError("Unequal test frames")
    results.to_csv(args.out/"external_predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    score(results,args.out)


def score(frame,out):
    frame=frame.copy()
    frame["quadrant"]=np.floor((frame.target_deg%360)/90).astype(int)%4
    frame["correct"]=frame.quadrant.eq(exp.base.quad.quadrant(frame.pred_rad))
    frame["error_deg"]=np.abs(np.degrees(np.angle(np.exp(1j*(frame.pred_rad-np.radians(frame.target_deg))))))
    both=pd.concat([frame,frame.assign(target="both")],ignore_index=True)
    axes=["target","subject","model"]
    classes=both.groupby(axes+["quadrant"]).correct.agg(["sum","size","mean"])
    if not classes.groupby(axes).size().eq(4).all():
        raise ValueError("Missing true class")
    people=both.groupby(axes).agg(hits=("correct","sum"),frames=("correct","size"),
                                  accuracy=("correct","mean"),mae=("error_deg","mean"))
    people["ba"]=classes.groupby(axes)["mean"].mean()
    people=people.reset_index()
    overall=people.groupby(["target","model"]).agg(hits=("hits","sum"),frames=("frames","sum"),
                                                  subject_mean_ba=("ba","mean"),subject_mean_mae=("mae","mean"))
    overall["raw_accuracy"]=overall.hits/overall.frames
    comparisons=[]
    signs=np.asarray(list(itertools.product((-1,1),repeat=len(SUBJECTS))))
    for target,g in people.groupby("target"):
        pivot=g.pivot(index="subject",columns="model",values="ba").loc[list(SUBJECTS)]
        for role in ROLES[1:]:
            delta=(pivot.tda_selected-pivot[role]).to_numpy()*100
            permutations=signs@delta
            p_value=float(np.mean(permutations>=delta.sum()-1e-10))
            comparisons.append(dict(target=target,control=role,delta_ba_pp=delta.mean(),
                                    wins=int((delta>1e-10).sum()),ties=int((np.abs(delta)<1e-10).sum()),
                                    p_one_sided=p_value))
    compare=pd.DataFrame(comparisons)
    for target,section in compare.groupby("target"):
        ordered=section.p_one_sided.sort_values()
        compare.loc[ordered.index,"p_holm_within_scope"]=np.minimum(1,np.maximum.accumulate(ordered.to_numpy()*np.arange(len(ordered),0,-1)))
    for df,name in [(overall.reset_index(),"scores"),(people,"subject_scores"),(classes.reset_index(),"quadrant_scores"),(compare,"paired")]:
        df.to_csv(out/f"external_{name}.csv",index=False)
    print(overall.loc["both"].to_string())
    print(compare[compare.target=="both"].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","predict"))
    for k in ("data","order","clock","models","out"):
        parser.add_argument(k,type=Path)
    args=parser.parse_args()
    (freeze if args.stage=="freeze" else predict)(args)
