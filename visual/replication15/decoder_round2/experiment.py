"""Develop on the original five, freeze the selected models, then transfer once."""
import argparse
import hashlib
import itertools
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"decoder_improvement"
sys.path.insert(0, str(HERE.parent))
import inference15 as base
from decoder_improvement import curve, weighted
import landmarks
import multiring
import topoweight

FAMILIES = {"curve":curve, "landmarks":landmarks, "multiring":multiring, "topoweight":topoweight}
OFFSETS = (-22.5, -11.25, 0.0, 11.25, 22.5)
CONFIG = [(name, p) for name, module in FAMILIES.items() for p in
          ([{"harmonics":h,"noise_shrinkage":0.5} for h in (2,3)] if name=="curve" else module.candidates())]
IDS = [name+":"+json.dumps(params,sort_keys=True,separators=(",",":")) for name,params in CONFIG]
FIVE = tuple(base.DISCOVERY)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def code_hashes():
    paths = [HERE/"protocol.md", Path(__file__), HERE/"verify.py", Path(weighted.__file__),
             Path(base.__file__), Path(base.quad.__file__), Path(base.ring.__file__), PREVIOUS/"audit.py",
             *(Path(mod.__file__) for mod in FAMILIES.values())]
    return {p.name:digest(p) for p in paths}


def read_scans(roi, people):
    scans={(s,d):base.from_regional(roi,s,d) for s in people for d in base.DIRECTIONS}
    if len({item.labels for item in scans.values()})!=1:
        raise ValueError("Regional labels do not match")
    return scans


def fit(scans,train,direction,j,tda):
    family,params=CONFIG[j]
    source={(s,direction):scans[s,direction] for s in train}
    return FAMILIES[family].fit(source,train,direction,params,tda)


def h1_status(m):
    for flag in ("h1_active","h1_used","h1_group","usable"):
        if flag in m:
            return bool(m[flag])
    raise ValueError("Missing topology status")


def discovery_arrays(scans, out):
    folds, arrays, flags = [], [], []
    for size in (4,3):
        for train in itertools.combinations(FIVE,size):
            testing=sorted(set(FIVE)-set(train))
            for src,tgt in (base.DIRECTIONS,base.DIRECTIONS[::-1]):
                cube=np.empty((len(testing),2,len(CONFIG),80))
                for j,(family,params) in enumerate(CONFIG):
                    for tda in (False,True):
                        model=fit(scans,train,src,j,tda)
                        if tda:
                            flags.append(dict(train="|".join(train),source=src,config=IDS[j],h1_active=h1_status(model)))
                        for i,s in enumerate(testing):
                            angle=FAMILIES[family].predict(model,scans[s,tgt])
                            if angle.shape!=(80,) or not np.isfinite(angle).all():
                                raise ValueError("Each scan needs 80 finite single-frame predictions")
                            cube[i,int(tda),j] = angle
                arrays.extend(cube)
                folds.extend(dict(train="|".join(train),subject=s,target=tgt) for s in testing)
    folds=pd.DataFrame(folds)
    values=np.stack(arrays)
    folds.to_csv(out/"discovery_fold_index.csv",index=False)
    pd.DataFrame(flags).to_csv(out/"discovery_h1_status.csv",index=False)
    np.savez_compressed(out/"discovery_predictions.npz",angles=values,configs=np.asarray(IDS))
    return folds,values


def truth_for(target):
    return np.tile(base.quad.phase_radians(target),5)


def evaluate(angles,truth):
    hits=(base.quad.quadrant(angles)==base.quad.quadrant(truth)).sum()
    mae=np.rad2deg(np.abs(np.angle(np.exp(1j*(angles-truth))))).mean()
    return int(hits),float(mae)


def combine(angles, members):
    # Shape scans x configurations x 80 frames.
    if len(members)==1:
        return angles[:,members[0],:]
    return np.angle(np.exp(1j*angles[:,members,:]).mean(axis=1))


def corrected(angles,directions,offset):
    sign=np.where(np.asarray(directions)=="retmapclw",1.,-1.)
    return angles + np.deg2rad(offset)*sign[:,None]


def select(folds,values,subset,tda):
    present=folds.loc[subset]
    cube=values[subset,int(tda)]
    directions=present.target.to_numpy()
    truth=np.stack([truth_for(d) for d in directions])
    family_best=[]
    raw=[]
    for family in FAMILIES:
        ranks=[]
        for j,(name,_) in enumerate(CONFIG):
            if name!=family:
                continue
            n,mae=evaluate(cube[:,j],truth)
            ranks.append((-n,mae,IDS[j],j))
            raw.append(dict(tda=tda,config=IDS[j],hits=n,frames=truth.size,mae=mae))
        family_best.append(min(ranks)[3])
    patterns=[(CONFIG[j][0],[j]) for j in family_best]+[("ensemble",family_best)]
    ranking=[]
    for name,members in patterns:
        angle=combine(cube,members)
        for offset in OFFSETS:
            n,mae=evaluate(corrected(angle,directions,offset),truth)
            ranking.append(dict(tda=tda,method=name,components="|".join(IDS[j] for j in members),
                                offset=offset,hits=n,frames=truth.size,mae=mae))
    def order(row):
        return (-row["hits"],row["mae"],abs(row["offset"]),row["method"],row["components"],row["offset"])
    best=min(ranking,key=order)
    return dict(members=[IDS.index(x) for x in best["components"].split("|")],
                offset=best["offset"],tda=tda),raw,ranking


def select_roles(folds,values,subset):
    a,ar,am=select(folds,values,subset,True)
    b,br,bm=select(folds,values,subset,False)
    idx=lambda h:CONFIG.index(("curve",{"harmonics":h,"noise_shrinkage":0.5}))
    roles={"tda_selected":a,"ordinary_selected":b,"matched_ablation":dict(a,tda=False),
           "original_tda":dict(members=[idx(3)],offset=0.,tda=True),
           "original_template":dict(members=[idx(2)],offset=0.,tda=False)}
    return roles,ar+br,am+bm


def develop(roi,out):
    if (out/"lock.json").exists():
        raise FileExistsError("Use a fresh directory for model selection")
    out.mkdir(parents=True,exist_ok=True)
    scans=read_scans(roi,FIVE)
    folds,values=discovery_arrays(scans,out)
    outer=folds.train.str.split("|",regex=False).str.len().eq(4)
    nested=[]
    for s in FIVE:
        inner=(~outer)&folds.subject.ne(s)&folds.train.map(lambda x:s not in x.split("|"))
        assert inner.sum()==8
        roles,_,_=select_roles(folds,values,inner)
        target=outer&folds.subject.eq(s)
        directions=folds.loc[target,"target"]
        truth=np.stack([truth_for(d) for d in directions])
        for role,r in roles.items():
            angle=combine(values[target,int(r["tda"])],r["members"])
            n,e=evaluate(corrected(angle,directions,r["offset"]),truth)
            nested.append(dict(subject=s,role=role,configs="|".join(IDS[j] for j in r["members"]),
                               offset=r["offset"],hits=n,frames=160,mae=e))
    pd.DataFrame(nested).to_csv(out/"discovery_nested.csv",index=False)
    roles,raw,options=select_roles(folds,values,outer)
    pd.DataFrame(raw).to_csv(out/"discovery_source_grid.csv",index=False)
    pd.DataFrame(options).to_csv(out/"discovery_final_grid.csv",index=False)
    fitted={}
    for role,r in roles.items():
        for src in base.DIRECTIONS:
            for j in r["members"]:
                key=f"{int(r['tda'])}_{j}_{src}"
                if key in fitted:
                    continue
                m=fit(scans,FIVE,src,j,r["tda"])
                if any(np.asarray(v).dtype.hasobject for v in m.values()):
                    raise TypeError("Nonportable model state")
                p=out/(key+".npz")
                np.savez_compressed(p,**m)
                fitted[key]=dict(file=p.name,sha256=digest(p),h1_active=h1_status(m) if r["tda"] else False)
    lock=dict(time=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),train=FIVE,configs=CONFIG,roles=roles,
              fitted=fitted,codes=code_hashes(),label_order=next(iter(scans.values())).labels,
              discovery_inputs={f"{s}_{d}":v.digest for (s,d),v in scans.items()},
              development_files={p.name:digest(p) for p in out.glob("discovery*")},
              python=platform.python_version())
    f=out/"lock.json"
    f.write_text(json.dumps(lock,indent=2,ensure_ascii=False)+"\n")
    for k,r in roles.items():
        print(k,"offset",r["offset"],[IDS[j] for j in r["members"]])
    print("Frozen SHA256",digest(f))


def test(roi,out):
    p=out/"lock.json"
    lock=json.loads(p.read_text())
    if (lock["codes"]!=code_hashes() or list(FIVE)!=lock["train"] or
            json.dumps(lock["configs"],sort_keys=True)!=json.dumps(CONFIG,sort_keys=True)):
        raise ValueError("Frozen code, participants, or model grid differs")
    for f,h in lock["development_files"].items():
        if digest(out/f)!=h:
            raise ValueError("Frozen development results differ")
    models={}
    for key,record in lock["fitted"].items():
        f=out/record["file"]
        if digest(f)!=record["sha256"]:
            raise ValueError("Frozen numerical model differs")
        with np.load(f,allow_pickle=False) as packed:
            models[key]=dict(packed)
    scans=read_scans(roi,base.TEST)
    if list(next(iter(scans.values())).labels)!=lock["label_order"]:
        raise ValueError("Target features do not match the source atlas")
    rows=[]
    for s in base.TEST:
        for src,tgt in (base.DIRECTIONS,base.DIRECTIONS[::-1]):
            truth=truth_for(tgt)
            for role,r in lock["roles"].items():
                angles=[]
                for j in r["members"]:
                    m=models[f"{int(r['tda'])}_{j}_{src}"]
                    angles.append(FAMILIES[CONFIG[j][0]].predict(m,scans[s,tgt]))
                signal=combine(np.stack(angles)[None,:,:],list(range(len(angles))))
                result=corrected(signal,[tgt],r["offset"])[0]
                if result.shape!=(80,) or not np.isfinite(result).all():
                    raise ValueError("Missing output frames")
                rows.extend(dict(subject=s,source=src,target=tgt,frame=i,model=role,
                                 target_rad=truth[i],pred_rad=a) for i,a in enumerate(result))
    saved=out/"predictions.csv.gz"
    pd.DataFrame(rows).to_csv(saved,index=False,compression={"method":"gzip","mtime":0})
    manifest=dict(locked=digest(p),predictions=digest(saved),
                  input_hashes={f"{s}_{d}":v.digest for (s,d),v in scans.items()})
    (out/"test_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Test output",len(rows),digest(saved))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("develop","test"))
    ap.add_argument("regional",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    (develop if args.stage=="develop" else test)(args.regional,args.output)
