"""Select one global circular blending weight in discovery, then evaluate archived frames."""
import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CW, CCW = "retmapclw", "retmapccw"
RAD = {"original_template": "physical_rad", "tda_selected": "h1_rad",
       "matched_ablation": "ablation_rad"}
CONTRASTS = ("physical", "fusion_ablation_same", "fusion_ablation_tuned")


def digest(path):
    data = gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")
    with data:
        return hashlib.sha256(data.read()).hexdigest()


def quadrant(angle):
    return np.floor((np.degrees(angle) % 360) / 90).astype(int) % 4


def blend(anchor, branch, weight):
    if weight == 0:
        return anchor.copy()
    if weight == 1:
        return branch.copy()
    resultant = (1-weight)*np.exp(1j*anchor) + weight*np.exp(1j*branch)
    return np.where(abs(resultant) < 1e-12, anchor, np.angle(resultant))


def abs_error(estimate, actual):
    return np.degrees(np.abs(np.angle(np.exp(1j*(estimate-actual)))))


def discovery(out):
    frame = pd.read_csv(out/"discovery_predictions.csv.gz", dtype={"subject":str})
    assert len(frame)==800 and frame.subject.nunique()==5
    assert not frame.duplicated(["subject","target","frame"]).any()
    assert frame.groupby(["subject","target"]).size().eq(80).all()
    for col,expected in (("physical_rad",662),("h1_rad",667),("ablation_rad",663)):
        assert (quadrant(frame[col])==quadrant(frame.target_rad)).sum()==expected
    return frame


def pick_weights(out):
    frame=discovery(out)
    grid=[]
    actual=frame.target_rad.to_numpy()
    for branch in ("h1", "ablation"):
        for step in range(11):
            w=step/10
            pred=blend(frame.physical_rad.to_numpy(), frame[branch+"_rad"].to_numpy(), w)
            grid.append(dict(branch=branch,weight=w,hits=int((quadrant(pred)==quadrant(actual)).sum()),
                             mae_deg=float(abs_error(pred,actual).mean())))
    scores=pd.DataFrame(grid)
    sorted_grid=scores.sort_values(["hits","mae_deg","weight"],ascending=[False,True,True])
    chosen=sorted_grid.groupby("branch",sort=False).first()
    lock=dict(weight_h1=float(chosen.loc["h1","weight"]),weight_plain=float(chosen.loc["ablation","weight"]),
              score_order=["most correct quadrants","lowest circular MAE","lowest branch weight"],
              weights=[s/10 for s in range(11)],
              discovery_uncompressed_sha256=digest(out/"discovery_predictions.csv.gz"),
              protocol_sha256=digest(HERE/"protocol.md"),implementation_sha256=digest(Path(__file__)),
              subjects=sorted(frame.subject.unique().tolist()),frames=len(frame))
    saved=out/"lock.json"
    if saved.is_file() and json.loads(saved.read_text())!=lock:
        raise ValueError("An existing lock differs from this development run. Use a new output directory.")
    saved.write_text(json.dumps(lock,indent=2,ensure_ascii=False)+"\n")
    scores.to_csv(out/"discovery_weights.csv",index=False)
    print(json.dumps(lock,ensure_ascii=False))


def load_test(path,external):
    frames=pd.read_csv(path,dtype={"subject":str,"session":str},float_precision="round_trip")
    frames=frames[frames.model.isin(RAD)].copy()
    keys=["subject","target","frame"]+(["session"] if external else [])
    assert np.all(frames.source!=frames.target)
    angle="target_deg" if external else "target_rad"
    assert set(frames.target)=={CW,CCW}
    assert frames.groupby(keys)[angle].nunique().eq(1).all()
    by_model=frames.pivot(index=keys,columns="model",values="pred_rad").rename(columns=RAD)
    assert by_model.notna().all().all()
    meta=frames.drop_duplicates(keys).set_index(keys)[[angle]]
    data=by_model.join(meta).reset_index()
    if external:
        data["true_q"]=np.floor((data.target_deg%360)/90).astype(int)%4
        data["target_rad"]=np.radians(data.target_deg)
    else:
        data["true_q"]=quadrant(data.target_rad)
    assert np.isfinite(data[[*RAD.values(),"target_rad"]].to_numpy()).all()
    assert (len(data),data.subject.nunique())==((3696,4) if external else (1600,10))
    return data


def all_models(data,lock):
    p,h,a=(data[col].to_numpy() for col in ("physical_rad","h1_rad","ablation_rad"))
    wh,wa=lock["weight_h1"],lock["weight_plain"]
    return dict(physical=p,h1=h,ablation=a,fusion_h1=blend(p,h,wh),
                fusion_ablation_same=blend(p,a,wh),fusion_ablation_tuned=blend(p,a,wa),
                fusion_equal_h1=blend(p,h,.5),fusion_equal_ablation=blend(p,a,.5))


def subject_scores(frames,external):
    groups=frames.groupby(["cohort","target","subject","model"],sort=True)
    table=groups.agg(hits=("hit","sum"),frames=("hit","size"),mae_deg=("error_deg","mean"))
    strata=["cohort","target","subject","model","true_q"]
    assert frames.groupby(strata[:-1]).true_q.nunique().eq(4).all()
    if external:
        table["metric"]=frames.groupby(strata).hit.mean().groupby(level=[0,1,2,3]).mean()
    else:
        table["metric"]=table.hits/table.frames
    return table.reset_index()


def holm(raw):
    p=np.asarray(raw)
    order=np.argsort(p)
    result=np.empty_like(p)
    result[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return result


def run_evaluation(out,study_path,external_path):
    lock=json.loads((out/"lock.json").read_text())
    assert lock["discovery_uncompressed_sha256"]==digest(out/"discovery_predictions.csv.gz")
    assert lock["implementation_sha256"]==digest(Path(__file__)) and lock["protocol_sha256"]==digest(HERE/"protocol.md")
    dev=discovery(out)
    dev["true_q"]=quadrant(dev.target_rad)
    subjects=[]
    changes=[]
    predictions=[]
    for cohort,data in (("discovery5",dev),("studyforrest10",load_test(study_path,False)),
                        ("cneuromod4",load_test(external_path,True))):
        if cohort=="studyforrest10":
            assert not set(data.subject)&set(dev.subject)
        data=data.copy()
        keys=["subject","target","frame"]+(["session"] if "session" in data else [])
        all_hits={}
        for model,pred in all_models(data,lock).items():
            result=data[keys+["target_rad","true_q"]].copy()
            result["cohort"]=cohort
            result["model"]=model
            result["pred_rad"]=pred
            result["pred_q"]=quadrant(pred)
            result["hit"]=result.true_q==result.pred_q
            result["error_deg"]=abs_error(pred,data.target_rad)
            all_hits[model]=result.hit.to_numpy()
            predictions.append(result)
            scopes=pd.concat([result,result.assign(target="both")],ignore_index=True)
            subjects.append(subject_scores(scopes,cohort=="cneuromod4"))
        for model in (*CONTRASTS,"h1"):
            after,before=all_hits["fusion_h1"],all_hits[model]
            for target in ("both",CW,CCW):
                mask=np.ones(len(data),bool) if target=="both" else (data.target==target).to_numpy()
                changes.append(dict(cohort=cohort,target=target,comparator=model,
                                    corrected=int(np.sum(mask&after&~before)),introduced=int(np.sum(mask&~after&before))))
    people=pd.concat(subjects,ignore_index=True)
    table=people.groupby(["cohort","target","model"]).agg(
        hits=("hits","sum"),frames=("frames","sum"),metric=("metric","mean"),mae_deg=("mae_deg","mean")).reset_index()
    table["raw_acc"]=table.hits/table.frames
    changes=pd.DataFrame(changes)
    changes["net_frames"]=changes.corrected-changes.introduced
    contrasts=[]
    rng=np.random.default_rng(20261202)
    for cohort in ("studyforrest10","cneuromod4"):
        relevant=people[(people.cohort==cohort)&(people.target=="both")]
        matrix=relevant.pivot(index="subject",columns="model",values="metric")
        n=len(matrix)
        signs=np.array(list(itertools.product((-1,1),repeat=n)))
        draws=rng.integers(0,n,size=(20_000,n))
        for comp in CONTRASTS:
            diff=(matrix.fusion_h1-matrix[comp]).to_numpy()
            mean=diff.mean()
            low,high=np.quantile(diff[draws].mean(axis=1),[.025,.975])
            contrasts.append(dict(cohort=cohort,comparator=comp,n_people=n,delta_pp=100*mean,
                                  ci_low_pp=100*low,ci_high_pp=100*high,
                                  improved=int(sum(diff>1e-12)),tied=int(sum(abs(diff)<=1e-12)),
                                  declined=int(sum(diff< -1e-12)),
                                  p_one_sided=float(((signs@diff/n)>=mean-1e-12).mean())))
    comparisons=pd.DataFrame(contrasts)
    comparisons["p_holm_six"]=holm(comparisons.p_one_sided)
    pd.concat(predictions,ignore_index=True).to_csv(out/"frame_predictions.csv.gz",index=False)
    for name,df in (("subjects",people),("scores",table),("error_changes",changes),("paired",comparisons)):
        df.to_csv(out/(name+".csv"),index=False)
    manifest={"studyforrest10_uncompressed_sha256":digest(study_path),
              "cneuromod4_uncompressed_sha256":digest(external_path),"lock_sha256":digest(out/"lock.json")}
    (out/"test_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(table[table.target.eq("both")].to_string(index=False))
    print(comparisons.to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["select","evaluate"])
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--study-path",type=Path,default=HERE.parent/"decoder_round2/results/predictions.csv.gz")
    parser.add_argument("--external-path",type=Path,default=HERE.parents[1]/"cneuromod_retinotopy_external/results/external_predictions.csv.gz")
    args=parser.parse_args()
    if args.stage=="select":
        pick_weights(args.out)
    else:
        run_evaluation(args.out,args.study_path,args.external_path)
