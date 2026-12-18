"""Score the same frames in each subset; use participants as independent units."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("h1","pca","physical","ridge","logistic")
METRICS = ["accuracy_pct","raw_accuracy_pct","mae_deg","quadrant_center_mae_deg"]


def angular_error(deg, truth):
    return np.abs((deg - truth + 180) % 360 - 180)


def score_subsets(out):
    frames=pd.read_csv(out/"frame_index.csv.gz",dtype={"subject":str})
    assert np.array_equal(frames.frame_id,np.arange(len(frames)))
    subsets=pd.read_csv(out/"subsets.csv")
    with np.load(out/"predictions.npz") as archive:
        predictions={m:archive[m] for m in MODELS}
    rows=[]
    for (cohort,sub),g in frames.groupby(["cohort","subject"],sort=True):
        ids=g.frame_id.to_numpy()
        truth=g.truth_deg.to_numpy()
        q=g.truth_quadrant.to_numpy()
        assert set(q)==set(range(4))
        for row in subsets.itertuples():
            for model in MODELS:
                values=predictions[model][row.subset_id,ids]
                if model=="logistic":
                    predicted_q=values.astype(int)
                    mae=np.nan
                else:
                    degrees=np.rad2deg(values)
                    predicted_q=(np.floor((degrees%360)/90).astype(int))%4
                    mae=angular_error(degrees,truth).mean()
                hits=q==predicted_q
                balanced=100*np.mean([hits[q==quadrant].mean() for quadrant in range(4)])
                raw=100*hits.mean()
                rows.append(dict(cohort=cohort,subject=sub,model=model,n_cycles=row.n_cycles,
                                 subset_id=row.subset_id,frames=len(ids),hits=int(hits.sum()),
                                 accuracy_pct=raw if cohort=="StudyForrest" else balanced,
                                 raw_accuracy_pct=raw,mae_deg=mae,
                                 quadrant_center_mae_deg=angular_error(45+90*predicted_q,truth).mean()))
    scores=pd.DataFrame(rows)
    scores.to_csv(out/"subset_subject_scores.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    return scores


def paired_interval(data, draws):
    return np.percentile(data[draws].mean(axis=1),[2.5,97.5])


def sign_test(delta):
    signs=np.array(list(product((-1,1),repeat=len(delta))))
    return float(np.mean(np.abs(signs@delta)>=abs(delta.sum())-1e-10))


def holm(frame):
    valid=frame.p_two_sided.dropna().sort_values()
    adjusted=np.minimum(1,np.maximum.accumulate(valid.to_numpy()*np.arange(len(valid),0,-1)))
    frame["p_holm"]=pd.Series(adjusted,index=valid.index)
    return frame


def summarize(out):
    scores=score_subsets(out)
    grouping=["cohort","n_cycles","model","subject"]
    grouped=scores.groupby(grouping,sort=False)
    people=grouped[METRICS].mean().join(grouped.frames.first()).reset_index()
    people.to_csv(out/"subject_scores.csv",index=False)
    summary=[]
    contrasts=[]
    interactions=[]
    rng=np.random.default_rng(20261202)
    for cohort in ("StudyForrest","CNeuroMod"):
        team=people[people.cohort==cohort]
        n=team.subject.nunique()
        draws=rng.integers(0,n,(20000,n))
        deltas={}
        for k in (2,3,5):
            cycle=team[team.n_cycles==k]
            metrics={name:cycle.pivot(index="subject",columns="model",values=name).sort_index() for name in METRICS}
            for model in MODELS:
                g=cycle[cycle.model==model]
                summary.append(dict(cohort=cohort,n_cycles=k,model=model,n_people=len(g),
                                    n_test_frames=g.frames.sum(),n_subsets=1 if k==5 else 10,
                                    accuracy_pct=g.accuracy_pct.mean(),
                                    raw_accuracy_pct=np.average(g.raw_accuracy_pct,weights=g.frames),
                                    mae_deg=g.mae_deg.mean(),quadrant_center_mae_deg=g.quadrant_center_mae_deg.mean()))
            for comp in MODELS[1:]:
                delta=(metrics["accuracy_pct"]["h1"]-metrics["accuracy_pct"][comp]).to_numpy()
                lo,hi=paired_interval(delta,draws)
                circular=(metrics["mae_deg"]["h1"]-metrics["mae_deg"][comp]).to_numpy()
                center=(metrics["quadrant_center_mae_deg"]["h1"]-metrics["quadrant_center_mae_deg"][comp]).to_numpy()
                angles=paired_interval(circular,draws) if comp!="logistic" else [np.nan,np.nan]
                contrasts.append(dict(cohort=cohort,n_cycles=k,comparator=comp,n_people=n,
                                      accuracy_delta_pp=delta.mean(),ci_low_pp=lo,ci_high_pp=hi,
                                      p_two_sided=sign_test(delta) if comp=="pca" else np.nan,
                                      mae_delta_deg=circular.mean(),mae_ci_low_deg=angles[0],mae_ci_high_deg=angles[1],
                                      center_mae_delta_deg=center.mean(),wins=int((delta>1e-10).sum()),
                                      ties=int((abs(delta)<=1e-10).sum()),losses=int((delta< -1e-10).sum())))
                if comp=="pca":
                    deltas[k]=delta
        for k in (2,3):
            diff=deltas[k]-deltas[5]
            lo,hi=paired_interval(diff,draws)
            interactions.append(dict(cohort=cohort,n_cycles=k,ref_cycles=5,n_people=n,accuracy_delta_pp=diff.mean(),
                                     ci_low_pp=lo,ci_high_pp=hi,p_two_sided=sign_test(diff)))
    pd.DataFrame(summary).to_csv(out/"summary.csv",index=False)
    holm(pd.DataFrame(contrasts)).to_csv(out/"contrasts.csv",index=False)
    holm(pd.DataFrame(interactions)).to_csv(out/"interactions.csv",index=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=Path(__file__).resolve().parents[1]/"results")
    summarize(ap.parse_args().results)
