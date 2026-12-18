"""Score frozen H1 and matched physical predictions on the archived test index."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

METRICS = ["accuracy_pct", "raw_accuracy_pct", "mae_deg", "quadrant_center_mae_deg"]


def score_frames(radians, model, index, subsets):
    values = np.rad2deg(radians) % 360.
    quadrant = np.floor(values / 90).astype(int) % 4
    truth = index.truth_quadrant.to_numpy()
    hit = quadrant == truth
    def error(angles):
        return np.abs((angles - index.truth_deg.to_numpy() + 180.) % 360. - 180.)
    mae = error(values)
    coarse = error(45. + 90.*quadrant)
    rows = []
    for (cohort, subject), group in index.groupby(["cohort","subject"]):
        frames = group.frame_id.to_numpy()
        raw = 100.*hit[:, frames].mean(axis=1)
        balanced = np.stack([hit[:, frames[truth[frames] == q]].mean(axis=1) for q in range(4)]).mean(axis=0)*100
        rows.append(pd.DataFrame({
            "cohort":cohort, "subject":subject, "model":model,
            "n_cycles":subsets.n_cycles, "subset_id":subsets.subset_id, "frames":len(frames),
            "hits":hit[:, frames].sum(axis=1), "accuracy_pct":raw if cohort == "StudyForrest" else balanced,
            "raw_accuracy_pct":raw, "mae_deg":mae[:, frames].mean(axis=1),
            "quadrant_center_mae_deg":coarse[:, frames].mean(axis=1)}))
    subset_measures = pd.concat(rows, ignore_index=True)
    grouped = subset_measures.groupby(["cohort","n_cycles","model","subject"],sort=True)
    people = grouped[METRICS].mean().join(grouped.frames.first()).reset_index()
    summary = []
    for (cohort,k), group in people.groupby(["cohort","n_cycles"]):
        summary.append(dict(cohort=cohort,n_cycles=k,model=model,n_people=len(group),n_test_frames=group.frames.sum(),
                            n_subsets=int(subsets.n_cycles.eq(k).sum()),accuracy_pct=group.accuracy_pct.mean(),
                            raw_accuracy_pct=np.average(group.raw_accuracy_pct,weights=group.frames),
                            mae_deg=group.mae_deg.mean(),quadrant_center_mae_deg=group.quadrant_center_mae_deg.mean()))
    return subset_measures, people, pd.DataFrame(summary)


def append_to_archived(original, additions, updated):
    base_text = original.read_bytes()
    columns = pd.read_csv(original, nrows=0).columns
    assert set(columns) == set(additions.columns) and base_text.endswith(b"\n")
    updated.write_bytes(base_text + additions[columns].to_csv(index=False,header=False).encode())


def summarize(base, out):
    sys.path.insert(0,str(base.resolve()/"code"))
    from score_benchmark import paired_interval, sign_test, holm
    original = base/"results"
    index = pd.read_csv(original/"frame_index.csv.gz",dtype={"subject":str})
    subsets = pd.read_csv(original/"subsets.csv")
    with np.load(out/"optimized_predictions.npz") as data:
        best = data["h1_opt"]
    with np.load(out/"matched_physical_predictions.npz") as data:
        control = data["physical_matched"]
    selected = json.loads((out/"h1_selection.json").read_text())["selected"]
    assert best.shape == control.shape == (len(subsets),len(index))
    sub,people,summary = score_frames(best,"h1_opt",index,subsets)
    _,ctrl_people,ctrl_summ = score_frames(control,"physical_matched",index,subsets)
    sub.to_csv(out/"optimized_subset_subject_scores.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    ctrl_people.to_csv(out/"matched_subject_scores.csv",index=False)
    append_to_archived(original/"summary.csv",summary,out/"summary.csv")
    append_to_archived(original/"subject_scores.csv",people,out/"subject_scores.csv")
    all_people = pd.read_csv(out/"subject_scores.csv",dtype={"subject":str})
    rng = np.random.default_rng(20261202)
    contrasts,controls = [],[]
    for cohort in ("StudyForrest","CNeuroMod"):
        members = all_people[all_people.cohort.eq(cohort)]
        n = members.subject.nunique()
        draws = rng.integers(0,n,(20000,n))
        cols = index.loc[index.cohort.eq(cohort),"frame_id"].to_numpy()
        for k in (2,3,5):
            metrics = {key:members[members.n_cycles.eq(k)].pivot(index="subject",columns="model",values=key).sort_index()
                       for key in METRICS}
            for comp in ("h1","pca","physical","ridge","logistic"):
                def diff(key):
                    table = metrics[key]
                    return (table.h1_opt-table[comp]).to_numpy()
                acc,mae,center = diff("accuracy_pct"),diff("mae_deg"),diff("quadrant_center_mae_deg")
                lo,hi = paired_interval(acc, draws)
                mlo,mhi = paired_interval(mae,draws) if comp!="logistic" else (np.nan,np.nan)
                contrasts.append(dict(cohort=cohort,n_cycles=k,comparator=comp,n_people=n,accuracy_delta_pp=acc.mean(),
                                      ci_low_pp=lo,ci_high_pp=hi,p_two_sided=sign_test(acc) if comp=="h1" else np.nan,
                                      mae_delta_deg=mae.mean(),mae_ci_low_deg=mlo,mae_ci_high_deg=mhi,center_mae_delta_deg=center.mean(),
                                      wins=(acc>1e-10).sum(),ties=(abs(acc)<=1e-10).sum(),losses=(acc< -1e-10).sum()))
            group = summary[summary.cohort.eq(cohort)&summary.n_cycles.eq(k)].iloc[0]
            ctrl = ctrl_summ[ctrl_summ.cohort.eq(cohort)&ctrl_summ.n_cycles.eq(k)].iloc[0]
            row_ids = subsets.loc[subsets.n_cycles.eq(k),"subset_id"].to_numpy()
            a,b=(np.rad2deg(mat[np.ix_(row_ids,cols)])%360. for mat in (best,control))
            angle_agree=(np.abs((a-b+180)%360-180)<=1e-7).mean()
            controls.append(dict(cohort=cohort,n_cycles=k,config=selected[str(k)],n_people=n,n_test_frames=len(cols),
                                 optimized_accuracy_pct=group.accuracy_pct,physical_accuracy_pct=ctrl.accuracy_pct,
                                 accuracy_delta_pp=group.accuracy_pct-ctrl.accuracy_pct,
                                 optimized_mae_deg=group.mae_deg,physical_mae_deg=ctrl.mae_deg,
                                 mae_delta_deg=group.mae_deg-ctrl.mae_deg,
                                 quadrant_agreement_pct=100*((a//90)==(b//90)).mean(),angle_agreement_pct=100*angle_agree))
    holm(pd.DataFrame(contrasts)).to_csv(out/"contrasts.csv",index=False)
    pd.DataFrame(controls).to_csv(out/"readout_control.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--results",type=Path,required=True)
    args=parser.parse_args()
    summarize(args.base,args.results)
