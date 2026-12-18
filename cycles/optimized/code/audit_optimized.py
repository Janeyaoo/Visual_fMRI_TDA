"""Independent audit of discovery selection and matched held-out H1 scores.

Use the first benchmark's subset and frame indices. Scores and discovery selection are recomputed without importing the method code.
The optional target-label removal test repeats inference with ground truth withheld.
"""
import argparse
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd


COHORTS = {
    "StudyForrest": ["02","04","05","06","09","10","16","17","18","20"],
    "CNeuroMod": ["01","02","03","05"]
}
DISCOVERY = {"01","03","14","15","19"}
OLD_MODELS = ["h1","pca","physical","ridge","logistic"]
MEASURES = ["accuracy_pct","raw_accuracy_pct","mae_deg","quadrant_center_mae_deg"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, context):
    np.testing.assert_allclose(actual,expected,rtol=0,atol=2e-8,equal_nan=True,err_msg=context)


def unchanged_table(old_file, new_rows, keys):
    old_rows = pd.read_csv(old_file,dtype={"subject":str}).set_index(keys).sort_index()
    new_rows = new_rows[new_rows.model.isin(OLD_MODELS)].set_index(keys).sort_index()
    require(old_rows.index.is_unique and new_rows.index.is_unique,"Original model table duplication")
    pd.testing.assert_frame_equal(new_rows[old_rows.columns],old_rows,check_exact=False,
                                  rtol=0,atol=5e-12,check_dtype=False)


def angular_distance(deg, target_degrees):
    delta = np.deg2rad(deg - target_degrees)
    return np.rad2deg(np.abs(np.arctan2(np.sin(delta),np.cos(delta))))


def calculate(archived, new, control=False):
    frame = pd.read_csv(archived/"frame_index.csv.gz",dtype={"subject":str})
    subsets = pd.read_csv(archived/"subsets.csv",dtype={"cycles":str})
    require(np.array_equal(frame.frame_id,np.arange(5296)),"Frame IDs")
    require(not frame.duplicated(["cohort","subject","session","target","frame"]).any(),"Repeated target")
    require(set(frame.source)==set(frame.target)=={"retmapclw","retmapccw"} and
            frame.source.ne(frame.target).all(),"Direction split")
    require(np.array_equal(subsets.subset_id,np.arange(21)),"Subset IDs")
    require(set(subsets.n_cycles)=={2,3,5},"Training sizes")
    for k,g in subsets.groupby("n_cycles"):
        expected={"-".join(map(str,s)) for s in combinations(range(1,6),k)}
        require(set(g.cycles)==expected and len(g)==len(expected),"Incomplete cycle enumeration")
    config=json.loads((archived/"config.json").read_text())
    require(set(config["training_subjects"])==DISCOVERY and
            set(config["test_subjects"])==set(COHORTS["StudyForrest"]) and
            DISCOVERY.isdisjoint(COHORTS["StudyForrest"]),"Discovery/test split")
    for cohort, who in COHORTS.items():
        part=frame[frame.cohort.eq(cohort)]
        require(set(part.subject)==set(who) and part.subject.nunique()==len(who),"Unique test people")
        require(len(part)==(1600 if cohort=="StudyForrest" else 3696),"Unique test-frame count")
        require(part.groupby("subject").truth_quadrant.nunique().eq(4).all(),"Missing quadrant")
    scores,people = [],[]
    with np.load(archived/"predictions.npz",allow_pickle=False) as baseline, \
         np.load(new/("matched_physical_predictions.npz" if control else "optimized_predictions.npz"),allow_pickle=False) as opt:
        key="physical_matched" if control else "h1_opt"
        require(set(baseline.files)==set(OLD_MODELS) and opt.files==[key],"Prediction keys")
        for name in ([key] if control else OLD_MODELS+[key]):
            pred=opt[name] if name==key else baseline[name]
            require(pred.shape==(21,5296) and np.isfinite(pred).all(),f"Prediction coverage for {name}")
            has_angle=name!="logistic"
            if has_angle:
                degrees=np.rad2deg(pred)
                quadrants=(np.floor((degrees%360)/90).astype(np.int8))%4
            else:
                require(np.isin(pred,[0,1,2,3]).all(),"Invalid logistic class")
                quadrants=pred
            for n, sub in subsets.groupby("n_cycles"):
                subset_ids=sub.subset_id.to_numpy()
                for cohort in COHORTS:
                    unit=frame[frame.cohort.eq(cohort)]
                    for who, group in unit.groupby("subject"):
                        ix=np.ix_(subset_ids,group.frame_id.to_numpy())
                        target=group.truth_quadrant.to_numpy()
                        target_deg=group.truth_deg.to_numpy()
                        require(np.array_equal(np.floor((target_deg%360)/90).astype(int)%4,target),
                                "Target angles/classes disagree")
                        pred_q=quadrants[ix]
                        correct=pred_q==target
                        accuracy=(correct.mean() if cohort=="StudyForrest" else
                                  np.mean([correct[:,target==j].mean() for j in range(4)]))
                        people.append(dict(cohort=cohort,n_cycles=n,model=name,subject=who,
                                           frames=len(group),accuracy_pct=accuracy*100,
                                           raw_accuracy_pct=correct.mean()*100,
                                           mae_deg=angular_distance(degrees[ix],target_deg).mean()
                                           if has_angle else np.nan,
                                           quadrant_center_mae_deg=angular_distance(45+90.*pred_q,target_deg).mean()))
                    persons = people[-len(COHORTS[cohort]):]
                    scores.append(dict(cohort=cohort,n_cycles=n,model=name,n_people=len(persons),
                                       n_test_frames=len(unit),n_subsets=len(subset_ids),
                                       accuracy_pct=np.mean([r["accuracy_pct"] for r in persons]),
                                       raw_accuracy_pct=np.average([r["raw_accuracy_pct"] for r in persons],
                                                                   weights=[r["frames"] for r in persons]),
                                       mae_deg=np.mean([r["mae_deg"] for r in persons]),
                                       quadrant_center_mae_deg=np.mean([r["quadrant_center_mae_deg"] for r in persons])))
    return pd.DataFrame(scores),pd.DataFrame(people)


def verify_score_table(reported, independently_computed, keys):
    expected=independently_computed.set_index(keys,verify_integrity=True).sort_index()
    actual=reported.set_index(keys,verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(expected.index,actual.index)
    close(actual[expected.columns].to_numpy(),expected.to_numpy(),str(keys))


def verify_pairs(path, people):
    pairs=pd.read_csv(path).set_index(["cohort","n_cycles","comparator"],verify_integrity=True)
    require(len(pairs)==30,"Expected 30 optimized vs baseline pairs")
    raw_p={}
    rng=np.random.default_rng(20261202)
    for cohort, who in COHORTS.items():
        n=len(who)
        resamples=rng.integers(0,n,(20000,n))
        def ci(x):
            return np.quantile(np.mean(x[resamples],axis=1),[0.025,0.975])
        for k in [2,3,5]:
            group=people[people.cohort.eq(cohort)&people.n_cycles.eq(k)].set_index(["model","subject"]).sort_index()
            for comp in OLD_MODELS:
                key=(cohort,k,comp)
                delta=group.loc["h1_opt",MEASURES]-group.loc[comp,MEASURES]
                acc=delta.accuracy_pct.to_numpy()
                mae=delta.mae_deg.to_numpy()
                r=pairs.loc[key]
                close([r.accuracy_delta_pp,r.ci_low_pp,r.ci_high_pp,r.mae_delta_deg,
                       r.mae_ci_low_deg,r.mae_ci_high_deg,r.center_mae_delta_deg],
                      [np.mean(acc),*ci(acc),np.mean(mae),*ci(mae),delta.quadrant_center_mae_deg.mean()],
                      f"Paired means and uncertainty for {key}")
                close([r.n_people,r.wins,r.ties,r.losses],
                      [n,np.sum(acc>1e-10),np.sum(abs(acc)<=1e-10),np.sum(acc < -1e-10)],
                      f"Paired participant counts for {key}")
                if comp!="h1":
                    require(pd.isna(r.p_two_sided) and pd.isna(r.p_holm),"Unexpected secondary p-value")
                else:
                    target=abs(sum(acc))
                    signed=(sum(sign*x for sign,x in zip(signs,acc)) for signs in product((-1,1),repeat=n))
                    raw_p[key]=sum(abs(v)>=target-1e-10 for v in signed)/(2**n)
    adjusted=0
    for i,key in enumerate(sorted(raw_p,key=raw_p.get)):
        adjusted=min(1,max(adjusted,raw_p[key]*(len(raw_p)-i)))
        close([pairs.loc[key].p_two_sided,pairs.loc[key].p_holm],[raw_p[key],adjusted],f"Holm {key}")


def verify_lock(base, results):
    evaluate=json.loads((results/"evaluation_lock.json").read_text())
    def fingerprint(path):
        return sha256(path.read_bytes()).hexdigest()
    require(fingerprint(results/"h1_selection.json")==evaluate["selection_file_sha256"],"Discovery selection changed")
    require(fingerprint(Path(__file__).with_name("h1_optimize.py"))==evaluate["method_file_sha256"],"Method changed")
    require(fingerprint(Path(__file__).resolve().parents[1]/"protocol.md")==evaluate["protocol_sha256"],"Protocol changed")
    for name,digest in evaluate["base_inputs_sha256"].items():
        require(fingerprint(base/"results"/name)==digest,"Modified original benchmark input "+name)
    selection=json.loads((results/"h1_selection.json").read_text())
    development_hashes={
        "protocol": Path(__file__).resolve().parents[1]/"h1_development_protocol.md",
        "h1_optimize.py": Path(__file__).with_name("h1_optimize.py"),
        "coordinates.py": base/"code/coordinates.py", "run_benchmark.py": base/"code/run_benchmark.py",
        "discovery_inputs.csv": base/"code/reference/discovery_inputs.csv",
        "h1_dev_folds.csv": results/"h1_dev_folds.csv", "h1_dev_grid.csv": results/"h1_dev_grid.csv"
    }
    require(set(development_hashes)==set(selection["sha256"]),"Development lock hash keys")
    for name,path in development_hashes.items():
        require(fingerprint(path)==selection["sha256"][name],"Development files changed: "+name)
    require(set(selection["training_subjects"])==DISCOVERY,"Discovery-only tuning list")
    who=pd.read_csv(results/"h1_dev_folds.csv",dtype={"subject":str,"cycles":str})
    grid=pd.read_csv(results/"h1_dev_grid.csv")
    selected=selection["selected"]
    require(set(selected)=={"2","3","5"},"Missing per-size lock")
    require(set(who.subject)==DISCOVERY and (who.source!=who.target).all() and
            set(who.source)==set(who.target)=={"retmapclw","retmapccw"},"Discovery fold/direction leakage")
    require(who.frames.eq(80).all(),"Unexpected development validation frames")
    require(not who.duplicated(["n_cycles","cycles","subject","source","config"]).any(),"Duplicate validation fold")
    require(len(grid)==24 and not grid.duplicated(["n_cycles","config"]).any(),"Discovery candidate count")
    for k in [2,3,5]:
        candidates=grid[grid.n_cycles.eq(k)]
        masks={"-".join(map(str,s)) for s in combinations(range(1,6),k)}
        for model in candidates.itertuples():
            part=who[who.config.eq(model.config) & who.n_cycles.eq(k)]
            require(set(part.cycles)==masks and len(part)==len(masks)*10,"Discovery cycle/subject coverage")
            total=part.frames.sum()
            close([part.hits.sum(),total,100*part.hits.sum()/total,part.error_sum_deg.sum()/total],
                  [model.hits,model.frame_evaluations,model.mean_accuracy_pct,model.mae_deg],"Development scores")
        first=candidates.sort_values(["hits","mae_deg"],ascending=[False,True],kind="stable").iloc[0]
        require(first.config==selected[str(k)],"Locked configuration did not win discovery criterion")
        flagged=candidates[candidates.selected.astype(str).str.lower()=="true"]
        require(len(flagged)==1 and flagged.iloc[0].config==first.config,"Discovery winner flag")
    fits=pd.read_csv(results/"optimized_fit_status.csv")
    require(len(fits)==42 and not fits.duplicated(["subset_id","source"]).any(),"Fit log coverage")
    for fit in fits.itertuples():
        require(fit.config==selected[str(fit.n_cycles)],"Test fit did not follow the frozen choice")
    return dict(selection=selected,discovery_participants=sorted(DISCOVERY),
                discovery_candidate_scores_verified=24,discovery_folds_scored=len(who),
                test_direction_fits_verified=42,baseline_input_hashes_verified=len(evaluate["base_inputs_sha256"]))


def replay_without_target_labels(base, results, visual):
    import os
    from shutil import copyfile
    import sys
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from threadpoolctl import threadpool_limits
    os.environ["H1OPT_BASE_CODE"]=str((base/"code").resolve())
    sys.path.insert(0,str((base/"code").resolve()))
    import run_benchmark
    import evaluate_locked
    original_external=run_benchmark.external_runs
    original_csv=pd.read_csv
    def blinded_external(*args,**kwargs):
        for subject,session,direction,scan,frames,truth in original_external(*args,**kwargs):
            yield subject,session,direction,scan,frames,np.full(np.shape(truth),np.nan)
    def blinded_frames(file,*args,**kwargs):
        frame=original_csv(file,*args,**kwargs)
        if Path(file).name=="frame_index.csv.gz":
            frame=frame.drop(columns=["truth_deg","truth_quadrant"])
        return frame
    with TemporaryDirectory() as temp:
        output=Path(temp)
        for name in ["h1_selection.json","h1_dev_grid.csv","h1_dev_folds.csv"]:
            copyfile(results/name,output/name)
        with patch.object(run_benchmark,"external_runs",blinded_external), \
             patch.object(pd,"read_csv",blinded_frames), threadpool_limits(limits=1):
            evaluate_locked.run(base,visual,output)
        for archive in ["optimized_predictions.npz","matched_physical_predictions.npz"]:
            with np.load(results/archive,allow_pickle=False) as expected,np.load(output/archive,allow_pickle=False) as actual:
                require(set(expected.files)==set(actual.files),"Blinded model keys")
                for name in expected.files:
                    require(expected[name].dtype==actual[name].dtype and
                            np.array_equal(expected[name],actual[name]),"Prediction changed under target-label removal: "+name)
    return dict(status="passed",original_index_truth_fields_removed=["truth_deg","truth_quadrant"],
                external_target_angle_values_replaced_by="NaN",models=["h1_opt","physical_matched"],
                identical_predictions_per_model=21*5296)


def audit(base,results):
    archived=base/"results"
    summary=pd.read_csv(results/"summary.csv")
    people=pd.read_csv(results/"subject_scores.csv",dtype={"subject":str})
    keys=["cohort","n_cycles","model"]
    unchanged_table(archived/"summary.csv",summary,keys)
    unchanged_table(archived/"subject_scores.csv",people,keys+["subject"])
    computed,persons=calculate(archived,results)
    verify_score_table(summary,computed,keys)
    verify_score_table(people,persons,keys+["subject"])
    verify_pairs(results/"contrasts.csv",persons)
    control_summary,control_people=calculate(archived,results,control=True)
    verify_score_table(pd.read_csv(results/"matched_subject_scores.csv",dtype={"subject":str}),
                       control_people,keys+["subject"])
    table=pd.read_csv(results/"readout_control.csv").set_index(["cohort","n_cycles"],verify_integrity=True)
    require(len(table)==6,"Physical-coordinate ablation coverage")
    x=computed[computed.model=="h1_opt"].set_index(["cohort","n_cycles"])
    c=control_summary.set_index(["cohort","n_cycles"])
    f=pd.read_csv(archived/"frame_index.csv.gz")
    sub=pd.read_csv(archived/"subsets.csv")
    with np.load(results/"optimized_predictions.npz") as best,np.load(results/"matched_physical_predictions.npz") as ctrl:
        for group,row in table.iterrows():
            cohort,k=group
            ix=np.ix_(sub.loc[sub.n_cycles==k,"subset_id"],f.loc[f.cohort==cohort,"frame_id"])
            a,b=[np.rad2deg(v[ix])%360 for v in [best["h1_opt"],ctrl["physical_matched"]]]
            eq_angle=100*np.mean(angular_distance(a,b)<=1e-7)
            eq_class=100*np.mean((np.floor(a/90)%4)==(np.floor(b/90)%4))
            ref=x.loc[group]; other=c.loc[group]
            close([row.optimized_accuracy_pct,row.physical_accuracy_pct,row.accuracy_delta_pp,
                   row.optimized_mae_deg,row.physical_mae_deg,row.mae_delta_deg,row.quadrant_agreement_pct,
                   row.angle_agreement_pct],
                  [ref.accuracy_pct,other.accuracy_pct,ref.accuracy_pct-other.accuracy_pct,
                   ref.mae_deg,other.mae_deg,ref.mae_deg-other.mae_deg,eq_class,eq_angle],f"Readout ablation {group}")
    lock=verify_lock(base,results)
    return dict(status="passed",development_lock_verification=lock,unique_test_frames={"StudyForrest":1600,"CNeuroMod":3696},
                optimized_frame_predictions=21*5296,original_summary_rows_preserved=30,
                original_participant_rows_preserved=210,recomputed_summary_rows=len(summary),
                recomputed_participant_rows=len(people),paired_comparisons=30,matched_physical_conditions=6,matched_physical_participant_rows=len(control_people),
                exact_two_sided_tests=6,holm_family_size=6,paired_bootstrap_draws=20000)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True,help="Original cycle benchmark directory")
    parser.add_argument("--results",type=Path,required=True,help="Optimized benchmark results directory")
    parser.add_argument("--output",type=Path,help="Audit JSON, written after all checks pass")
    parser.add_argument("--visual",type=Path,help="Run optional prediction replay with all target labels withheld")
    args=parser.parse_args()
    report=audit(args.base,args.results)
    if args.visual:
        report["labels_removed_replay"]=replay_without_target_labels(args.base,args.results,args.visual)
    body=json.dumps(report,indent=2)+"\n"
    if args.output:
        args.output.write_text(body,encoding="utf-8")
    print(body,end="")
