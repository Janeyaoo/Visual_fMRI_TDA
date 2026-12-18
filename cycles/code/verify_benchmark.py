"""Audit saved predictions without calling any of the benchmark model or scoring code."""
import argparse
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd


DIRECTIONS = {"retmapclw", "retmapccw"}
DISCOVERY = {"01", "03", "14", "15", "19"}
COHORTS = {"StudyForrest": {"02", "04", "05", "06", "09", "10", "16", "17", "18", "20"},
           "CNeuroMod": {"01", "02", "03", "05"}}
MODELS = {"h1", "pca", "physical", "ridge", "logistic"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, context):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6, equal_nan=True,
                               err_msg=context)


def quadrant(degrees):
    return (np.floor(np.remainder(degrees, 360) / 90).astype(int)) % 4


def arc(degrees, target_deg):
    # arccos(cos()) also gives a shortest-arc distance but is less precise near 0 degrees.
    return np.abs(np.remainder(degrees - target_deg + 180, 360) - 180)


def validate_frames(frame):
    check(not frame.duplicated(["cohort", "subject", "session", "frame", "target"]).any(),
          "Duplicate target frames")
    check(np.array_equal(frame.frame_id, np.arange(5296)), "Unexpected frame IDs")
    check(set(frame.cohort) == set(COHORTS), "Unexpected cohort")
    check(set(frame.target) == set(frame.source) == DIRECTIONS and
          frame.target.ne(frame.source).all(), "Every target must use opposite-direction training")
    check(np.array_equal(frame.truth_quadrant, quadrant(frame.truth_deg)), "Invalid target quadrant")
    for cohort, people in COHORTS.items():
        part = frame[frame.cohort.eq(cohort)]
        check(set(part.subject) == people, f"Unexpected test subjects: {cohort}")
        check(part.groupby("subject").truth_quadrant.nunique().eq(4).all(), "Missing quadrants")
        if cohort == "StudyForrest":
            check(people.isdisjoint(DISCOVERY), "StudyForrest participant leakage")
            check(len(part) == 1600 and part.groupby(["subject","target"]).size().eq(80).all(),
                  "StudyForrest frame balance")
            check(part.groupby(["subject","target","truth_quadrant"]).size().eq(20).all(),
                  "StudyForrest quadrant balance")
        else:
            check(len(part) == 3696 and part.groupby(["subject","session"]).ngroups == 22,
                  "CNeuroMod session or frame count")
            check(not part.duplicated(["subject","session","frame"]).any(), "External frame reused")


def verify_group_comparisons(results, expected_people):
    keys = ["cohort", "n_cycles", "model", "subject"]
    metrics = ["accuracy_pct", "raw_accuracy_pct", "mae_deg", "quadrant_center_mae_deg", "frames"]
    expected = pd.DataFrame.from_dict(expected_people, orient="index", columns=metrics)
    expected.index = pd.MultiIndex.from_tuples(expected.index, names=keys)
    expected = expected.sort_index()
    reported = pd.read_csv(results/"subject_scores.csv", dtype={"subject":str}).set_index(keys)
    check(expected.index.is_unique and reported.index.is_unique and
          set(expected.index) == set(reported.index) and len(expected)==210, "Subject score keys")
    close(reported.loc[expected.index,metrics].to_numpy(),expected.to_numpy(),"Subject score table")
    contrasts = pd.read_csv(results/"contrasts.csv").set_index(["cohort","n_cycles","comparator"])
    interactions = pd.read_csv(results/"interactions.csv").set_index(["cohort","n_cycles"])
    check(len(contrasts)==24 and contrasts.index.is_unique, "Paired contrast coverage")
    check(len(interactions)==4 and interactions.index.is_unique, "Interaction coverage")
    probabilities = [{},{}]
    rng = np.random.default_rng(20261202)

    def permutation_p(delta):
        signed = (sum(sign*d for sign,d in zip(signs,delta)) for signs in product((-1,1),repeat=len(delta)))
        return sum(abs(s) >= abs(sum(delta)) - 1e-10 for s in signed) / 2**len(delta)

    for cohort in COHORTS:
        n = len(COHORTS[cohort])
        draws = rng.integers(0, n, (20000,n))
        def interval(delta):
            return np.quantile(np.mean(delta[draws],axis=1), [0.025,0.975])
        h1_pca = {}
        for k in [2,3,5]:
            cohort_scores = expected.loc[(cohort,k),:].sort_index()
            for comparator in sorted(MODELS-{"h1"}):
                key = (cohort,k,comparator)
                row = contrasts.loc[key]
                gap = cohort_scores.loc["h1"] - cohort_scores.loc[comparator]
                delta = gap.accuracy_pct.to_numpy()
                error = gap.mae_deg.to_numpy()
                expected_interval = interval(error) if comparator != "logistic" else [np.nan,np.nan]
                close([row.accuracy_delta_pp,row.ci_low_pp,row.ci_high_pp,
                       row.mae_delta_deg,row.mae_ci_low_deg,row.mae_ci_high_deg,row.center_mae_delta_deg],
                      [delta.mean(),*interval(delta),error.mean(),*expected_interval,
                       gap.quadrant_center_mae_deg.mean()], f"Paired differences {key}")
                close([row.n_people,row.wins,row.ties,row.losses],
                      [n,(delta>1e-10).sum(),(abs(delta)<=1e-10).sum(),(delta < -1e-10).sum()],
                      f"Paired difference counts {key}")
                if comparator=="pca":
                    h1_pca[k] = delta
                    probabilities[0][key] = permutation_p(delta)
                else:
                    check(np.isnan(row.p_two_sided) and np.isnan(row.p_holm),"Unexpected secondary test")
        for k in [2,3]:
            key=(cohort,k)
            row=interactions.loc[key]
            delta=h1_pca[k]-h1_pca[5]
            close([row.n_people,row.ref_cycles,row.accuracy_delta_pp,row.ci_low_pp,row.ci_high_pp],
                  [n,5,delta.mean(),*interval(delta)],f"Cycle interaction {key}")
            probabilities[1][key] = permutation_p(delta)
    for values,table in zip(probabilities,[contrasts,interactions]):
        adjusted = 0
        for i,key in enumerate(sorted(values,key=values.get)):
            adjusted = min(1,max(adjusted,values[key]*(len(values)-i)))
            close([table.loc[key].p_two_sided,table.loc[key].p_holm],
                  [values[key],adjusted],f"Sign-flip and Holm {key}")


def verify(results, archive, external=None):
    frame = pd.read_csv(results/"frame_index.csv.gz", dtype={"subject":str})
    subsets = pd.read_csv(results/"subsets.csv", dtype={"cycles":str})
    status = pd.read_csv(results/"fit_status.csv")
    summary = pd.read_csv(results/"summary.csv").set_index(["cohort","n_cycles","model"])
    validate_frames(frame)
    check(np.array_equal(subsets.subset_id, np.arange(21)), "Noncontiguous subset IDs")
    for n, group in subsets.groupby("n_cycles"):
        observed = {tuple(map(int, str(s).split("-"))) for s in group.cycles}
        check(observed == set(combinations(range(1,6),n)) and len(observed) == len(group),
              f"Missing or duplicate subsets for {n} cycles")
    check(set(subsets.n_cycles) == {2,3,5}, "Incorrect cycle counts")
    check(len(status) == 42 and not status.duplicated(["subset_id","source"]).any() and
          set(status.subset_id)==set(subsets.subset_id) and set(status.source)==DIRECTIONS,
          "42 distinct source-direction fits required")
    five = int(subsets.loc[subsets.n_cycles.eq(5),"subset_id"].item())
    check(len(summary)==30 and summary.index.is_unique, "30 distinct reported summaries required")
    with np.load(results/"predictions.npz", allow_pickle=False) as pred:
        check(set(pred.files)==MODELS, "Unexpected saved model set")
        degrees, classes = {}, {}
        for model in MODELS:
            a=pred[model]
            check(a.shape==(21,5296) and np.isfinite(a).all(),f"Incomplete predictions: {model}")
            if model=="logistic":
                check(np.issubdtype(a.dtype,np.integer) and ((a>=0)&(a<4)).all(),
                      "Logistic predictions must be quadrant labels")
                classes[model]=a
            else:
                degrees[model]=np.rad2deg(a)
                classes[model]=quadrant(degrees[model])
        for model in ("pca","h1"):
            flag=status[f"{model}_usable"].astype(str).str.lower()
            check(flag.isin(["true","false"]).all(),f"Invalid fit status: {model}")
            for row in status.loc[flag.eq("false")].itertuples():
                cols=np.flatnonzero(frame.source.eq(row.source))
                close(arc(degrees[model][row.subset_id,cols],degrees["physical"][row.subset_id,cols]),
                      0, f"Unreported fallback {model} {row.subset_id} {row.source}")

        expected_people = {}
        for (cohort,n,model), row in summary.iterrows():
            part=frame[frame.cohort.eq(cohort)]
            ids=subsets.loc[subsets.n_cycles.eq(n),"subset_id"].to_numpy()
            check(len(part)==row.n_test_frames and len(ids)==row.n_subsets and
                  len(COHORTS[cohort])==row.n_people,"Incorrect evaluation denominators")
            person_acc, person_mae, person_center = [], [], []
            for participant,person in part.groupby("subject",sort=False):
                cols=person.frame_id.to_numpy()
                actual=person.truth_quadrant.to_numpy()
                ydeg=person.truth_deg.to_numpy()
                q=classes[model][np.ix_(ids,cols)]
                hit=q==actual
                if cohort=="CNeuroMod":
                    score=np.mean([hit[:,actual==k].mean(axis=1) for k in range(4)],axis=0)
                else:
                    score=hit.mean(axis=1)
                person_acc.append(score.mean())
                person_center.append(arc(45.+90.*q,ydeg).mean())
                if model!="logistic":
                    person_mae.append(arc(degrees[model][np.ix_(ids,cols)],ydeg).mean())
                expected_people[(cohort,n,model,participant)]=[
                    100*person_acc[-1], 100*hit.mean(), person_mae[-1] if person_mae else np.nan,
                    person_center[-1],len(person)]
            raw=(classes[model][np.ix_(ids,part.frame_id)]==part.truth_quadrant.to_numpy()).mean()
            close([row.accuracy_pct,row.raw_accuracy_pct,row.mae_deg,row.quadrant_center_mae_deg],
                  [100*np.mean(person_acc),100*raw,np.mean(person_mae) if person_mae else np.nan,
                   np.mean(person_center)],f"{cohort}, {n} cycles, {model}")

        # Compare all 40 five-cycle SF subject/direction scores to the prior locked run.
        ref=pd.read_csv(archive,dtype={"subject":str})
        check(len(ref)==40 and not ref.duplicated(["subject","source","target","model"]).any(),
              "Incomplete original reference")
        for case in ref.itertuples():
            label={"H1_coordinate":"h1","ROI_template":"physical"}[case.model]
            part=frame[frame.cohort.eq("StudyForrest") & frame.subject.eq(case.subject) &
                       frame.target.eq(case.target) & frame.source.eq(case.source)]
            cols=part.frame_id.to_numpy()
            correct=(classes[label][five,cols]==part.truth_quadrant).sum()
            check(correct==case.hits,f"Five-cycle locked hits mismatch: {case}")
            close(arc(degrees[label][five,cols],part.truth_deg).mean(),
                  case.circular_mae_deg,f"Five-cycle locked MAE mismatch: {case}")

        # These external references were independently derived from the PREEXISTING five-cycle
        # frozen numeric templates, participant masks, HDF5 series, and 6-second stimulus clock.
        for model,hits,ba,mae in (("h1",2559,69.5378787878788,31.16093515165636),
                                  ("physical",2575,70.05492424242425,31.211585732365062)):
            part=frame[frame.cohort.eq("CNeuroMod")]
            observed_hits=(classes[model][five,part.frame_id]==part.truth_quadrant).sum()
            check(observed_hits==hits,"Archived numeric template mismatch for "+model)
            row=summary.loc[("CNeuroMod",5,model)]
            close([row.accuracy_pct,row.mae_deg],[ba,mae],f"Independent external reference {model}")
        external_errors = {}
        if external:
            other = pd.read_csv(external,dtype={"subject":str})
            for model in ["h1","physical"]:
                relevant = other[other.model.eq(model)]
                joined = part.merge(relevant,on=["subject","session","frame","target"],validate="one_to_one")
                check(len(joined)==len(relevant)==3696,"External frame coverage")
                close(arc(joined.truth_deg, np.rad2deg(joined.truth)),0,"External stimulus clock")
                difference = arc(degrees[model][five,joined.frame_id],np.rad2deg(joined.prediction))
                close(difference,0,"Independent external frame-level reference")
                external_errors[model] = float(np.max(difference))
    verify_group_comparisons(results,expected_people)
    audit = dict(status="passed",train_people=5,test_people={"StudyForrest":10,"CNeuroMod":4},
                 unique_test_frames={"StudyForrest":1600,"CNeuroMod":3696},cycle_subsets=21,
                 direction_fits=42,usable_direction_fits={
                     m:int(status[f"{m}_usable"].astype(str).str.lower().eq("true").sum())
                     for m in ["h1","pca"]},
                 verified_summary_rows=30,verified_subject_scores=210,verified_paired_contrasts=24,
                 verified_cycle_interactions=4,verified_exact_sign_flip_tests=10,
                 verified_holm_families=[6,4],paired_subject_bootstrap_draws=20000,
                 five_cycle_archived_studyforrest_subject_direction_model_rows=40,
                 five_cycle_independent_external_aggregate_models=["h1","physical"])
    if external_errors:
        audit["five_cycle_external_max_frame_angle_discrepancy_deg"]=external_errors
        audit["five_cycle_independent_external_frames_per_model"]=3696
    return audit


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--archive",type=Path,default=Path(__file__).resolve().parent/"reference/5cycle_reference.csv")
    parser.add_argument("--external-frame-reference",type=Path,help="Optional independently computed external frame CSV")
    parser.add_argument("--output",type=Path,help="Save a machine-readable validation summary")
    args=parser.parse_args()
    audit=verify(args.results,args.archive,args.external_frame_reference)
    report=json.dumps(audit,indent=2)+"\n"
    if args.output:
        args.output.write_text(report,encoding="utf-8")
    print(report,end="")
