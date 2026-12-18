"""Describe the pre-specified equal-weight sensitivity analysis at the participant level."""
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    out=Path(__file__).resolve().parent/"results"
    subjects=pd.read_csv(out/"subjects.csv",dtype={"subject":str})
    frames=pd.read_csv(out/"frame_predictions.csv.gz",dtype={"subject":str,"session":str}).fillna({"session":""})
    records=[]
    rng=np.random.default_rng(20261202)
    for cohort in ("studyforrest10","cneuromod4"):
        people=subjects[(subjects.cohort==cohort)&(subjects.target=="both")].pivot(index="subject",columns="model",values="metric")
        paired=frames[frames.cohort==cohort].pivot(index=["subject","session","frame","target"],columns="model",values="hit")
        n=len(people)
        draws=rng.integers(0,n,size=(20_000,n))
        for ref in ("physical","h1","fusion_equal_ablation"):
            differences=(people.fusion_equal_h1-people[ref]).to_numpy()
            low,high=np.quantile(differences[draws].mean(axis=1),[.025,.975])
            records.append(dict(cohort=cohort,comparator=ref,delta_pp=100*differences.mean(),
                                corrected=int((paired.fusion_equal_h1 & ~paired[ref]).sum()),
                                introduced=int((~paired.fusion_equal_h1 & paired[ref]).sum()),
                                improved=int(sum(differences>1e-12)),tied=int(sum(abs(differences)<=1e-12)),
                                declined=int(sum(differences< -1e-12)),ci_low_pp=100*low,ci_high_pp=100*high))
    result=pd.DataFrame(records)
    result.to_csv(out/"equal_weight_details.csv",index=False)
    print(result.to_string(index=False))


if __name__=="__main__":
    main()
