"""Audit the added comparisons from stored predictions, independently of participant score files."""
from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
import sys,math,gzip,csv
import numpy as np

def verify(root):
    def readrows(file):
        with gzip.open(root/file,'rt') as stream:
            yield from csv.DictReader(stream)
    # For the fixed blend, reconstruct participant contrasts with exact rational arithmetic.
    observed=defaultdict(Counter)
    models={'fusion_equal_h1','physical','h1','fusion_equal_ablation'}
    sizes={'studyforrest10':10,'cneuromod4':4}
    for r in readrows('visual/replication15/decoder_fusion/results/frame_predictions.csv.gz'):
        cohort=r['cohort']
        if cohort not in sizes or r['model'] not in models: continue
        q=int(r['true_q'])
        assert (q==int(r['pred_q']))==(r['hit']=='True')
        g=q if cohort=='cneuromod4' else 0
        observed[cohort,r['subject'],r['model'],g][r['hit']=='True']+=1
    def mean(counters):
        return sum(F(c[True],sum(c.values())) for c in counters)/len(counters)
    def scores(cohort,model):
        people=sorted(set(s for c,s,m,q in observed if c==cohort and m==model))
        assert sizes[cohort]==len(people)
        return {s:mean([observed[cohort,s,model,q] for q in range(4 if cohort=='cneuromod4' else 1)]) for s in people}
    rows={}
    for cohort in sizes:
        a=scores(cohort,'fusion_equal_h1')
        for comp in ['physical','h1','fusion_equal_ablation']:
            b=scores(cohort,comp)
            delta=[100*(a[k]-b[k]) for k in a]
            assert len(delta)==sizes[cohort]
            count=sum(sum(s*d for s,d in zip(signs,delta))>=sum(delta) for signs in product([-1,1],repeat=len(a)))
            rows[cohort,'fusion_equal_h1',comp]={'delta_pp':sum(delta)/len(delta),'p_one_sided':F(count,2**len(a))}
    acc=F(0)
    for i,k in enumerate(sorted(rows,key=lambda x: rows[x]['p_one_sided'])):
        acc=max(acc,min(1,(len(rows)-i)*rows[k]['p_one_sided']))
        rows[k]['p_holm']=acc
    # External ensemble: compute per-quadrant accuracy from the trial-level predictions.
    raw=defaultdict(Counter)
    for r in readrows('visual/cneuromod_retinotopy_external/results/external_predictions.csv.gz'):
        q=int(float(r['target_deg'])%360//90)
        prediction=int(math.degrees(float(r['pred_rad']))%360//90)%4
        raw[r['subject'],r['model'],q][prediction==q]+=1
    people=sorted(set(k[0] for k in raw))
    assert len(people)==4
    def ba(p,m):
        return mean([raw[p,m,j] for j in range(4)])
    for m,model in [('physical','original_template'),('single_h1','original_tda'),('weighted','ordinary_selected'),('ablation','matched_ablation')]:
        delta=[100*(ba(s,'tda_selected')-ba(s,model)) for s in people]
        # Enumerate the entire empirical paired bootstrap support as a separate interval check.
        support=sorted(sum(r)/4 for r in product(delta,repeat=4))
        boundaries=np.percentile([float(x) for x in support],[2.5,97.5])
        rows['cneuromod4','h1',m]=dict(delta_pp=sum(delta)/4,ci_low_pp=boundaries[0],ci_high_pp=boundaries[1])
    return rows

if __name__=='__main__':
    rows=verify(Path(sys.argv[1]))
    if len(sys.argv)>2:
        table={(row['cohort'],row['model'],row['comparator']):row for row in csv.DictReader(open(sys.argv[2]))}
    for key,v in rows.items():
        print(key,{name:round(float(val),8) for name,val in v.items()})
        if len(sys.argv)>2:
            for k,x in v.items():
                assert abs(float(x)-float(table[key][k]))<1e-9,(key,k,x,table[key][k])
