"""Exact participant-level sign tests on signed hit differences (all sign flips)."""
import csv,itertools,sys
from pathlib import Path
from fractions import Fraction
root=Path(__file__).resolve().parent
with (root/'fit/heldout_subject_scores.csv').open() as f:
 rows=list(csv.DictReader(f))
by={(r['model'],r['method'],r['subject']):int(r['hits']) for r in rows if r['target']=='both'}
people=sorted({s for m,t,s in by})
assert len(people)==10 and all(int(r['frames'])==160 for r in rows if r['target']=='both')
out=[]
for rule in ['accuracy_grid','phase_harmonic']:
 for m1,t1,m0,t0 in [('H1_coordinate',rule,'H1_coordinate','mean'),('ROI_template',rule,'ROI_template','mean'),('H1_coordinate',rule,'ROI_template',rule)]:
  ds=[by[m1,t1,s]-by[m0,t0,s] for s in people];total=sum(ds)
  observed=abs(total)
  exceed=sum(abs(sum(d*sg for d,sg in zip(ds,sign)))>=observed for sign in itertools.product((-1,1),repeat=len(ds)))
  out.append(dict(model_1=m1,rule_1=t1,model_0=m0,rule_0=t0,delta_hits=total,delta_accuracy_pp=total/16,improve=sum(v>0 for v in ds),tie=ds.count(0),worse=sum(v<0 for v in ds),p_exact=float(Fraction(exceed,2**len(people)))))
prev=0
for i,r in enumerate(sorted(out,key=lambda x:x['p_exact'])):
 prev=r['p_holm']=max(prev,min(1,(len(out)-i)*r['p_exact']))
with (root/'paired_tests.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=tuple(out[0]));w.writeheader();w.writerows(out)
for r in out:print(r)
