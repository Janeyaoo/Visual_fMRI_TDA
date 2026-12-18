"""Score the saved label-blind coordinates *after* fitting; all signs/origins are descriptive alignments."""
from pathlib import Path
import argparse,csv,json
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def wrap(x): return np.angle(np.exp(1j*x))
def score(key,fit,out):
    keys=read(key);sc=read(fit/'raw_coordinates.csv');bar=read(fit/'bars.csv')
    by=[];summ=[];gaps=[];out.mkdir(exist_ok=True,parents=True)
    for m in ('A','B'):
        g=sorted([r for r in keys if r['matrix']==m],key=lambda r:float(r['stimulus_deg']));order=[int(r['blind_index']) for r in g];phi=np.deg2rad([float(r['stimulus_deg']) for r in g]);d0=None
        for seed in range(10):
            lookup={int(r['blind_index']):float(r['raw_angle_rad']) for r in sc if r['matrix']==m and int(r['seed'])==seed}
            t=np.array([lookup[k] for k in order]); circular_d=np.abs(wrap(t[:,None]-t[None,:]))
            if d0 is None:d0=circular_d.copy()
            p=np.array([np.mean(np.exp(1j*(phi-s*t))) for s in (1,-1)]);i=int(np.argmax(np.abs(p)));sgn=(1,-1)[i]; aligned=sgn*t+np.angle(p[i]);gap=np.rad2deg(wrap(np.roll(aligned,-1)-aligned))
            barrow=next(r for r in bar if r['matrix']==m and int(r['seed'])==seed)
            by.append(dict(matrix=m,rotation=g[0]['rotation'],seed=seed,**{k:float(barrow[k]) for k in ('birth','death','lifetime')},signed_choice=sgn,phase_alignment_R=abs(p[i]),posthoc_aligned_MAE_deg=np.rad2deg(np.mean(abs(wrap(phi-aligned)))),positive_gaps=int(np.sum(gap>1e-6)),tied_gaps=int(np.sum(abs(gap)<=1e-6)),negative_gaps=int(np.sum(gap < -1e-6)),winding=gap.sum()/360,min_step_deg=min(gap),max_step_deg=max(gap),pairwise_circular_dist_discrepancy_deg=np.rad2deg(np.max(abs(circular_d-d0)))))
            for k,r in enumerate(g):gaps.append(dict(matrix=m,seed=seed,from_stimulus_deg=r['stimulus_deg'],to_stimulus_deg=g[(k+1)%16]['stimulus_deg'],aligned_circular_step_deg=gap[k]))
        block=[r for r in by if r['matrix']==m];numeric=['lifetime','phase_alignment_R','posthoc_aligned_MAE_deg','positive_gaps','tied_gaps','negative_gaps','winding','pairwise_circular_dist_discrepancy_deg']
        summ.append(dict(matrix=m,rotation=g[0]['rotation'],permutations=len(block),**{k+x:f(r[k] for r in block) for k in numeric for x,f in [('_min',min),('_max',max)]}))
    write(out/'scores.csv',by);write(out/'adjacent_gaps.csv',gaps);write(out/'permutation_summary.csv',summ)
    print(json.dumps(summ,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--key',type=Path,default=ROOT/'evaluation/key.csv');p.add_argument('--fit',type=Path,default=ROOT/'blind_fit');p.add_argument('--out',type=Path,default=ROOT/'evaluation');a=p.parse_args();score(a.key,a.fit,a.out)
