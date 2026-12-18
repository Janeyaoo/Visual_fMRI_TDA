"""Locked StudyForrest paired ring/wedge geometry, using source functions from the wedge study.
No cohort other than the stage selected on the command line is read. See README.md.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import platform
import sys
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import binom, binomtest
from ripser import ripser
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'vendor'/'visual'/'replication15'))
import inference15 as orig
COHORTS={'discovery':orig.DISCOVERY,'heldout':orig.TEST}
T = ['retmapclw','retmapccw','retmapexp','retmapcon']
NP = 999
NBOOT = 9999
WEDGE_SEED, RING_SEED, BOOT_SEED = 20261201, 20261204, 20261205
I, J = np.triu_indices(16,1)
INTERNAL = np.where(J-I==1)[0]; WRAP = int(np.flatnonzero((I==0)&(J==15))[0])
DEF_WEDGE=HERE.parents[1] / 'visual/replication15/regional'
DEF_RING=HERE.parent/'data'/'regional'

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def lock_files():
    return [HERE/'geometry.py', HERE/'protocol_source.md', HERE/'README.md', HERE/'requirements.txt',
            *sorted((HERE/'vendor').glob('visual/*/*.py')), *sorted((HERE/'reference').glob('*.csv'))]
def verify_lock():
    frozen=json.loads((HERE/'release_sha256.json').read_text())
    actual={str(p.relative_to(HERE)):digest(p) for p in lock_files()}
    assert actual==frozen, 'Geometry protocol or source has changed since freeze.'
    return digest(HERE/'release_sha256.json')

def unitdat(scan, mask):
    data=scan.residual[:,mask]
    data=data-data.mean(axis=1, keepdims=True)
    scale=float(np.median(pdist(data)))
    if not np.isfinite(scale) or scale<=0: raise ValueError('invalid full scan scale')
    return (data/scale).reshape(5,16,-1),scale

def longest(edges):
    d=ripser(squareform(edges),distance_matrix=True,maxdim=1)['dgms'][1]
    if d.size and not np.isfinite(d[:,1]).all(): raise ValueError('nonfinite H1 in full finite metric VR')
    return np.max(d[:,1]-d[:,0],initial=0.).item()

def seam(edges):
    med=float(np.median(edges)); internal=float(np.median(edges[INTERNAL])); wrap=float(edges[WRAP])
    return (wrap-internal)/med if med>0 else np.nan, wrap, internal, med

def per_scan(arg):
    x, shifts = arg
    e=np.empty((NP+1,120)); h=np.empty(NP+1)
    for b in range(NP+1):
        cloud = orig.ring.phase_clouds([x],[shifts[b]])[0]
        e[b]=orig.ring.geometry(cloud)
        h[b]=longest(e[b])
    return e, h

def permrecord(dis):
    exc=int((dis[1:]>=dis[0]).sum())
    return dict(observed=float(dis[0]),null_median=np.median(dis[1:]),null_q95=np.quantile(dis[1:],.95),
                exceed=exc,perm_p_upper=(1+exc)/(NP+1))

def compare(diff):
    # Distribution-free CI for a population median with independent participants.
    y=np.sort(np.asarray(diff,float))
    y=y[np.isfinite(y)]
    n=len(y)
    if n==0: return dict(n_usable=0)
    pos=int((y>0).sum()); neg=int((y<0).sum()); nt=pos+neg
    ci_ks=[k for k in range(1,1+n//2) if 2*binom.cdf(k-1,n,.5)<=.05]
    k=ci_ks[-1] if ci_ks else 0
    ci=(y[k-1],y[-k]) if k else (-np.inf,np.inf)
    coverage=1-2*binom.cdf(k-1,n,.5) if k else 1.
    boot=np.random.default_rng(BOOT_SEED).choice(y,size=(NBOOT,n),replace=True)
    bi=np.quantile(np.median(boot,axis=1),[.025,.975])
    return dict(n_usable=n,median=np.median(y),mean=y.mean(),min=y.min(),max=y.max(),
        positive=pos,zero=n-nt,negative=neg,p_exact_two_sided=binomtest(pos,nt,.5).pvalue if nt else 1.,
        median_exact_ci_low=ci[0],median_exact_ci_high=ci[1],median_ci_guaranteed_coverage=coverage,
        median_ci_order_statistic_k=k,median_bootstrap_low_descriptive=bi[0],median_bootstrap_high_descriptive=bi[1])
def draw_shifts(n):
    rngs=[np.random.default_rng(seed) for seed in (WEDGE_SEED,RING_SEED)]
    ss=np.zeros((NP+1,4,n,5),np.uint8)
    for b in range(1,NP+1):
        for d in range(4):
            ss[b,d]=rngs[d//2].integers(16,size=(n,5))
    return ss

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['discovery','heldout']); ap.add_argument('--wedge',type=Path,default=DEF_WEDGE)
    ap.add_argument('--ring',type=Path,default=DEF_RING)
    ap.add_argument('--jobs',type=int,default=3); ap.add_argument('--out',type=Path,default=HERE/'results')
    a=ap.parse_args(); lock=verify_lock(); people=COHORTS[a.stage]; n=len(people)
    dest=a.out/a.stage; dest.mkdir(exist_ok=True,parents=True)
    if (dest/'complete.json').exists(): raise RuntimeError('Completed output already exists. Use a new --out for reruns.')
    ref=pd.read_csv(HERE/'reference'/('wedge_'+a.stage+'_summary.csv'),dtype={'subject':str})
    ref=ref[ref.metric.eq('fullrun_scaled_h1')].set_index(['subject','direction'])
    runs={}; qc=[]; orig_checks=[]; atlas_labels=None
    ss=draw_shifts(n)
    for s in people:
        scans=[orig.from_regional(a.wedge if d<2 else a.ring,s,t) for d,t in enumerate(T)]
        if atlas_labels is None: atlas_labels=scans[0].labels
        assert all(v.labels==atlas_labels for v in scans)
        mask=np.logical_and.reduce([sc.valid for sc in scans])
        if mask.sum()<8: raise ValueError(f'{s}: fewer than eight common measured parcels')
        for d,(t,sc) in enumerate(zip(T,scans)):
            x,scale=unitdat(sc,mask)
            runs[s,t]=x
            qc.append(dict(subject=s,task=t,available=int(sc.valid.sum()),shared_all4=int(mask.sum()),
                mask_idx_zero_based='|'.join(map(str,np.flatnonzero(mask))),run_scale_80frames=scale,
                mean_fd=sc.mean_fd,max_fd=sc.max_fd,source=sc.source,sha256=sc.digest))
            if d<2:
                original_mask=scans[0].valid & scans[1].valid
                x2,_=unitdat(sc,original_mask)
                observed2=orig.ring.metrics(orig.ring.geometry(x2.mean(axis=0)))[0]
                expect=ref.at[(s,t),'observed']
                np.testing.assert_allclose(observed2,expect,rtol=0.,atol=1e-7)
                orig_checks.append(dict(subject=s,task=t,original_mask_rois=int(original_mask.sum()),
                    matched_four_mask_rois=int(mask.sum()),archive=expect,recomputed_original=observed2,
                    abs_error=abs(observed2-expect),four_run_mask_equal=bool(np.array_equal(mask,original_mask))))
    np.savez_compressed(dest/'shifts.npz',shifts=ss,subjects=people,tasks=T,axes=['iteration','task','subject','cycle'])
    pd.DataFrame(qc).to_csv(dest/'scan_qc.csv',index=False)
    pd.DataFrame(orig_checks).to_csv(dest/'archive_wedge_verification.csv',index=False)
    obsrows=[]; pairs=[]; edge_rows=[]
    all_h=np.empty((NP+1,4,n+1))
    observed_edges=np.empty((4,n+1,120))
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for d,t in enumerate(T):
            results=list(ex.map(per_scan,[(runs[s,t],ss[:,d,i]) for i,s in enumerate(people)]))
            group=np.mean([r[0] for r in results],axis=0)
            results.append((group,np.asarray([longest(z) for z in group])))
            for i,(s,(edges,h)) in enumerate(zip([*people,'group_RDM'],results)):
                observed_edges[d,i]=edges[0]
                all_h[:,d,i]=h
                se,wrap,it,med=seam(edges[0])
                obsrows.append(dict(subject=s,task=t,stimulus='wedge' if d<2 else 'ring',
                    **permrecord(h),seam_index=se,first_last_distance=wrap,internal_adjacent_median=it,all_pair_median=med))
                edge_rows.extend([dict(subject=s,task=t,first_bin=i1+1,second_bin=i2+1,distance=di) for i1,i2,di in zip(I,J,edges[0])])
    for i,s in enumerate(people):
        hs=all_h[0,:,i]
        es=np.asarray([seam(observed_edges[d,i])[0] for d in range(4)])
        pairs.append(dict(subject=s,h1_wedge=hs[:2].mean(),h1_ring=hs[2:].mean(),h1_wedge_minus_ring=hs[:2].mean()-hs[2:].mean(),
              seam_wedge=es[:2].mean(),seam_ring=es[2:].mean(),seam_ring_minus_wedge=es[2:].mean()-es[:2].mean()))
    part=pd.DataFrame(pairs)
    summary=[dict(metric=key,role=role,n_planned=n,**compare(part[key])) for key,role in
             [('h1_wedge_minus_ring','primary'),('seam_ring_minus_wedge','explanatory')]]
    pd.DataFrame(obsrows).to_csv(dest/'scans.csv',index=False)
    pd.DataFrame(edge_rows).to_csv(dest/'observed_pair_distances.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    part.to_csv(dest/'participant_pairs.csv',index=False)
    pd.DataFrame(summary).to_csv(dest/'paired_summary.csv',index=False)
    np.savez_compressed(dest/'h1_null.npz',statistics=all_h,subjects=[*people,'group_RDM'],tasks=T,
                        axes=['iteration','task','subject_or_group_RDM'])
    with (dest/'complete.json').open('w') as f:
        json.dump(dict(stage=a.stage,people=people,subject_count=n,permutations=NP,wedge_seed=WEDGE_SEED,
            ring_seed=RING_SEED,bootstrap_seed=BOOT_SEED,platform=platform.platform(),python=sys.version,
            versions={k:version(k) for k in ['numpy','nibabel','scipy','ripser','pandas','scikit-learn','persim']},
            lock_sha256=lock,verified_original_wedge_values=len(orig_checks),
            outputs={p.name:digest(p) for p in sorted(dest.iterdir()) if p.name!='complete.json'}),f,indent=2)
    print(pd.DataFrame(summary)[['metric','n_usable','median','positive','zero','p_exact_two_sided','median_exact_ci_low','median_exact_ci_high']].to_string(index=False),flush=True)
if __name__=='__main__': main()
