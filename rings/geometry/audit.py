"""Independent post-run checks. Checks only the explicitly requested stage, never changes results."""
from pathlib import Path
import argparse, sys, json, hashlib
from math import comb
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, squareform
from ripser import ripser
from geometry import T, COHORTS, HERE

def sha(file): return hashlib.sha256(file.read_bytes()).hexdigest()
def h1(d):
    a=ripser(d,distance_matrix=True,maxdim=1)['dgms'][1]
    return max([0., *[float(e-s) for s,e in a]])
def check(stage,out,wedge_root=None,ring_root=None):
    p=out/stage; c=json.loads((p/'complete.json').read_text()); subs=COHORTS[stage]; n=len(subs)
    assert c['people']==list(subs) and c['stage']==stage
    for f,expected in c['outputs'].items(): assert sha(p/f)==expected
    scan=pd.read_csv(p/'scans.csv',dtype={'subject':str}).set_index(['subject','task'])
    qc=pd.read_csv(p/'scan_qc.csv',dtype={'subject':str}).set_index(['subject','task'])
    pairs=pd.read_csv(p/'participant_pairs.csv',dtype={'subject':str}).set_index('subject')
    summary=pd.read_csv(p/'paired_summary.csv').set_index('metric')
    edges=pd.read_csv(p/'observed_pair_distances.csv.gz',dtype={'subject':str})
    shifts=np.load(p/'shifts.npz')['shifts']
    hs=np.load(p/'h1_null.npz')['statistics']
    assert shifts.shape==(1000,4,n,5) and hs.shape==(1000,4,n+1)
    assert np.max(shifts[0])==0 and shifts[1:].min()==0 and shifts[1:].max()==15
    maxedges=0.; maxh=0.; nel=0
    groups={}
    for d,t in enumerate(T):
        mats=[]
        for i,s in enumerate(subs):
            root = wedge_root if d<2 else ring_root
            file = (root / ('sub-'+s) / (t+'.npz')) if root else Path(qc.at[(s,t),'source'])
            assert sha(file)==qc.at[(s,t),'sha256']
            with np.load(file,allow_pickle=False) as z:
                m=np.array([int(v) for v in qc.at[(s,t),'mask_idx_zero_based'].split('|')])
                raw=np.asarray(z['roi'][:,m],float)
                conf=np.column_stack([np.ones(90),np.arange(90),z['motion'],z['wm'].ravel(),z['csf'].ravel()])
                scaled=100*(raw/raw.mean(axis=0)-1)
                sig=(scaled-conf@(np.linalg.lstsq(conf,scaled,rcond=None)[0]))[5:85]
            sig-=sig.mean(axis=1,keepdims=True); norm=np.median(cdist(sig,sig)[np.triu_indices(80,1)])
            np.testing.assert_allclose(norm,qc.at[(s,t),'run_scale_80frames'],rtol=1e-12,atol=1e-12)
            signal=(sig/norm).reshape(5,16,-1)
            el=edges[(edges.subject==s)&(edges.task==t)].sort_values(['first_bin','second_bin']).distance.to_numpy()
            assert len(el)==120
            for b in (0,1,251,999):
                cloud=sum(np.roll(block,-int(shift),axis=0) for block,shift in zip(signal,shifts[b,d,i]))/5
                mat=cdist(cloud,cloud); got=h1(mat); maxh=max(maxh,abs(got-hs[b,d,i])); nel+=1
                np.testing.assert_allclose(got,hs[b,d,i],atol=1e-6,rtol=0)
                if not b:
                    orig=squareform(el)
                    dif=float(np.max(np.abs(mat-orig)))
                    maxedges=max(maxedges,dif); assert dif<1e-10
                    mats.append(mat)
            row=scan.loc[(s,t)]
            assert (1+(hs[1:,d,i]>=hs[0,d,i]).sum())/1000 == row.perm_p_upper
            sm=(orig[0,15]-np.median(np.diag(orig,k=1)))/np.median(el)
            np.testing.assert_allclose(sm,row.seam_index,rtol=1e-12,atol=1e-12)
        group=np.mean(mats,axis=0); np.testing.assert_allclose(h1(group),hs[0,d,n],atol=1e-6,rtol=0)
        assert len(edges[(edges.subject=='group_RDM')&(edges.task==t)])==120
    for i,s in enumerate(subs):
        for key,col,sgn in [('h1_wedge_minus_ring','observed',1),('seam_ring_minus_wedge','seam_index',-1)]:
            v=[scan.at[(s,t),col] for t in T]; diff=sgn*(sum(v[:2])-sum(v[2:]))/2
            np.testing.assert_allclose(pairs.at[s,key],diff,atol=1e-14,rtol=1e-12)
    for key in summary.index:
        v=pairs[key].dropna().to_numpy(); n1=(v>0).sum(); n2=(v<0).sum(); ni=n1+n2
        pvalue=min(1.,2*sum(comb(ni,j) for j in range(min(n1,n2)+1))/2**ni) if ni else 1.
        assert abs(summary.at[key,'p_exact_two_sided']-pvalue)<1e-12
    return dict(stage=stage,subjects=list(subs),verified_num_input_files=n*4,
       verified_distinct_observed_person_distances=n*4*120,verified_full_null_upper_p=n*4,
       independent_signal_to_held_shift_examples=nel,max_independent_edge_error=maxedges,max_independent_H1_error=maxh,
       verified_two_paired_median_sign_tests=True,hashes_checked=True)
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('stage',choices=['discovery','heldout']); a.add_argument('--out',default=HERE/'results',type=Path)
    a.add_argument('--wedge',type=Path); a.add_argument('--ring',type=Path)
    args=a.parse_args(); result=check(args.stage,args.out,args.wedge,args.ring)
    print(json.dumps(result)); (args.out/(args.stage+'_independent_audit.json')).write_text(json.dumps(result,indent=2)+'\n')
