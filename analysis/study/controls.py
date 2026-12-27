"""v6. Recompute post hoc controls from derived tables, with no image files.
Usage: python study/controls.py geometry_results reversal_results external/results checks
"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from scipy.stats import binomtest
g,r,c,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=True,parents=True)
def read(base,name):
    return pd.read_csv(base/(name+'.csv'),dtype={'ID':str,'person':str,'subject':str})
def save(data,name):
    pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
def sign(x):
    x=np.asarray(x)
    return binomtest(int((x>0).sum()),int((x!=0).sum())).pvalue
def interval(d):
    d=np.asarray(d)
    return np.percentile(np.random.default_rng(20261219).choice(d,(100000,len(d))).mean(1),[2.5,97.5])
W=read(g,'locked')
delta=(W.H1_coordinate-W.ROI_template)*100/160
assert len(delta)==10 and (W.delta_pp==delta).all()
low,high=interval(delta)
save([dict(mean_pp=delta.mean(),low=low,high=high,lower_n=(delta<0).sum(),
           equal_n=(delta==0).sum(),higher_n=(delta>0).sum())],'locked_summary')
E=read(g,'endpoint')
S=read(r,'by_person')
C=read(c,'people')
counts=read(c,'fits').groupby('lag').n.sum()
rows=[]
for lag in (4,6,8):
    e=E[(E.omitted_cycle=='none')&(E.lag_s==lag)]
    s=S[(S.lag_s==lag)&(S.coordinate=='H1')]
    b=C[(C.lag==lag)&(C.method=='H1')]
    assert len(s)==len(e)==10 and len(b)==4
    assert set(s.ID)==set(e.ID)==set(W.subject)
    x=e.ring_minus_wedge_E.to_numpy()
    a=s.time_minus_radius_deg.to_numpy()
    y=b.time_minus_radius.to_numpy()
    low,high=interval(a)
    rows.append(dict(lag_s=lag,median_E=np.median(x),positive_E=(x>0).sum(),raw_sign_p=sign(x),
                     SF_mean=a.mean(),SF_positive=(a>0).sum(),SF_low=low,SF_high=high,
                     CN_mean=y.mean(),CN_positive=(y>0).sum(),CN_frames=counts[lag]))
save(rows,'lag_summary')
print(pd.DataFrame(rows).round(5).to_string(index=False))
# Fixed assignment per training direction shared across all ten test participants.
N=1999
rng=np.random.default_rng(20261220)
K=read(r,'neighbours_6s')
T=read(r,'template_angles')
P=read(r,'by_direction')
ids=sorted(W.subject)
draws=[]
maps=[]
for tr,te in [('contraction','expansion'),('expansion','contraction')]:
    t=T[(T.lag_s==6)&(T.training==tr)&(T.coordinate=='H1')].sort_values('step')
    assert t.step.tolist()==list(range(1,17))
    z=np.exp(1j*t.angle_rad.to_numpy())
    idx=np.vstack([np.arange(16)]+[rng.permutation(16) for _ in range(N)])
    Z=z[idx]
    maps.extend([[tr,n,*(v+1)] for n,v in enumerate(idx)])
    byid=[]
    for pid in ids:
        a=K[(K.training==tr)&(K.ID==pid)].sort_values('frame')
        assert a.frame.tolist()==list(range(1,81))
        k=a[['k1','k2','k3']].to_numpy(dtype=int)-1
        w=a[['w1','w2','w3']].to_numpy()
        np.testing.assert_allclose(w.sum(1),1)
        j=a.step.to_numpy()-1
        pred=(Z[:,k]*w[None,:,:]).sum(-1)
        assert np.min(np.abs(pred))>1e-8
        # Both projected angle and reference angles use the same reassignment.
        def arc(q):
            return np.abs(np.angle(pred*Z[:,q].conj(),deg=True)).mean(1)
        err=np.column_stack([arc(15-j),arc(j)])
        original=P[(P.lag_s==6)&(P.training==tr)&(P.ID==pid)&(P.coordinate=='H1')]
        np.testing.assert_allclose(err[0],original[['radius_deg','time_deg']].to_numpy()[0],rtol=0,atol=1e-7)
        byid.append(err)
    draws.append(np.stack(byid,axis=1))
D=np.mean(draws,axis=0)
A=D[:,:,1]-D[:,:,0]
d=A.mean(1)
n=(A>0).sum(1)
save(pd.DataFrame(maps,columns=['training','draw']+['source_for_step_'+str(i) for i in range(1,17)]),'angle_maps')
save(dict(draw=np.arange(N+1),radius_deg=D[:,:,0].mean(1),time_deg=D[:,:,1].mean(1),
          advantage_deg=d,positive_of10=n,**{'ID_'+i:A[:,j] for j,i in enumerate(ids)}),'angle_draws')
q=np.percentile(d[1:],[2.5,50,97.5])
summary=dict(seed=20261220,N=N,observed=d[0],low=q[0],median=q[1],high=q[2],maximum=d[1:].max(),
             at_least_observed=(d[1:]>=d[0]).sum(),all_positive=(n[1:]==10).sum())
save([summary],'angle_summary')
print(summary)
