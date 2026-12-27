"""Reproduce the lag, reversal and paired decoding analyses in Sections 4 and 5.
Run with Python 3.11 and supply the path to the extracted Visual_fMRI_TDA
directory. Uses regional measurements and archived locked wedge predictions.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import binomtest
if len(sys.argv) != 2:
    raise SystemExit('Usage: python geometry.py /path/to/Visual_fMRI_TDA')
root = Path(sys.argv[1])
out = Path('geometry_results')
out.mkdir(exist_ok=True)
endpoint_rows, reversal_rows = [], []
b = pd.read_csv(root/'tables/Table_B1.csv', dtype={'subject':str})
test = b.query('cohort=="heldout"').set_index('subject')
train = b.query('cohort=="discovery"').subject.tolist()
dirs = ['retmapclw','retmapccw','retmapexp','retmapcon']
def clean(p,d):
    base = 'rings/data' if d in dirs[2:] else 'visual/replication15'
    with np.load(root/base/'regional'/('sub-'+p)/(d+'.npz')) as a:
        y = a['roi'].astype(float)
        assert a['valid'].all() and y.shape==(90,162)
        x = np.column_stack([np.ones(90), np.arange(90), a['motion'], a['wm'], a['csf']])
    y = 100*(y/y.mean(0)-1)
    y -= x@np.linalg.lstsq(x,y,rcond=None)[0]
    return y-y.mean(1,keepdims=True)
def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)
def phase(t):
    from ripser import ripser
    from scipy.sparse.csgraph import connected_components
    pi=np.random.default_rng(20261208).permutation(16)
    d=cdist(t[pi],t[pi])
    ph=ripser(d,distance_matrix=True,coeff=47,maxdim=1,do_cocycles=True)
    bars=ph['dgms'][1].astype(float)
    k=np.argmax(bars[:,1]-bars[:,0])
    g=d<=bars[k].mean()
    assert connected_components(g,directed=False)[0]==1
    i,j=np.triu(g,1).nonzero()
    a=np.zeros_like(d)
    for u,v,c in ph['cocycles'][1][k]:
        if g[u,v]:
            a[u,v]=(int(c)+23)%47-23
            a[v,u]=-a[u,v]
    for u,v in zip(i,j):
        w=g[u]&g[v]
        assert np.all(a[u,v]+a[v,w]+a[w,u]==0)
    design=np.eye(16)[j]-np.eye(16)[i]
    return (2*np.pi*np.linalg.lstsq(design,a[i,j],rcond=None)[0])[np.argsort(pi)]
def result(a):
    a=np.array(a)
    k=int((a>0).sum())
    return f'median={np.median(a):.6f}, positive={k}/{len(a)}, sign p={binomtest(k,int((a!=0).sum())).pvalue:.6g}'
scans={(p,d):clean(p,d) for p in train+list(test.index) for d in dirs}
def frames(p,d,lag):
    start=2+lag//2
    return scans[p,d][start:start+80]
def endpoint(y):
    u=y.reshape(-1,16,162).mean(0)
    return (np.linalg.norm(u[0]-u[-1])-np.median(np.linalg.norm(np.diff(u,axis=0),axis=1)))/np.median(pdist(u))
print('Exploratory delay sensitivity. Raw p values, no lag selection.')
for lag in [4,6,8]:
    e=np.array([[endpoint(frames(p,d,lag)) for d in dirs] for p in test.index])
    delta=e[:,2:].mean(1)-e[:,:2].mean(1)
    if lag==6:
        np.testing.assert_allclose(delta,test.seam_ring_minus_wedge,atol=1e-8)
    for pid,value in zip(test.index,delta):
        endpoint_rows.append((pid,lag,'none',value))
    print(lag,'s, ring minus wedge E',result(delta))
    if lag != 6: continue
    for k in range(5):
        other=np.array([[endpoint(np.delete(frames(p,d,lag).reshape(5,16,-1),k,axis=0)) for d in dirs] for p in test.index])
        for pid,value in zip(test.index,other[:,2:].mean(1)-other[:,:2].mean(1)):
            endpoint_rows.append((pid,lag,str(k+1),value))
        print('  omit cycle',k+1,result(other[:,2:].mean(1)-other[:,:2].mean(1)))
print('Matched reversal controls (all refitted). Arc distances in degrees, within each coordinate.')
coords=pd.read_csv(root/'ring_phase/source_coordinates.csv')
for lag in [4,6,8]:
    print("delay",lag)
    scores={}
    for source,target in [dirs[2:],dirs[2:][::-1]]:
        t=unit(np.mean([unit(frames(p,source,lag).reshape(5,16,-1).mean(0)) for p in train],0))
        if lag==6:
            with np.load(root/'rings/decoding/results/frozen'/(source+'.npz')) as model:
                np.testing.assert_allclose(t,model['templates'],atol=1e-8)
        x=t-t.mean(0)
        u,s,_=np.linalg.svd(x,full_matrices=False)
        angles={
                'PCA':np.arctan2(u[:,1]*s[1],u[:,0]*s[0]),
                'step (labelled)':np.arange(16)*np.pi/8}
        angles['H1']=phase(t)
        if lag==6:
            orig=coords[coords.source==source].sort_values('step').coordinate_rad.to_numpy()
            np.testing.assert_allclose(np.exp(1j*orig),np.exp(1j*angles['H1']),atol=1e-7)
        for p in test.index:
            dist=cdist(unit(frames(p,target,lag)),t)
            k=dist.argsort(1)[:,:3]
            w=1/np.maximum(np.take_along_axis(dist,k,axis=1),1e-10)
            j=np.arange(80)%16
            for name,theta in angles.items():
                pred=(w*np.exp(1j*theta[k])).sum(1)
                assert np.min(abs(pred))>1e-9
                scores[name,p,source]=np.array([np.degrees(np.abs(np.angle(pred*np.exp(-1j*theta[r])))).mean() for r in [15-j,j]])
    for name in angles:
        a=np.array([np.mean([scores[name,p,d] for d in dirs[2:]],0) for p in test.index])
        if name=='H1' and lag==6:
            np.testing.assert_allclose(a,test[['radius_error_deg','phase_error_deg']],atol=1e-7)
        for pid,(radius,time) in zip(test.index,a):
            reversal_rows.append((pid,lag,name,radius,time))
        print(name,'radius vs time',a.mean(0),'time minus radius',result(a[:,1]-a[:,0]))

pd.DataFrame(endpoint_rows,columns=['ID','lag_s','omitted_cycle','ring_minus_wedge_E']).to_csv(out/'endpoint.csv',index=False)
pd.DataFrame(reversal_rows,columns=['ID','lag_s','coordinate','radius_deg','time_deg']).to_csv(out/'reversal.csv',index=False)

# Use the archived angle estimates to count correct predictions in each person.
base=root/'visual/replication15/results/unified/quadrants5to10'
p=pd.read_csv(base/'predictions.csv.gz',dtype={'subject':str})
assert len(p)==3200 and not p.duplicated(['subject','target','frame','model']).any()
def quadrant(a):
    return np.floor((a%(2*np.pi))/(np.pi/2)).astype(int)
p['correct']=quadrant(p.target_rad)==quadrant(p.pred_rad)
grp=p.groupby(['subject','target','model'])
assert (grp.size()==80).all()
hit=grp.correct.sum().unstack()
old=pd.read_csv(base/'individual_differences.csv',dtype={'subject':str}).set_index(['subject','target'])
np.testing.assert_allclose(hit.to_numpy()/80,old.loc[hit.index,hit.columns].to_numpy())
counts=hit.groupby('subject').sum()
assert counts.index.tolist()==test.index.tolist()
assert counts.H1_coordinate.sum()==1253 and counts.ROI_template.sum()==1290
counts['delta_hits']=counts.H1_coordinate-counts.ROI_template
counts['delta_pp']=100*counts.delta_hits/160
counts.to_csv(out/'locked.csv')
print(counts.to_string())
diff=counts.delta_pp.to_numpy()
boot=np.random.default_rng(20261219).choice(diff,(100000,len(diff))).mean(1)
print('Mean paired difference in percentage points and 95% percentile interval',diff.mean(),np.percentile(boot,[2.5,97.5]))
