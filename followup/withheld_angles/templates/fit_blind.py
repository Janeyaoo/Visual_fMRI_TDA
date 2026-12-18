"""Fit arbitrary-gauge coordinates from anonymous rows of numeric matrices. No label/key input."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from ripser import ripser
from scipy.spatial.distance import pdist,squareform
from scipy.sparse.csgraph import connected_components
ROOT=Path(__file__).resolve().parent
def angle_only(x):
    d=squareform(pdist(x));ph=ripser(d,distance_matrix=True,maxdim=1,coeff=47,do_cocycles=True)
    h=ph['dgms'][1]
    if not len(h): raise ValueError('No H1 class')
    i0=np.argmax(h[:,1]-h[:,0]); b,e=h[i0].astype(float)
    g=d <= (b+e)/2; assert connected_components(g,directed=False)[0]==1
    ii,jj=np.nonzero(np.triu(g,1));co=np.zeros_like(d)
    for i,j,v in ph['cocycles'][1][i0]:
        if g[i,j]: co[i,j]=(int(v)+23)%47-23;co[j,i]=-co[i,j]
    for i,j in zip(ii,jj):
        k=g[i]&g[j]; assert not np.any(co[i,j]+co[j,k]+co[k,i])
    inc=np.zeros((len(ii),len(d)));inc[np.arange(len(ii)),ii]=-1;inc[np.arange(len(ii)),jj]=1
    raw=2*np.pi*np.linalg.lstsq(inc,co[ii,jj],rcond=None)[0];return raw,b,e,len(ii),len(h)
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def fit(inputs,out):
    out.mkdir(exist_ok=True,parents=True); coords=[];bars=[]
    for f in sorted(inputs.glob('*.npy')):
        x=np.load(f,allow_pickle=False)
        for seed in range(10):
            pi=np.random.default_rng(seed).permutation(len(x))
            t,b,e,nedges,ncls=angle_only(x[pi])
            bars.append(dict(matrix=f.stem,seed=seed,birth=b,death=e,lifetime=e-b,edges_at_midpoint=nedges,n_h1_bars=ncls))
            for k,v in zip(pi,t):coords.append(dict(matrix=f.stem,seed=seed,blind_index=k,raw_angle_rad=v))
    assert len(bars)==20 and len(coords)==320
    write(out/'raw_coordinates.csv',coords);write(out/'bars.csv',bars)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,default=ROOT/'blind_inputs');p.add_argument('--out',type=Path,default=ROOT/'blind_fit');a=p.parse_args();fit(a.inputs,a.out)
