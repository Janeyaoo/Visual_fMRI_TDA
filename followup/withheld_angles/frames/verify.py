"""Replay fit in an isolated directory without a label table; independently calculate phase association."""
import csv, itertools, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist,squareform
from scipy.sparse.csgraph import connected_components
from ripser import ripser
BASE=Path(__file__).resolve().parent
def read(p):
    with p.open() as f: return list(csv.DictReader(f))
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp)
    for p in ['frame_probe.py','PROTOCOL.md','shuffled_BOLD.npz']:shutil.copyfile(BASE/p,tmp/p)
    cmd=[sys.executable,str(tmp/'frame_probe.py'),'fit','--out',str(tmp)]
    subprocess.run(cmd,cwd=tmp,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},check=True)
    assert (tmp/'fit_status.csv').read_bytes()==(BASE/'fit_status.csv').read_bytes()
    with np.load(tmp/'raw_coordinates.npz') as a,np.load(BASE/'raw_coordinates.npz') as b:
        assert len(a.files)==len(b.files)==30 and all(np.allclose(a[k],b[k],atol=1e-11,equal_nan=True) for k in a)
status=read(BASE/'run_scores.csv'); assert len(status)==30
blob={};null={}
for r in read(BASE/'unblind_key.csv'):
    blob.setdefault(r['cloud'],{})[int(r['original_frame'])]=int(r['shuffled_row'])
with np.load(BASE/'raw_coordinates.npz') as coords,np.load(BASE/'association_nulls.npz') as null,np.load(BASE/'shuffled_BOLD.npz') as clouds:
    assert len(null.files)==17
    for r in status:
        k=r['cloud'];D=squareform(pdist(clouds[k]));dgm=ripser(D,distance_matrix=True,maxdim=1,coeff=47)['dgms'][1]
        b,d=dgm[np.argmax(dgm[:,1]-dgm[:,0])]
        assert abs(float(r['birth'])-b)<1e-6 and abs(float(r['death'])-d)<1e-6 and float(r['lifetime'])>0
        assert connected_components(D<=float(b+d)/2,directed=False)[0]==int(r['n_components_midpoint'])
        if r['usable']=='0':assert r['status']=='disconnected';continue
        y=coords[k][[blob[k][i] for i in range(80)]]
        phi=np.deg2rad((11.25+22.5*(np.arange(80)%16))*(-1 if r['direction']=='retmapclw' else 1))
        def R(x):return max(np.hypot(np.mean(np.cos(x+sg*y)),np.mean(np.sin(x+sg*y))) for sg in [-1,1])
        obs=R(phi);assert np.isclose(obs,float(r['R']),rtol=0,atol=1e-12)
        randomized=np.asarray(null[k])
        assert len(randomized)==999 and int((randomized>=obs-1e-12).sum())==int(r['exceed'])
        assert np.isclose((1+int(r['exceed']))/1000,float(r['p_cycle_shift']))
p=np.array([float(r['p_cycle_shift'] or 1) for r in status]);new=np.empty(30);indices=np.argsort(p);new[indices]=np.minimum(1,np.maximum.accumulate(p[indices]*np.arange(30,0,-1)))
assert sum(new<=.05)==15 and all(np.isclose(new[i],float(r['holm_30'] or 1)) for i,r in enumerate(status))
print('Verified isolated fit provided only shuffled matrices, all 30 intervals/graphs, 17 coordinates, 999-shift summaries and 30-comparison Holm adjustment.')
