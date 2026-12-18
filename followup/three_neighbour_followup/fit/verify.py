"""Independent array-based replay using NumPy. No fitting choices depend on held-out results."""
from pathlib import Path
from collections import defaultdict
import csv,gzip,json,math,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
def rows(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return list(csv.DictReader(f))
def quadrant(a):return np.floor(np.mod(np.rad2deg(a),360.)/90).astype(int)%4
def circular(a):return np.angle(np.exp(1j*a))
def close(a,b,tol=2e-11):np.testing.assert_allclose(a,b,atol=tol,rtol=0)
P=json.loads((ROOT/'fit.json').read_text())['parameters']
D=rows(ROOT/'inputs/discovery5_predictions.csv.gz')
T=rows(ROOT/'inputs/replication10_predictions.csv.gz')
F=rows(ROOT/'frame_predictions.csv.gz');H=rows(ROOT/'heldout_scores.csv')+rows(ROOT/'heldout_subject_scores.csv')
fs={(r['model'],r['method'],r['target'],r['subject'],int(r['frame'])):r for r in F}
hs={(r['model'],r['method'],r['target'],r['subject']):r for r in H}
assert len(fs)==12800 and len(hs)==264
disc=[]
for m,prms in P.items():
    stats=defaultdict(list)
    for d,s in prms.items():
        train=[r for r in D if r['model']==m and r['target']==d]
        p=np.array([float(r['pred_rad']) for r in train]); t=np.array([float(r['target_rad']) for r in train])
        delta=np.angle(np.exp(1j*(t-p)).mean());close(delta,s['delta'])
        opts=np.deg2rad(np.linspace(-11.25,11.25,91))
        counts=(quadrant(p[None,:]+opts[:,None])==quadrant(t[None,:])).sum(axis=1)
        j=min(np.flatnonzero(counts==counts.max()),key=lambda j:(abs(opts[j]-delta),abs(opts[j]),opts[j]))
        close(opts[j],s['grid_offset'])
        z=np.stack([np.cos(p),np.sin(p)],axis=1);center=z.mean(axis=0)
        b=np.linalg.lstsq(z-center,np.sin(t-p-delta),rcond=None)[0]
        b=b*min(1,0.5/np.linalg.norm(b))
        close([*center,*b],[s['mean_cos'],s['mean_sin'],s['beta_cos'],s['beta_sin']])
        # For clarity, discovery accuracy is in-sample for the calibration coefficients, though
        # the original discovery decoder angles are leave-one-person-out predictions.
        def four(x):
            v=np.stack([np.cos(x),np.sin(x)],axis=1)
            return {'raw':x,'mean':circular(x+delta),'accuracy_grid':circular(x+opts[j]),'phase_harmonic':circular(x+delta+(v-center)@b)}
        for k,y in four(p).items():
            disc.append(dict(model=m,method=k,target=d,hits=int((quadrant(y)==quadrant(t)).sum()),frames=len(y),MAE_deg=np.rad2deg(abs(circular(y-t))).mean()))
        target=[r for r in T if r['model']==m and r['target']==d]
        u=np.array([float(r['pred_rad']) for r in target]);truth=np.array([float(r['target_rad']) for r in target])
        for k,pred in four(u).items():
            hits=quadrant(pred)==quadrant(truth); errs=np.rad2deg(abs(circular(pred-truth)))
            for i,r in enumerate(target):
                person=r['subject']; a=fs[m,k,d,person,int(r['frame'])]
                close(circular(float(a['predicted_rad'])-pred[i]),0);assert bool(int(a['correct']))==hits[i]
                close(float(a['absolute_error_deg']),errs[i])
                for ss in (person,'all'):
                    for dd in (d,'both'):stats[k,dd,ss].append((hits[i],errs[i]))
    for (k,d,ss),vals in stats.items():
        a=hs[m,k,d,ss];v=np.array(vals)
        assert len(vals)==int(a['frames']) and int(v[:,0].sum())==int(a['hits'])
        close(100*v[:,0].mean(),float(a['accuracy_pct']));close(v[:,1].mean(),float(a['mae_deg']))
with (ROOT/'discovery_fit_descriptive.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=disc[0]);w.writeheader();w.writerows(disc)
print('Verified 4 fitted cells, all 12,800 predictions and 264 score rows.')
