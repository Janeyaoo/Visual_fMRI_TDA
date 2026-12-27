"""Rebuild StudyForrest ring reversal results for Section 5.2 from regional arrays.

Usage: python reversal.py /path/to/Visual_fMRI_TDA --reference /path/to/reversal.csv
"""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from ripser import ripser

HERE = Path(__file__).resolve().parent
DIRECTIONS = {'expansion':'retmapexp','contraction':'retmapcon'}
LAGS = [4,6,8]
FEATURES = ['radius_deg','time_deg','time_minus_radius_deg']
KEY = ['ID','lag_s','coordinate']
STEPS = np.tile(np.arange(16),5)


def clean(path):
    with np.load(path, allow_pickle=False) as f:
        y = f['roi'].astype(float)
        assert y.shape == (90,162) and f['valid'].all() and np.isfinite(y).all()
        confounds = np.column_stack((np.ones(90), np.arange(90), f['motion'], f['wm'], f['csf']))
        names = f['labels'].astype(str)
    y = 100 * (y / y.mean(axis=0) - 1)
    y -= confounds @ np.linalg.lstsq(confounds, y, rcond=None)[0]
    return y - y.mean(axis=1,keepdims=True), names


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    assert (n>0).all()
    return x/n


def h1(template):
    order = np.random.default_rng(20261208).permutation(16)
    d = squareform(pdist(template[order]))
    ph = ripser(d, distance_matrix=True, maxdim=1, coeff=47, do_cocycles=True)
    bars = ph['dgms'][1].astype(float)
    k = (bars[:,1]-bars[:,0]).argmax()
    graph = d <= bars[k].mean()
    assert connected_components(graph, directed=False)[0]==1
    i,j = np.nonzero(np.triu(graph,1))
    cocycle = np.zeros_like(d)
    for x,y,b in ph['cocycles'][1][k]:
        if graph[x,y]:
            cocycle[x,y] = ((int(b)+23)%47)-23
            cocycle[y,x] = -cocycle[x,y]
    for x,y in zip(i,j):
        z = graph[x]&graph[y]
        assert (cocycle[x,y]+cocycle[y,z]+cocycle[z,x]==0).all()
    # Normal equations for least squares, with the additive constant fixed to zero mean.
    B = np.eye(16)[j]-np.eye(16)[i]
    theta = np.linalg.solve(B.T@B+np.ones((16,16))/16,B.T@cocycle[i,j])
    return np.exp(2j*np.pi*theta[np.argsort(order)])


def coordinates(T):
    X = T-T.mean(axis=0)
    values,vectors = np.linalg.eigh(X@X.T)
    assert values[-2]>values[-3] and values[-2]>0
    scores = vectors[:,[-1,-2]] * np.sqrt(values[[-1,-2]])
    pc = unit(scores)
    return {'H1': h1(T), 'PCA': pc[:,0]+1j*pc[:,1],
            'step (labelled)': np.exp(2j*np.pi*np.arange(16)/16)}


def arc(z,a):
    return np.abs(np.angle(z*np.conj(a),deg=True))


def run(root,reference,out):
    out.mkdir(exist_ok=True,parents=True)
    source_files = {}
    def tracked(name):
        path = root/name
        source_files[name] = sha256(path.read_bytes()).hexdigest()
        return path
    split = pd.read_csv(tracked('tables/Table_B1.csv'),dtype={'subject':str})
    train = split.loc[split.cohort=='discovery','subject'].tolist()
    test = split.loc[split.cohort=='heldout','subject'].tolist()
    assert len(train)==5 and len(test)==10 and len(set(test+train))==15
    signals, names = {}, None
    for person in train+test:
        for direction,run_id in DIRECTIONS.items():
            arr,parcels = clean(tracked(f'rings/data/regional/sub-{person}/{run_id}.npz'))
            if names is not None: assert np.array_equal(names,parcels)
            names = parcels
            signals[person,direction] = arr
    blocks, angles, neighbours = [], [], []
    for lag in LAGS:
        start = (4+lag)//2
        window = {k:y[start:start+80] for k,y in signals.items()}
        for training,testing in [('contraction','expansion'),('expansion','contraction')]:
            avg = [window[p,training].reshape(5,16,162).mean(axis=0) for p in train]
            T = unit(unit(np.stack(avg)).mean(axis=0))
            coord = coordinates(T)
            for method,z in coord.items():
                for step,angle in enumerate(np.angle(z),1):
                    angles.append((lag,training,method,step,angle))
            for person in test:
                x = unit(window[person,testing])
                distances = np.linalg.norm(x[:,None,:]-T[None,:,:],axis=2)
                k = np.argsort(distances,axis=1)[:,:3]
                weight = 1/np.maximum(np.take_along_axis(distances,k,axis=1),1e-10)
                weight /= weight.sum(axis=1,keepdims=True)
                if lag == 6:
                    for f in range(80):
                        neighbours.append((training,person,f+1,1+int(STEPS[f]),*(k[f]+1),*weight[f]))
                for method,z in coord.items():
                    pred = (z[k]*weight).sum(axis=1)
                    assert (np.abs(pred)>1e-8).all()
                    blocks.append(pd.DataFrame(dict(ID=person,lag_s=lag,coordinate=method,
                        training=training,testing=testing,cycle=1+np.arange(80)//16,
                        step=1+STEPS,equal_radius_step=16-STEPS,equal_time_step=STEPS+1,
                        radius_deg=arc(pred,z[15-STEPS]),time_deg=arc(pred,z[STEPS]))))
    frames = pd.concat(blocks,ignore_index=True)
    frames['time_minus_radius_deg'] = frames.time_deg-frames.radius_deg
    group = frames.groupby(KEY+['testing','training'])
    assert len(group)==180 and group.size().eq(80).all()
    by_direction = group[FEATURES].mean().reset_index()
    both = by_direction.groupby(KEY)[FEATURES].mean().reset_index()
    assert len(both)==90 and (both.time_minus_radius_deg>0).all()

    # Verify the unrounded 1,600 opposite-direction six-second estimates frame by frame.
    old = pd.read_csv(tracked('ring_phase/frames.csv.gz'),dtype={'subject':str})
    old = old.loc[old.transfer=='opposite'].rename(columns={'subject':'ID','target':'testing',
              'radius_error_deg':'radius_deg','phase_error_deg':'time_deg'})
    old.testing = old.testing.map({v:k for k,v in DIRECTIONS.items()})
    order = ['ID','testing','cycle','step']
    six = frames.query('lag_s == 6 and coordinate == "H1"')
    def discrepancy(u,v,k):
        x,y = [t.set_index(k).sort_index()[FEATURES[:2]] for t in [u,v]]
        assert x.index.equals(y.index) and x.index.is_unique
        np.testing.assert_allclose(x,y,atol=1e-7,rtol=0)
        return float(np.abs(x-y).to_numpy().max())
    report = {'training_ids':train,'test_ids':test,
              'number_of_held_out_frames_per_lag':1600,
              'six_second_H1_framewise_max_abs_diff_deg':discrepancy(six,old,order)}
    if reference:
        ref = pd.read_csv(reference,dtype={'ID':str})
        report['geometry_reversal_csv_sha256'] = sha256(reference.read_bytes()).hexdigest()
        report['geometry_all_90_paired_values_max_abs_diff_deg'] = discrepancy(both,ref,KEY)
    report['input_sha256'] = source_files
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    pd.DataFrame(angles,columns=['lag_s','training','coordinate','step','angle_rad']).to_csv(
        out/'template_angles.csv', index=False)
    pd.DataFrame(neighbours,columns=['training','ID','frame','step','k1','k2','k3',
        'w1','w2','w3']).to_csv(out/'neighbours_6s.csv',index=False)
    frames.to_csv(out/'frame_errors.csv.gz',compression={'method':'gzip','mtime':0},index=False)
    by_direction.to_csv(out/'by_direction.csv', index=False)
    both.to_csv(out/'by_person.csv',index=False)
    full = pd.concat([by_direction,both.assign(testing='both')],ignore_index=True)
    g = full.groupby(['lag_s','coordinate','testing'])
    summary = g[FEATURES].mean()
    summary['n_radius_closer'] = g.time_minus_radius_deg.apply(lambda a:int((a>0).sum()))
    summary['smallest_difference_deg'] = g.time_minus_radius_deg.min()
    summary.to_csv(out/'summary.csv')
    print(summary.round(3).to_string())
    print({k:v for k,v in report.items() if 'diff' in k})

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('--reference',type=Path)
    ap.add_argument('--out',type=Path,default=HERE/'data')
    args=ap.parse_args()
    run(args.root,args.reference,args.out)
