"""Independent checks of the supplied deterministic sweeps and the sensitivity grid."""
from itertools import combinations
from math import exp, factorial
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.integrate import quad


def longest(d):
    """Reduce the filtered boundary matrix over F2 directly, through triangles."""
    faces = []
    for dim in [0,1,2]:
        for vertices in combinations(range(len(d)),dim+1):
            diameter = max((d[i,j] for i,j in combinations(vertices,2)),default=0.)
            faces.append((diameter,dim,vertices))
    faces.sort()
    idx, pivots, lifespan = {}, {}, 0.
    for n,(value,dim,vertices) in enumerate(faces):
        idx[vertices] = n
        if not dim:
            continue
        col = {idx[f] for f in combinations(vertices,dim)}
        while col and max(col) in pivots:
            col ^= pivots[max(col)]
        if col:
            k = max(col)
            pivots[k] = col
            if dim==2:
                lifespan = max(lifespan,value-faces[k][0])
    return lifespan


def densities(t):
    return exp(-t)*(t**5/factorial(5)-t**15/(6*factorial(15)))


def check(out, export_bounds=None):
    bounds = []
    # Integrate with quadrature independently of the incomplete-gamma implementation.
    k = pd.read_csv(out/'kernel.csv')
    weights = [quad(densities,max(0,2*j-1),min(32,2*j+1))[0] for j in range(17)]
    weights = weights/np.sum(weights)
    np.testing.assert_allclose(k.weight,weights,atol=1e-12)
    cs = pd.read_csv(out/'centroids.csv.gz')
    base = pd.read_csv(out/'noiseless.csv')
    assert len(base)==60 and len(cs)==60*2*16
    j = np.arange(16)
    distance = abs(j[:,None]-j)
    neighbours = (distance==1)|(distance==15)
    other = (distance>1)&(distance<15)
    for row in base.itertuples():
        part = cs[(cs.axis==row.axis)&(cs.width==row.width)&(cs.response==row.response)&(cs.lag_s==row.lag_s)]
        clouds = []
        for direction in ['up','down']:
            sub = part[part.direction==direction].sort_values('step')
            pos = j if direction=='up' else j[::-1]
            assert np.array_equal(sub.position,pos)
            expected = np.zeros((16,16))
            h = {'direct':[1.], 'delay':[0.,0.,0.,1.], 'hrf':weights}[row.response]
            for lag,weight in enumerate(h):
                delta = abs(pos[(j + row.lag_s//2 - lag)%16,None]-j)
                if row.axis=='circle':
                    delta = np.minimum(delta,16-delta)
                expected += weight*np.exp(-delta**2/(2*row.width**2))
            expected -= expected.mean(axis=1,keepdims=True)
            z = sub[[f'x{i}' for i in j]].to_numpy()
            np.testing.assert_allclose(z,expected,atol=1e-12)
            full = np.tile(z,(5,1))
            d = np.linalg.norm(full[:,None,:]-full[None,:,:],axis=-1)
            a = np.median(d[np.triu_indices(80,1)])
            d = d[:16,:16]/a
            E = (d[0,15]-np.median(np.diagonal(d,offset=1)))/np.median(d[np.triu_indices(16,1)])
            ref = [row.scale,row.L,row.E,row.adj_max,row.other_min]
            values = [a,longest(d),E,max(d[neighbours]),min(d[other])]
            np.testing.assert_allclose(values,ref,atol=3e-7,rtol=0)
            A = d[neighbours].max()
            B2 = d[other].min()
            B6 = d[(distance>=6)&(distance<=10)].min()
            lower2 = max(0.,B2-A)
            lower6 = max(0.,B6-A)
            assert lower2 <= lower6 <= row.L + 3e-7
            bounds.append(dict(axis=row.axis,width=row.width,response=row.response,
                lag_s=row.lag_s,direction=direction,A=A,B2=B2,B6=B6,
                lower2=lower2,lower6=lower6,L=values[1]))
            clouds.append(z)
        time,position = (np.linalg.norm(clouds[0]-m,axis=1).mean()/row.scale for m in [clouds[1],clouds[1][::-1]])
        np.testing.assert_allclose([time,position,time-position],[row.time,row.position,row.delta],atol=1e-12)
    if export_bounds is not None:
        pd.DataFrame(bounds).to_csv(export_bounds,index=False)
    else:
        archived = pd.read_csv(out/'bounds.csv')
        pd.testing.assert_frame_equal(archived,pd.DataFrame(bounds),rtol=0.,atol=1e-12)
    print('Confirmed kernel quadrature, centroids, scaling, endpoints, adjacency bounds,')
    print('F2 matrix-reduction lifetimes and reversal in all 60 noiseless settings.')
    draws = pd.read_csv(out/'draws.csv.gz')
    g = ['axis','width','response','lag_s','noise']
    summary = pd.read_csv(out/'sensitivity.csv').set_index(g)
    assert len(draws)==7740 and len(summary)==180
    assert not draws.duplicated(g+['draw']).any()
    assert np.isfinite(draws.select_dtypes('number')).all().all()
    for key, sub in draws.groupby(g):
        target=summary.loc[key]
        assert len(sub)==target.draws==(64 if key[-1] else 1)
        for name in ['L','E','gap','time','position','delta']:
            assert np.isclose(np.median(sub[name]),target[name],atol=1e-12)
        for name in ['L','E','delta']:
            for pct in [5,95]:
                assert np.isclose(np.percentile(sub[name],pct),target[f'{name}_q{pct:02}'],atol=1e-12)
        for name in ['L','delta']:
            assert int((sub[name]>0).sum())==int(target[f'{name}_positive'])
    print('Confirmed all 7,740 measurements and 180 grid summaries.')
    filt = draws.query("axis=='interval' and response=='hrf' and noise>0")
    assert len(filt)==1152
    print('Smaller position distance, noisy filtered interval',int((filt.delta>0).sum()),'of',len(filt))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--export-bounds',type=Path,
                   help='Save a new bounds table instead of checking the archived table.')
    args=p.parse_args()
    check(args.data,args.export_bounds)
