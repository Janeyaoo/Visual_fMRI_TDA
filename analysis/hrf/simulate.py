"""Periodic feedforward response simulation for the manuscript supplement."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ripser import ripser
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.special import gammainc

N, CYCLES, SEED, REPEATS = 16, 5, 20261219, 64
J = np.arange(N)
ORDER = np.stack([J, J[::-1]])
CIRC = np.minimum(abs(J[:, None] - J), N - abs(J[:, None] - J))


def kernel():
    """Continuous double gamma on [0,32], binned at the midpoint of each step."""
    edges = np.r_[0., np.arange(1, 32, 2), 32.]
    cdf = gammainc(6, edges) - gammainc(16, edges) / 6.
    h = np.diff(cdf)/cdf[-1]
    assert np.isclose(h.sum(), 1)
    return pd.DataFrame(dict(k=np.arange(17), left_s=edges[:-1],
                             right_s=edges[1:], weight=h))


def driven(axis, width):
    d = abs(ORDER[:, :, None]-J)
    if axis == 'circle':
        d = np.minimum(d, N-d)
    return np.exp(-0.5 * (d / width)**2)


def observe(x, response, h):
    if response == 'direct':
        return x
    if response == 'delay':
        return np.roll(x, 3, axis=1)
    assert response == 'hrf'
    return sum(w * np.roll(x, k, axis=1) for k, w in enumerate(h))


def geometry(x):
    """x shape is (2 directions, 80 frames, 16 channels)."""
    z = x - x.mean(axis=-1, keepdims=True)
    mu = z.reshape(2, CYCLES, N, N).mean(axis=1)
    scales = np.array([np.median(pdist(run)) for run in z])
    pooled = []
    for m, a in zip(mu, scales):
        d = squareform(pdist(m)) / a
        bars = ripser(d, distance_matrix=True, maxdim=1, coeff=2)['dgms'][1]
        lengths = np.diff(bars.astype(float), axis=1).ravel()
        assert np.isfinite(lengths).all()
        L = lengths.max(initial=0.)
        E = (d[0,-1] - np.median(np.diag(d, 1))) / np.median(d[np.triu_indices(N,1)])
        A, B = d[CIRC==1].max(), d[CIRC>1].min()
        assert L+1e-6 >= B-A
        pooled.append([a,L,E,A,B])
    a,L,E,A,B = np.mean(pooled,axis=0)
    d = cdist(mu[0],mu[1])/a
    time = np.diag(d).mean()
    position = np.diag(d[:,::-1]).mean()
    stats = dict(scale=a,L=L,E=E,adj_max=A,other_min=B,gap=B-A,
                 time=time,position=position,delta=time-position)
    return stats, mu, scales


def run(out, noiseless_only=False):
    out.mkdir(parents=True, exist_ok=True)
    h = kernel()
    h.to_csv(out/'kernel.csv', index=False)
    rng = np.random.default_rng(SEED)
    eps = rng.standard_normal((REPEATS,2,N*CYCLES+4,N))
    records, centroids = [], []
    for width in [1,2,3]:
        for axis in ['circle','interval']:
            x = driven(axis, width)
            for response in ['direct','delay','hrf']:
                trace = observe(x,response,h.weight.to_numpy())
                y = np.tile(trace,(1,CYCLES+1,1))[:,:N*CYCLES+4,:]
                for noise in ([0.] if noiseless_only else [0.,0.1,0.25]):
                    for draw in range(REPEATS if noise else 1):
                        z = y + noise*eps[draw]
                        for lag in ([0,4,6,8] if response=='direct' else [4,6,8]):
                            meta = dict(axis=axis,width=width,response=response,lag_s=lag)
                            stats,mus,scales = geometry(z[:,lag//2:lag//2+N*CYCLES])
                            records.append(dict(**meta,noise=noise,draw=draw,**stats))
                            if noise == 0:
                                for direction,(m,a) in enumerate(zip(mus,scales)):
                                    for step, values in enumerate(m):
                                        channels = {f'x{i}':v for i,v in enumerate(values)}
                                        centroids.append(dict(**meta,direction=['up','down'][direction],
                                            step=step,position=ORDER[direction,step],scale=a,**channels))
    df = pd.DataFrame(records)
    df.to_csv(out/'draws.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(centroids).to_csv(out/'centroids.csv.gz',index=False,
                                    compression={'method':'gzip','mtime':0})
    groups = df.groupby(['axis','width','response','lag_s','noise'])
    summary = groups[['L','E','gap','time','position','delta']].median()
    summary['draws'] = groups.size()
    summary['L_positive'] = groups.L.apply(lambda s: (s>0).sum())
    summary['delta_positive'] = groups.delta.apply(lambda s: (s>0).sum())
    for col in ['L','E','delta']:
        for q in [0.05,0.95]:
            summary[f'{col}_q{int(100*q):02}'] = groups[col].quantile(q)
    summary.to_csv(out/'sensitivity.csv')
    base = df[df.noise==0].copy()
    base.to_csv(out/'noiseless.csv',index=False)
    print(base[(base.width==2)&((base.lag_s==6)|(base.lag_s==0))].round(5).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--noiseless-only',action='store_true')
    args = parser.parse_args()
    run(args.out,args.noiseless_only)
