"""Table B.4: post hoc largest-component fit at the original midpoint."""
from pathlib import Path
import sys, csv, json, hashlib, os, argparse, platform
for opt in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):
    os.environ[opt]='1'
import numpy as np
import scipy
from scipy.spatial.distance import squareform,pdist
from scipy.sparse.csgraph import connected_components
import ripser
base=Path(__file__).resolve().parent
inputs=base.parent/'followup/withheld_angles/frames'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def save(path,rows):
    with path.open('w',newline='') as f:
        t=csv.DictWriter(f,fieldnames=list(rows[0]));t.writeheader();t.writerows(rows)

def fit(x):
    # Only the shuffled 80-frame matrix enters this stage.
    assert x.shape[0]==80 and np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1.)
    dists=squareform(pdist(x))
    ph=ripser.ripser(dists,distance_matrix=True,maxdim=1,coeff=47,do_cocycles=True)
    bars=ph['dgms'][1]
    k=int(np.argmax(bars[:,1]-bars[:,0]))
    b,d=map(float,bars[k])
    m=(b+d)/2.
    g=dists<=m
    n,labels=connected_components(g,directed=False)
    sizes=np.bincount(labels)
    assert (sizes==sizes.max()).sum()==1
    keep=np.flatnonzero(labels==np.argmax(sizes))
    assert sizes.max()+(n-1)==80   # Here all other components are singletons.
    # Restrict the same class and graph. Do not recompute PH or the scale on the subset.
    lift=np.zeros_like(dists,dtype=int)
    for u,v,t in ph['cocycles'][1][k]:
        if g[u,v]:
            lift[u,v]=(int(t)+23)%47-23
            lift[v,u]=-lift[u,v]
    sub=np.ix_(keep,keep)
    g=g[sub]; lift=lift[sub]
    i,j=np.nonzero(np.triu(g,1))
    assert connected_components(g,directed=False)[0]==1
    for a,z in zip(i,j):
        t=g[a]&g[z]
        assert np.all(lift[a,z]+lift[z,t]+lift[t,a]==0)
    B=np.zeros((len(i),len(keep)))
    B[np.arange(len(i)),i]=-1
    B[np.arange(len(i)),j]=1
    xsol,_,rank,_=np.linalg.lstsq(B,lift[i,j],rcond=None)
    assert rank==len(keep)-1
    assert np.linalg.norm(B@xsol-lift[i,j])>1e-9
    theta=np.full(80,np.nan)
    theta[keep]=2*np.pi*xsol
    assert abs(np.exp(1j*theta[keep]).mean())<1-1e-10
    stats=dict(birth=b,death=d,midpoint=m,components=n,valid_frames=len(keep),n_edges=len(i),
               integer_closed=1,incidence_rank=int(rank))
    return stats,theta

def fit_all(xfile,out):
    all_stats=[];coords={}
    with np.load(xfile,allow_pickle=False) as clouds:
        for key in sorted(clouds.files):
            record,coords[key]=fit(clouds[key])
            all_stats.append(dict(cloud=key,**record))
    assert len(coords)==30
    save(out/'geometry.csv',all_stats)
    np.savez_compressed(out/'coordinates_shuffled.npz',**coords)

def holm(pvals):
    # All one-sided raw probabilities are integer multiples of 1/1000.
    counts=np.rint(1000*np.asarray(pvals)).astype(int)
    np.testing.assert_allclose(counts/1000,pvals,atol=1e-12,rtol=0)
    order=np.argsort(counts)
    adjusted=np.zeros(len(counts))
    adjusted[order]=np.minimum(1000,np.maximum.accumulate(counts[order]*np.arange(len(counts),0,-1)))/1000
    return adjusted

def evaluate(out, baseline):
    old={r['cloud']:r for r in read(baseline)}
    ids={r['cloud']:r for r in read(inputs/'scan_provenance.csv')}
    key=read(inputs/'unblind_key.csv')
    rng=np.random.default_rng(20261205)
    allrows=[];masks=[];null={}
    with np.load(out/'coordinates_shuffled.npz') as fits, np.load(inputs/'raw_coordinates.npz') as prior, np.load(inputs/'association_nulls.npz') as old_nulls:
        for item in read(out/'geometry.csv'):
            code=item['cloud']
            meta=ids[code];prev=old[code]
            assert all(prev[k]==meta[k] for k in ('participant','direction','input_sha256'))
            assert abs(float(prev['birth'])-float(item['birth']))<1e-10 and abs(float(prev['death'])-float(item['death']))<1e-10
            assert item['components']==prev['n_components_midpoint'] and item['n_edges']==prev['n_edges']
            order=sorted((int(t['original_frame']),int(t['shuffled_row'])) for t in key if t['cloud']==code)
            assert [t[0] for t in order]==list(range(80)) and sorted(t[1] for t in order)==list(range(80))
            theta=fits[code][[t[1] for t in order]]
            valid=np.isfinite(theta)
            keep=np.flatnonzero(valid)
            assert int(item['valid_frames'])==len(keep)
            n=len(keep)
            assert (n==80)==(prev['usable']=='1')
            # The original index determines both the stimulus step and revolution.
            sign=-1 if meta['direction']=='retmapclw' else 1
            phi=sign*np.deg2rad(11.25+22.5*(keep%16))
            shifts=rng.integers(0,16,size=(999,5))
            phases=phi+sign*(2*np.pi/16)*shifts[:,keep//16]
            def score(angles):
                return np.maximum(*[np.abs(np.mean(np.exp(1j*(angles+s*theta[valid])),axis=-1)) for s in [-1,1]])
            R=float(score(phi))
            scores=score(phases)
            null[code]=scores
            exceed=int(np.count_nonzero(scores>=R-1e-12))
            p=(1+exceed)/1000.
            if n==80:
                np.testing.assert_allclose(fits[code],prior[code],atol=1e-10,rtol=0)
                np.testing.assert_allclose(scores,old_nulls[code],atol=1e-11,rtol=0)
                assert abs(float(prev['R'])-R)<1e-11 and float(prev['p_cycle_shift'])==p
            else:
                assert prev['status']=='disconnected' and prev['R']==prev['p_cycle_shift']==prev['holm_30']==''
            label='CW' if sign==-1 else 'CCW'
            allrows.append(dict(ID=prev['participant'],direction=label,cohort=prev['cohort'],components=int(item['components']),
                                valid_frames=n,R=R,p=p,p_Holm=None,cloud=code,exceed=exceed,midpoint=item['midpoint'],
                                R_R9=prev['R'],p_R9=prev['p_cycle_shift'],p_Holm_R9=prev['holm_30']))
            for frame in range(80):
                masks.append(dict(cloud=code,frame0=frame,cycle=frame//16+1,step=frame%16+1,
                                  retained=int(valid[frame]),coordinate_rad=float(theta[frame]) if valid[frame] else ''))
    assert len(allrows)==30
    adj=holm([item['p'] for item in allrows])
    oldadj=holm([float(item['p_R9'] or 1) for item in allrows])
    for item,ph,prev in zip(allrows,adj,oldadj):
        assert np.isclose(prev,float(item['p_Holm_R9'] or 1))
        item['p_Holm']=float(ph)
    rows=sorted(allrows,key=lambda x:(x['cohort'],x['ID'],x['direction']!='CW'))
    summary={}
    for name,group in [('all',rows),('discovery5',[x for x in rows if x['cohort']=='discovery5']),
                       ('heldout10',[x for x in rows if x['cohort']=='replication10']),
                       ('recovered',[x for x in rows if x['valid_frames']<80]),
                       ('originally_connected',[x for x in rows if x['valid_frames']==80])]:
        summary[name]=dict(runs=len(group),valid_frames=sum(x['valid_frames'] for x in group),
                           significant=sum(x['p_Holm']<=0.05 for x in group))
    assert summary['all']==dict(runs=30, valid_frames=2377, significant=28)
    assert summary['discovery5']['significant']==10 and summary['heldout10']['significant']==18
    assert sum(oldadj<=.05)==15 and summary['originally_connected']['runs']==17
    save(out/'Table_B4.csv',rows)
    save(out/'frame_mask.csv',masks)
    np.savez_compressed(out/'null_scores.npz',**null)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
def run(out, baseline):
    assert __debug__,'Use Python with checks enabled'
    out.mkdir(exist_ok=False,parents=True)
    xfile=inputs/'shuffled_BOLD.npz'
    assert sha(xfile)==json.loads((inputs/'fit_manifest.json').read_text())['matrix_sha256']
    fit_all(xfile,out)
    evaluate(out, baseline)
    meta=dict(python=platform.python_version(),numpy=np.__version__,ripser=ripser.__version__,scipy=scipy.__version__,
              n_shifts=999,seed=20261205,sha256={name:sha(inputs/name) for name in
                ('shuffled_BOLD.npz','fit_manifest.json','scan_provenance.csv','unblind_key.csv',
                 'raw_coordinates.npz','association_nulls.npz')})
    meta['sha256']['Table_B4_full_frame.csv']=sha(baseline)
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O.')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=base/'recheck',help='New output folder')
    ap.add_argument('--baseline',type=Path,default=base/'results/Table_B4_full_frame.csv',
                    help='All-frame estimates generated from the archived run scores')
    args=ap.parse_args()
    run(args.out,args.baseline)
