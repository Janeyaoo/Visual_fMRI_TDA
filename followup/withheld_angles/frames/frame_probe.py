"""Separate prepare, fit and reveal; fit reads only one matrix archive without timing labels."""
from pathlib import Path
from collections import Counter
import argparse,csv,json,hashlib
import numpy as np
from scipy.spatial.distance import pdist,squareform
from scipy.sparse.csgraph import connected_components
from ripser import ripser

DISC={'01','03','14','15','19'}
TEN={'02','04','05','06','09','10','16','17','18','20'}
DIRS=('retmapclw','retmapccw')
BASE=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=tuple(rows[0]));w.writeheader();w.writerows(rows)
def read(p):
    with p.open() as f: return list(csv.DictReader(f))
def clean(p):
    with np.load(p,allow_pickle=False) as z:
        roi=np.asarray(z['roi'],dtype=float); valid=z['valid'].astype(bool)
        assert roi.shape==(90,162) and valid.shape==(162,) and len(set(z['labels'].astype(str)))==162
        valid &= np.isfinite(roi).all(axis=0)
        valid[valid] &= (roi[:,valid].std(axis=0)>1e-9)&(roi[:,valid].mean(axis=0)>1e-9)
        assert valid.sum()>=8
        nuisance=np.column_stack([np.ones(90),np.arange(90),z['motion'],z['wm'].reshape(-1),z['csf'].reshape(-1)])
        x=roi[:,valid];x=100*(x/x.mean(axis=0)-1)
        x=(x-nuisance@np.linalg.lstsq(nuisance,x,rcond=None)[0])[5:85]
        x=x-x.mean(axis=1,keepdims=True)
        return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def prepare(root,out):
    runs=[(s,d) for s in sorted(DISC|TEN) for d in DIRS]
    rng=np.random.default_rng(20261204);rng.shuffle(runs)
    matrices={};key=[];sources=[]
    for i,(s,d) in enumerate(runs):
        code=f'cloud_{i:03}';p=root/f'sub-{s}'/(d+'.npz');x=clean(p);ind=rng.permutation(len(x))
        matrices[code]=x[ind];sources.append(dict(cloud=code,participant=s,direction=d,input_sha256=digest(p),n_valid_parcels=x.shape[1]))
        key.extend(dict(cloud=code,shuffled_row=j,original_frame=int(k)) for j,k in enumerate(ind))
    np.savez_compressed(out/'shuffled_BOLD.npz',**matrices)
    write(out/'unblind_key.csv',key);write(out/'scan_provenance.csv',sources)
def geometry_only(x):
    assert len(x)==80 and np.allclose(np.linalg.norm(x,axis=1),1) and np.isfinite(x).all()
    D=squareform(pdist(x));P=ripser(D,distance_matrix=True,maxdim=1,coeff=47,do_cocycles=True)
    bars=P['dgms'][1];ans=dict(h1_bars=len(bars),birth='',death='',lifetime='',norm_lifetime='',n_components_midpoint='',n_edges='',usable=0,status='no_H1')
    missing=np.full(len(x),np.nan)
    if not len(bars):return ans,missing
    k=np.argmax(bars[:,1]-bars[:,0]);b,d=map(float,bars[k])
    g=D<=(b+d)/2;ncomp=connected_components(g,directed=False)[0]
    i,j=np.nonzero(np.triu(g,k=1))
    ans.update(birth=b,death=d,lifetime=d-b,norm_lifetime=(d-b)/np.median(pdist(x)),n_components_midpoint=ncomp,n_edges=len(i))
    if ncomp!=1:
        ans['status']='disconnected';return ans,missing
    lift=np.zeros_like(D)
    for u,v,c in P['cocycles'][1][k]:
        if g[u,v]:
            t=(c+23)%47-23;lift[u,v]=t;lift[v,u]=-t
    for u,v in zip(i,j):
        common=g[u]&g[v]
        if np.any(lift[u,v]+lift[v,common]+lift[common,u]):
            ans['status']='integer_lift_not_closed';return ans,missing
    incidence=np.zeros((len(i),len(x)));idx=np.arange(len(i));incidence[idx,i]=-1;incidence[idx,j]=1
    a=2*np.pi*np.linalg.lstsq(incidence,lift[i,j],rcond=None)[0]
    ans.update(usable=1,status='usable');return ans,a
def learn(input_file,out):
    raw={};records=[]
    with np.load(input_file,allow_pickle=False) as clouds:
        for k in sorted(clouds.files):
            ans,raw[k]=geometry_only(clouds[k])
            records.append(dict(cloud=k,**ans))
    np.savez_compressed(out/'raw_coordinates.npz',**raw)
    write(out/'fit_status.csv',records)
    (out/'fit_manifest.json').write_text(json.dumps(dict(matrix_sha256=digest(input_file),protocol_sha256=digest(BASE/'PROTOCOL.md'),code_sha256=digest(Path(__file__)),raw_coordinate_sha256=digest(out/'raw_coordinates.npz'),status_sha256=digest(out/'fit_status.csv')),indent=2)+'\n')
def evaluate(out):
    manifest=json.loads((out/'fit_manifest.json').read_text());assert manifest['raw_coordinate_sha256']==digest(out/'raw_coordinates.npz') and manifest['status_sha256']==digest(out/'fit_status.csv')
    by={r['cloud']:r for r in read(out/'scan_provenance.csv')};idx={}
    for r in read(out/'unblind_key.csv'):idx.setdefault(r['cloud'],[]).append((int(r['shuffled_row']),int(r['original_frame'])))
    rng=np.random.default_rng(20261205);rows=[];sur=[]
    with np.load(out/'raw_coordinates.npz',allow_pickle=False) as z:
        for fit in read(out/'fit_status.csv'):
            k=fit['cloud'];p=by[k];order=[i for j,i in sorted(idx[k])];assert sorted(order)==list(range(80))
            a=z[k][np.argsort(order)];sign=-1 if p['direction']=='retmapclw' else 1
            phys=np.deg2rad(sign*(11.25+22.5*(np.arange(80)%16)))
            r=dict(**p,cohort='discovery5' if p['participant'] in DISC else 'replication10',**{kk:v for kk,v in fit.items() if kk!='cloud'},R='',p_cycle_shift='',holm_30='',exceed='',aligned_mae_deg='')
            shifts=rng.integers(0,16,(999,5))
            if fit['usable']=='1':
                A=np.exp(1j*a);P=np.exp(1j*phys)
                fits=np.array([np.mean(P*np.conj(A)),np.mean(P*A)]);w=int(np.argmax(np.abs(fits)));obs=float(abs(fits[w]));aligned=(1-2*w)*a+np.angle(fits[w])
                err=np.degrees(np.abs(np.angle(np.exp(1j*(phys-aligned))))).mean()
                PP=(P.reshape(5,16)[None,:,:]*np.exp(1j*sign*2*np.pi*shifts/16)[:,:,None]).reshape(999,80)
                scores=np.maximum(np.abs(np.mean(PP*np.conj(A),axis=1)),np.abs(np.mean(PP*A,axis=1)))
                exceed=int(np.sum(scores>=obs-1e-12))
                r.update(R=obs,p_cycle_shift=(1+exceed)/1000,exceed=exceed,aligned_mae_deg=err);sur.append((k,scores))
            else:assert np.isnan(a).all()
            rows.append(r)
    prev=0
    for i,r in enumerate(sorted(rows,key=lambda rr:float(rr['p_cycle_shift'] or 1))):
        prev=max(prev,min(1.,(30-i)*float(r['p_cycle_shift'] or 1)))
        if r['p_cycle_shift']!='':r['holm_30']=prev
    write(out/'run_scores.csv',sorted(rows,key=lambda r:(r['cohort'],r['participant'],r['direction'])))
    np.savez_compressed(out/'association_nulls.npz',**dict(sur))
    sums=[]
    for cohort in ('discovery5','replication10','all'):
        subset=[r for r in rows if cohort in (r['cohort'],'all')]
        for d in (*DIRS,'both'):
            rr=[r for r in subset if d in (r['direction'],'both')];ok=[r for r in rr if r['usable']=='1'];rs=[r['R'] for r in ok]
            sums.append(dict(cohort=cohort,direction=d,runs=len(rr),H1_nonempty=sum(int(r['h1_bars'])>0 for r in rr),usable=len(ok),distinct_people_usable=len({r['participant'] for r in ok}),both_directions_usable=sum(n==2 for n in Counter(r['participant'] for r in ok).values()),median_R=np.median(rs) if rs else '',min_R=min(rs) if rs else '',max_R=max(rs) if rs else '',uncorrected_p_le_05=sum(r['p_cycle_shift']<=.05 for r in ok),holm_p_le_05=sum(r['holm_30']<=.05 for r in ok),disconnected=sum(r['status']=='disconnected' for r in rr)))
    write(out/'summary.csv',sums)
    print(*(r for r in sums if r['direction']=='both'),sep='\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','fit','reveal']);p.add_argument('--out',type=Path,default=BASE);p.add_argument('--regional',type=Path,default=BASE.parents[2] / 'visual/replication15/regional');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.stage=='prepare':prepare(a.regional,a.out)
    elif a.stage=='fit':learn(a.out/'shuffled_BOLD.npz',a.out)
    else:evaluate(a.out)
