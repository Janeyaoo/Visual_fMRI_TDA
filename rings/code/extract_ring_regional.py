"""Verify and extract bilateral Schaefer-1000 visual time courses from author-aligned scans.
Uses 2 workers maximum, each holding one compressed BOLD in RAM. Never writes BOLD to disk.
Inputs, formulas and validity criteria follow StudyForrest replication15 spatial.extract and preprocess.combine.
"""
import argparse, csv, gzip, hashlib, io, json, re, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import nibabel as nib
from scipy import sparse
import requests, threading
LOCAL=threading.local()
def client():
    if not hasattr(LOCAL,"session"):LOCAL.session=requests.Session()
    return LOCAL.session
REV='f1bbd8ea23ff970fb09d80518eeac232ce73990b'
GIT='https://raw.githubusercontent.com/psychoinformatics-de/studyforrest-data-aligned/'+REV
STORE='https://datapub.fz-juelich.de/studyforrest/studyforrest/aligned/.git/annex/objects/'
FIVE=['01','03','14','15','19']
TEN=['02','04','05','06','09','10','16','17','18','20']
TASKS=['retmapcon','retmapexp']
sha=lambda b:hashlib.sha256(b).hexdigest()
def writejson(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.partial.json');q.write_text(json.dumps(d,indent=2,ensure_ascii=False));q.replace(p)
def fetch(url,limit):
    for a in range(4):
        try:
            with client().get(url,timeout=(120,180),stream=True) as r:
                r.raise_for_status(); z=io.BytesIO()
                for block in r.iter_content(262144):
                    z.write(block)
                    if z.tell()>limit:raise ValueError('exceeds expected bytes')
                result=z.getvalue()
                if limit>100000: print('Fetched',len(result),'bytes',url.split('/')[-1][:34],flush=True)
                return result
        except requests.RequestException as exc:
            print('Retry',a+1,url.split('/')[-1][:36],str(exc)[:115],flush=True)
            if a==3:raise
            time.sleep(2**a)
def gridhash(x):
    return sha(np.asarray(x.shape[:3],dtype='<i8').tobytes()+np.asarray(x.affine,dtype='<f8').tobytes())
def pointer(key):
    s,d,ftype=key; filename=f'{s}_task-{d}_run-1_bold'+('.nii.gz' if ftype=='bold' else '_mcparams.txt')
    url=f'{GIT}/{s}/in_bold3Tp2/{filename}'; p=fetch(url,4096).decode().strip().split('.git/annex/objects/',1)[1]
    m=re.fullmatch(r'MD5E-s(\d+)--([a-f0-9]{32})\.(nii\.gz|txt)',p.split('/')[-1]); assert m
    return dict(sub=s,task=d,type=ftype,pointer=url,url=STORE+p,bytes=int(m[1]),md5=m[2])
def values(im, motion_src, root, s):
    so=root/'spatial'/s ; native=root/'author_transforms'/s/'bold3Tp2'
    brainim=nib.load(native/'brain.nii.gz'); maskim=nib.load(native/'brain_mask.nii.gz')
    assert im.shape==(*brainim.shape,90) and abs(im.header.get_zooms()[3]-2)<1e-3 and im.header.get_xyzt_units()==('mm','sec')
    for other in (brainim,maskim,nib.load(so/'wm.nii.gz'),nib.load(so/'csf.nii.gz'),nib.load(root/'author_aligned'/s/'retmapccw.nii.gz')):
        assert im.shape[:3]==other.shape[:3] and np.allclose(im.affine,other.affine,rtol=0,atol=1e-4)
    atlas=root/'atlas/Schaefer2018_1000Parcels_7Networks_order.txt'
    lut={int(k[0]):k[1] for x in atlas.read_text().splitlines() if '_Vis_' in (k:=x.split())[1]};expected=np.array(sorted(lut));assert len(expected)==162
    with (so/'coverage.csv').open() as f: ids=np.array([int(r['roi_id']) for r in csv.DictReader(f)])
    ix=ids.argsort();assert np.array_equal(ids[ix],expected)
    brain=np.asarray(brainim.dataobj,dtype=np.float32); mask=np.asarray(maskim.dataobj)>0
    flat=np.asarray(im.dataobj,dtype=np.float32).reshape(-1,90)
    signal=flat.mean(axis=1); good=mask.ravel()&(signal>0)&np.isfinite(flat).all(axis=1)
    corr=float(np.corrcoef(signal[good],brain.ravel()[good])[0,1]);assert corr>.5
    weights=sparse.load_npz(so/'visual_weights.npz').multiply(good.astype(np.float32)).tocsr();weights.eliminate_zeros()
    counts=np.asarray(weights.sum(axis=1)).ravel(); rv=(weights@flat)/np.where(counts>0,counts,np.nan)[:,None];roi=np.asarray(rv.T,dtype=float)[:,ix]
    valid=((counts>0)&np.isfinite(rv).all(axis=1)&(np.std(rv,axis=1)>0))[ix]
    valid &= np.isfinite(roi).all(axis=0)&(np.nanstd(roi,axis=0)>1e-9)&(np.nanmean(roi,axis=0)>1e-9)
    tissues={}
    for name in ['wm','csf']:
        cc=(np.asarray(nib.load(so/(name+'.nii.gz')).dataobj).ravel()>0)&good;assert cc.sum()>=10
        tissues[name]=np.mean(flat[cc],axis=0,dtype=np.float64); assert np.isfinite(tissues[name]).all() and tissues[name].std()>0
    fs=np.loadtxt(io.BytesIO(motion_src));assert fs.shape==(90,6) and np.isfinite(fs).all()
    motion=np.column_stack((fs[:,3:],fs[:,:3]));dif=np.abs(np.diff(motion,axis=0));fd=np.r_[np.nan,dif[:,:3].sum(1)+50*dif[:,3:].sum(1)]
    ar=dict(roi=roi,wm=tissues['wm'],csf=tissues['csf'],motion=motion,fd=fd,labels=np.array([lut[i] for i in expected]),roi_ids=expected,valid=valid)
    wedge=nib.load(root/'author_aligned'/s/'retmapccw.nii.gz')
    provenance=dict(bold_grid_sha256=gridhash(im),wedge_grid_sha256=gridhash(wedge),template_grid_sha256=gridhash(brainim),max_abs_affine_difference=float(np.max(np.abs(im.affine-wedge.affine))),shape=list(map(int,im.shape)),tr_seconds=float(im.header.get_zooms()[3]),bold_template_r=corr,n_valid=int(valid.sum()),atlas_names_sha256=sha(atlas.read_bytes()),weights_sha256=sha((so/'visual_weights.npz').read_bytes()),wm_mask_sha256=sha((so/'wm.nii.gz').read_bytes()),csf_mask_sha256=sha((so/'csf.nii.gz').read_bytes()),fd_max_mm=float(np.nanmax(fd)))
    return ar,provenance
def check_wedge(root,out,s):
    wedge=root/'author_aligned'/s/'retmapccw.nii.gz'
    ar,p=values(nib.load(wedge),wedge.with_name('retmapccw.par').read_bytes(),root,s)
    with np.load(root/'regional'/s/'retmapccw.npz') as z:
        assert set(ar)==set(z)
        for k in ar:
            if ar[k].dtype.kind in 'iUb': assert np.array_equal(ar[k],z[k]),k
            else: assert np.array_equal(ar[k],z[k],equal_nan=True),k
    writejson(out/'provenance/wedge_reproduction'/(s+'.json'),dict(subject=s,all_eight_arrays_identical=True,grid=p['bold_grid_sha256']))
def process(s,d,root,out,meta):
    dest=out/'data/regional'/s/(d+'.npz');pro=out/'provenance/scans'/s/(d+'.json')
    if pro.exists() and dest.exists() and json.loads(pro.read_text())['npz_sha256']==sha(dest.read_bytes()):return
    def grab(kind):
        m=meta[s,d,kind]; b=fetch(m['url'],m['bytes'])
        assert len(b)==m['bytes'] and hashlib.md5(b).hexdigest()==m['md5']; return b,m
    bold,bi=grab('bold'); motion,mi=grab('motion')
    bold_digest=sha(bold); im=nib.Nifti1Image.from_bytes(gzip.decompress(bold)); del bold
    ar,p=values(im,motion,root,s)
    dest.parent.mkdir(parents=True,exist_ok=True);temp=dest.with_suffix('.partial.npz'); np.savez_compressed(temp,**ar);temp.replace(dest)
    writejson(pro,dict(subject=s,task=d,run=1,bold=bi,motion=mi,bold_sha256=bold_digest,motion_sha256=sha(motion),npz_sha256=sha(dest.read_bytes()),**p));print(s,d,'saved',dest.stat().st_size,flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--stage',choices=['validate-wedge','discover','replicate','all'],default='all');a=ap.parse_args()
    if a.stage=='validate-wedge':
        for s in FIVE+TEN: check_wedge(a.root,a.output,'sub-'+s)
        print('15 wedge runs; every output array reproduced exactly',flush=True);return
    batches=([FIVE,TEN] if a.stage=='all' else [FIVE] if a.stage=='discover' else [TEN]);p=a.output/'provenance/author_sources.json'
    if p.exists(): rows=json.loads(p.read_text())['files']
    else: rows=[]
    meta={(r['sub'],r['task'],r['type']):r for r in rows}
    for bb in batches:
        ss=['sub-'+s for s in bb]; keys=[(s,d,k) for s in ss for d in TASKS for k in ('bold','motion') if (s,d,k) not in meta]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for m in pool.map(pointer,keys):meta[m['sub'],m['task'],m['type']]=m
        writejson(p,dict(commit=REV,files=list(meta.values())))
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(process,s,d,a.root,a.output,meta) for s in ss for d in TASKS]
            for job in jobs:job.result()
        print('BATCH COMPLETE',','.join(ss),flush=True)
if __name__=='__main__':main()
