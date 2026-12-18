"""Audit author-moved fMRI runs and combine motion and extracted regions for inference."""
import argparse
import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RUNS=('retmapclw','retmapccw')
MOTION_COLUMNS=['trans_x','trans_y','trans_z','rot_x','rot_y','rot_z']


def hash_input(path,algorithm='sha256'):
    digest=hashlib.new(algorithm)
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def read_motion(path):
    fsl=np.loadtxt(path)
    if fsl.shape!=(90,6) or not np.isfinite(fsl).all():raise ValueError(f'Invalid author MCFLIRT 6-parameter data: {path}')
    # FSL mc.par stores three rotations (radians), then three translations (mm).
    motion=np.column_stack((fsl[:,3:],fsl[:,:3]))
    dif=np.abs(np.diff(motion,axis=0));fd=np.r_[np.nan,dif[:,:3].sum(axis=1)+50*dif[:,3:].sum(axis=1)]
    return motion,fd


def audit(root):
    manifest=pd.read_csv(HERE/'author_aligned_manifest.csv');rows=[];affines={}
    for (s,d),store in manifest.groupby(['subject','task'],sort=True):
        matched={Path(r.local).suffix:r for r in store.itertuples()};records={}
        for ext,r in matched.items():
            file=root/r.local
            if file.stat().st_size!=r.bytes or hash_input(file,'md5')!=r.annex_hash:raise ValueError(f'Integrity error: {file}')
            records[ext]=file
        im=nib.load(records['.gz']);par=records['.par'];tr=float(im.header.get_zooms()[3]);grid=(im.shape[:3],im.affine)
        if im.shape[3]!=90 or abs(tr-2)>.001 or im.header.get_xyzt_units()!=('mm','sec'):raise ValueError(f'Unexpected scan clock: {s}/{d}')
        if s in affines and (affines[s][0]!=grid[0] or not np.allclose(affines[s][1],grid[1],rtol=0,atol=.0001)):raise ValueError(f'Directions on different grids: {s}')
        affines[s]=grid;motion,fd=read_motion(par);m=pd.DataFrame(motion,columns=MOTION_COLUMNS)
        m['framewise_displacement']=fd;m.insert(0,'volume',np.arange(len(fd)));m.to_csv(par.parent/(d+'_motion.tsv'),sep='\t',index=False,na_rep='n/a')
        window=fd[5:85];rows.append(dict(subject=s,direction=d,raw_run=1,frames=im.shape[3],tr_seconds=tr,shape_xyz='x'.join(map(str,grid[0])),
            voxel_sizes_mm=','.join(map(str,im.header.get_zooms()[:3])),bold_md5=matched['.gz'].annex_hash,motion_md5=matched['.par'].annex_hash,
            fd_mean_full_mm=np.nanmean(fd),fd_max_full_mm=np.nanmax(fd),fd_mean_window_mm=window.mean(),fd_max_window_mm=window.max(),
            fd_gt_05_full=int(np.sum(fd>.5)),fd_gt_05_window=int(np.sum(window>.5))))
    if len(rows)!=30:raise ValueError('Incomplete cohort')
    result=pd.DataFrame(rows);result.to_csv(HERE/'motion_qc.csv',index=False)
    print(f'{len(result)} checksum-verified 90-frame scans; largest window FD {result.fd_max_window_mm.max():.4f} mm',flush=True)


def combine(root):
    atlas_names=root/'atlas/Schaefer2018_1000Parcels_7Networks_order.txt'
    lookup={int(fields[0]):fields[1] for line in atlas_names.read_text().splitlines() if '_Vis_' in (fields:=line.split())[1]}
    expected=np.array(sorted(lookup));assert len(expected)==162
    rows=[];files=pd.read_csv(HERE/'motion_qc.csv')
    for rec in files.itertuples(index=False):
        s,d=rec.subject,rec.direction
        file=root/'spatial'/s/(d+'.npz');motion_path=root/'author_aligned'/s/(d+'.par')
        with np.load(file,allow_pickle=False) as z:
            ids=z['roi_ids'].reshape(-1).astype(int); byid=np.argsort(ids)
            if not np.array_equal(ids[byid],expected):raise ValueError(f'Visual atlas mismatch: {file}')
            roi=np.asarray(z['roi'],dtype=float)[:,byid];wm=z['wm'].reshape(-1);csf=z['csf'].reshape(-1)
            valid=np.isfinite(roi).all(axis=0)&(np.nanstd(roi,axis=0)>1e-9)&(np.nanmean(roi,axis=0)>1e-9)
            if 'valid' in z: valid &= z['valid'].reshape(-1)[byid].astype(bool)
            if 'counts' in z: valid &= z['counts'].reshape(-1)[byid]>0
        if roi.shape!=(90,162) or wm.shape!=(90,) or csf.shape!=(90,) or not np.isfinite(wm).all() or not np.isfinite(csf).all() or min(wm.std(),csf.std())<=0:raise ValueError(f'Invalid extracted data: {file}')
        motion,fd=read_motion(motion_path); columns=np.column_stack((np.ones(90),np.arange(90),motion,wm,csf));rank=np.linalg.matrix_rank(columns)
        if valid.sum()<8:raise ValueError(f'Insufficient valid ROIs: {s}/{d}')
        dest=root/'regional'/s/(d+'.npz');dest.parent.mkdir(parents=True,exist_ok=True);temp=dest.with_suffix('.partial.npz')
        np.savez_compressed(temp,roi=roi,wm=wm,csf=csf,motion=motion,fd=fd,labels=np.array([lookup[i] for i in expected]),roi_ids=expected,valid=valid);temp.replace(dest)
        rows.append(dict(subject=s,direction=d,valid_parcels=int(valid.sum()),design_rank=int(rank),design_columns=columns.shape[1],
                         spatial_sha256=hash_input(file),regional_sha256=hash_input(dest),motion_md5=rec.motion_md5,interval_fd_peak=fd[5:85].max()))
    pd.DataFrame(rows).to_csv(HERE/'regional_qc.csv',index=False);print(f'Wrote {len(rows)} analysis-ready regional files.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('--stage',choices=['motion','regional','all'],default='all');args=parser.parse_args()
    if args.stage in ['all','motion']:audit(args.root)
    if args.stage in ['all','regional']:combine(args.root)
