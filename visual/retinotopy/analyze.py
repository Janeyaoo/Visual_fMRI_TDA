"""Measure persistent H1 in independent rotating-wedge BOLD scans."""
import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import pandas as pd
from ripser import ripser
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

SUBJECTS = ['01', '03', '14', '15', '19']
DIRECTIONS = ['retmapclw', 'retmapccw']
NUISANCE = ['trans_x','trans_y','trans_z','rot_x','rot_y','rot_z','white_matter','csf']
PHASE = np.arange(16)
CYCLE = np.arange(5)
ANGULAR_RANK = rankdata(np.minimum(pdist(PHASE[:,None]), 16-pdist(PHASE[:,None])))


def read_run(archive, subject, direction):
    path = f'sub-{subject}/{direction}/regional.'
    meta = json.loads(archive.read(path + 'json'))
    if abs(float(meta['RepetitionTime'])-2)>.001 or meta['NVolumesTotal']!=90 or meta['NVolumesRemoved']:
        raise ValueError('Unexpected acquisition clock')
    visual = np.array(['_Vis_' in label for label in meta['ROILabels']])
    image = nib.Nifti1Image.from_bytes(gzip.decompress(archive.read(path+'nii.gz')))
    x = np.squeeze(image.get_fdata()).T[:,visual]
    keep = np.isfinite(x).all(axis=0) & (np.std(x,axis=0)>1e-9) & (x.mean(axis=0)>1e-9)
    conf = pd.read_csv(archive.open(path+'tsv'), sep='\t')
    nuisance = np.column_stack([np.ones(len(x)), np.arange(len(x)), conf[NUISANCE]])
    if x.shape[0]!=90 or not np.isfinite(nuisance).all():
        raise ValueError('Time axes or regressors invalid')
    x = 100*(x / np.where(keep, x.mean(axis=0), 1)-1)
    x -= nuisance @ np.linalg.lstsq(nuisance,x,rcond=None)[0]
    x = x[5:85]
    return x, keep, dict(subject=subject,direction=direction,regions_available=int(keep.sum()),
                         mean_fd=float(conf.framewise_displacement.iloc[5:85].mean()),
                         max_fd=float(conf.framewise_displacement.iloc[5:85].max()))


def phase_clouds(runs, shifts):
    # Roll all visual regions together, independently for each cycle.
    clouds=[]
    for run, shift in zip(runs, shifts):
        indices=(PHASE[None,:]+shift[:,None]) % 16
        clouds.append(run[CYCLE[:,None],indices,:].mean(axis=0))
    return clouds


def geometry(cloud):
    edges=pdist(cloud)
    if (edges<0).any() or not np.isfinite(edges).all():
        raise ValueError('Invalid distances')
    return edges


def metrics(edges):
    diagram=ripser(squareform(edges),distance_matrix=True,maxdim=1)['dgms'][1]
    longest=float(np.max(diagram[:,1]-diagram[:,0],initial=0))
    rho=float(np.corrcoef(ANGULAR_RANK,rankdata(edges))[0,1])
    return longest,rho,longest/np.median(edges)


def correlation_profiles(cw_cloud, ccw_cloud):
    a=cw_cloud-cw_cloud.mean(axis=0)
    b=ccw_cloud-ccw_cloud.mean(axis=0)
    a=a/np.linalg.norm(a,axis=1)[:,None]
    b=b/np.linalg.norm(b,axis=1)[:,None]
    corr=a@b.T
    return np.array([[corr[PHASE,(offset+sign*PHASE)%16].mean() for offset in PHASE]
                     for sign in [-1,1]])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archive',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--permutations',type=int,default=999)
    ap.add_argument('--physical-offset',type=int,help='Independently verified CCW phase corresponding to CW phase zero')
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    runs={d:[] for d in DIRECTIONS}
    qc=[]
    with ZipFile(args.archive) as archive:
        for subject in SUBJECTS:
            data=[read_run(archive,subject,d) for d in DIRECTIONS]
            valid=data[0][1]&data[1][1]
            if valid.sum()<8:
                raise ValueError('Insufficient spatial coverage')
            for direction,(x,_,q) in zip(DIRECTIONS,data):
                x=x[:,valid]
                x-=x.mean(axis=1)[:,None]
                scale=np.median(pdist(x))
                runs[direction].append((x/scale).reshape(5,16,-1))
                qc.append({**q,'regions_paired':int(valid.sum()),'run_scale':scale})
    pd.DataFrame(qc).to_csv(args.out/'qc.csv',index=False)
    rng=np.random.default_rng(20261201)
    names=['fullrun_scaled_h1','angular_rho','shape_scaled_h1']
    by_dir={d:np.empty((args.permutations+1,len(SUBJECTS)+1,3)) for d in DIRECTIONS}
    profiles=np.empty((args.permutations+1,len(SUBJECTS),2,16))
    for it in range(args.permutations+1):
        state={}
        for direction in DIRECTIONS:
            shifts=rng.integers(16,size=(len(SUBJECTS),5)) if it else np.zeros((len(SUBJECTS),5),int)
            clouds=phase_clouds(runs[direction],shifts)
            state[direction]=clouds
            distances=np.array([geometry(cloud) for cloud in clouds])
            grouped=distances.mean(axis=0)
            by_dir[direction][it]=[metrics(edges) for edges in [*distances,grouped]]
            if it==0:
                np.savetxt(args.out/(direction+'_group_distances.csv'),squareform(grouped),delimiter=',')
        profiles[it]=[correlation_profiles(a,b) for a,b in zip(*state.values())]

    summary=[]
    def record(label,direction,metric,distribution):
        obs=distribution[0]; null=distribution[1:]
        summary.append(dict(subject=label,direction=direction,metric=metric,observed=obs,
                            null_median=np.median(null),null_95=np.quantile(null,.95),
                            p=(1+np.sum(null>=obs))/(1+len(null))))
    for direction,metrics_array in by_dir.items():
        for j,subject in enumerate(SUBJECTS+['group']):
            for k,name in enumerate(names):
                record(subject,direction,name,metrics_array[:,j,k])
    offset=int(np.argmax(profiles[0,:2,0].mean(axis=0)))
    test_profiles=profiles[:,2:].mean(axis=1)
    record('14/15/19','cross_direction','reverse_locked_offset',test_profiles[:,0,offset])
    record('14/15/19','cross_direction','best_reverse_minus_best_forward',
           test_profiles[:,0].max(axis=-1)-test_profiles[:,1].max(axis=-1))
    if args.physical_offset is not None:
        absolute=profiles.mean(axis=1)[:,0,args.physical_offset%16]
        record('group','cross_direction','physical_stimulus_alignment',absolute)
        for j,subject in enumerate(SUBJECTS):
            record(subject,'cross_direction','physical_stimulus_alignment',profiles[:,j,0,args.physical_offset%16])
    pd.DataFrame(summary).to_csv(args.out/'summary.csv',index=False)
    np.savez_compressed(args.out/'permutation_statistics.npz',**by_dir,profiles=profiles)
    (args.out/'protocol.json').write_text(json.dumps(dict(subjects=SUBJECTS,registrants=SUBJECTS[:2],
        heldout=SUBJECTS[2:],offset=offset,physical_offset=args.physical_offset,permutations=args.permutations,
        random_seed=20261201,lag_s=6,first_frame=5,frames_per_cycle=16,n_cycles=5),indent=2))
    print(pd.DataFrame(summary).query("subject in ['group','14/15/19']").to_string(index=False))


if __name__=='__main__':
    main()
