"""Sample standard visual parcels in each author's motion-corrected BOLD grid.

The FNIRT inverse field is a full relative displacement in FSL scaled mm. It
maps a native BOLD voxel coordinate to a sampling coordinate in the group
template. The group FLIRT affine maps that coordinate into FSL MNI152 space.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage, sparse

from fetch_spatial import SUBJECTS


def fsl_scaled(image):
    zoom=np.array(image.header.get_zooms()[:3],dtype=float)
    m=np.diag([*zoom,1.])
    if np.linalg.det(image.affine[:3,:3])>0:
        m[0,0]=-zoom[0]; m[0,3]=(image.shape[0]-1)*zoom[0]
    return m


def transform(mat,xyz):
    return mat[:3,:3]@xyz+mat[:3,3,None]


def sample(data,xyz,order):
    return ndimage.map_coordinates(data,xyz,order=order,mode='constant',cval=0,prefilter=False)


def grid(shape):
    return np.indices(shape,dtype=float).reshape(3,-1)


def dice(a,b):
    return float(2*np.count_nonzero(a&b)/(np.count_nonzero(a)+np.count_nonzero(b)))


def write_image(data,reference,path):
    image=nib.Nifti1Image(data,reference.affine,header=reference.header.copy()); image.set_data_dtype(data.dtype)
    nib.save(image,path)


def references(root):
    atlas_dir=root/'atlas'; template=root/'author_transforms/templates/grpbold3Tp2'
    atlas=nib.load(next(p for p in atlas_dir.glob('Schaefer*_1mm.nii.gz') if not p.name.startswith('._')))
    lut=pd.read_table(atlas_dir/'Schaefer2018_1000Parcels_7Networks_order.txt',header=None)
    labels=lut.loc[lut[1].str.contains('_Vis_'),0].to_numpy(int)
    if len(labels)!=162 or len(set(labels))!=162: raise ValueError('Unexpected atlas region list')
    group=nib.load(template/'brain.nii.gz'); mni=nib.load(atlas_dir/'tpl-MNI152NLin6Asym_res-01_desc-brain_mask.nii.gz')
    mat=np.loadtxt(template/'xfm/tmpl2mni_12dof.mat')
    g_to_atlas=np.linalg.inv(fsl_scaled(atlas))@mat
    expected=transform(np.linalg.inv(mni.affine)@atlas.affine@g_to_atlas@fsl_scaled(group),grid(group.shape))
    mni_mask=sample(np.asarray(mni.dataobj),expected,0).reshape(group.shape)>0
    author_mask=np.asarray(nib.load(template/'from_mni/MNI152_T1_1mm_brain_mask.nii.gz').dataobj)>.5
    mask_dice=dice(mni_mask,author_mask)
    # The authors explicitly embedded the group-to-MNI affine in the sform.
    corner=grid((2,2,2))*np.array(group.shape)[:,None]*.8
    error=np.max(np.linalg.norm(transform(atlas.affine@g_to_atlas@fsl_scaled(group),corner)-transform(group.affine,corner),axis=0))
    if mask_dice<.9 or error>.1: raise ValueError(f'MNI geometry check failed: {mask_dice:.3f}, {error:.3f}mm')
    source=nib.casting.float_to_int(np.asarray(atlas.dataobj,dtype=float),np.int16)
    source[~np.isin(source,labels)]=0
    return dict(group=group,group_image=np.asarray(group.dataobj,np.float32),atlas=source,labels=labels,
                lut=lut.set_index(0)[1],group_to_atlas=g_to_atlas,mask_dice=mask_dice,world_error_mm=error)


def native_maps(root,subject,ref):
    src=root/'author_transforms'/subject; out=root/'spatial'/subject; out.mkdir(parents=True,exist_ok=True)
    native=nib.load(src/'bold3Tp2/brain.nii.gz'); brain=np.asarray(native.dataobj,np.float32)
    mask=np.asarray(nib.load(src/'bold3Tp2/brain_mask.nii.gz').dataobj)>0
    warp=nib.load(src/'bold3Tp2/in_grpbold3Tp2/tmpl2subj_warp.nii.gz')
    if int(warp.header['intent_code'])!=2006 or warp.shape!=(*native.shape,3) or not np.allclose(warp.affine,native.affine,atol=1e-4):
        raise ValueError(subject+' expected a full FNIRT displacement sampled on the native grid')
    displacement=np.asarray(warp.dataobj,dtype=np.float32)
    voxel=grid(native.shape); native_fsl=fsl_scaled(native)
    group_xyz=transform(native_fsl,voxel)+displacement.reshape(-1,3).T
    if np.linalg.norm(displacement.reshape(-1,3).std(0))>=np.linalg.norm((displacement.reshape(-1,3).T-transform(native_fsl,voxel)).std(1)):
        raise ValueError(subject+' displacement does not behave as relative FSL coordinates')
    group_vox=transform(np.linalg.inv(fsl_scaled(ref['group'])),group_xyz)
    background=sample(ref['group_image'],group_vox,1).reshape(native.shape)
    align_mask=mask&(background>0)
    group_dice=dice(mask,background>0)
    corr=float(np.corrcoef(brain[align_mask],background[align_mask])[0,1])
    if group_dice<.7 or corr<.3: raise ValueError(f'{subject} group BOLD registration {group_dice:.3f}, {corr:.3f}')

    # Individual FAST tissue labels are mapped with the author's T1 -> BOLD rigid affine.
    t1=nib.load(src/'t1w/brain_seg.nii.gz'); seg=np.asarray(t1.dataobj,dtype=np.uint8)
    t1bold=np.loadtxt(src/'t1w/in_bold3Tp2/xfm_6dof.mat')
    t1xyz=transform(np.linalg.inv(fsl_scaled(t1))@np.linalg.inv(t1bold)@native_fsl,voxel)
    tissues=sample(seg,t1xyz,0).reshape(native.shape)
    tissue_dice=dice(mask,tissues>0)
    if tissue_dice<.7 or not set(np.unique(tissues)).issubset({0,1,2,3}):
        raise ValueError(f'{subject} tissue registration, Dice {tissue_dice:.3f}')
    for code,name in [(1,'csf'),(3,'wm')]:
        # One native-grid face-connected erosion reduces GM partial volume.
        tissue=ndimage.binary_erosion((tissues==code)&mask,iterations=1)
        if tissue.sum()<10: raise ValueError(f'{subject}: only {tissue.sum()} {name} voxels')
        write_image(tissue.astype(np.uint8),native,out/(name+'.nii.gz'))

    # 3^3 subvoxel samples, each warped in FSL coordinates. Sparse values are
    # native voxel fractions, allowing boundary voxels to contribute to multiple parcels.
    vox_indices=np.flatnonzero(mask); inside=voxel[:,vox_indices]
    rows=[]; cols=[]; index=np.full(int(ref['labels'].max())+1,-1,int)
    index[ref['labels']]=np.arange(len(ref['labels']))
    for offset in product([-1/3,0.,1/3],repeat=3):
        ijk=inside+np.array(offset)[:,None]
        disp=np.array([ndimage.map_coordinates(disp_ax,ijk,order=1,mode='nearest',prefilter=False)
                       for disp_ax in np.moveaxis(displacement,-1,0)])
        mni=transform(ref['group_to_atlas'],transform(native_fsl,ijk)+disp)
        a=sample(ref['atlas'],mni,0); keep=a>0
        rows.append(index[a[keep]]); cols.append(vox_indices[keep])
    row=np.concatenate(rows); col=np.concatenate(cols)
    weights=sparse.coo_matrix((np.ones(len(row),np.float32)/27,(row,col)),
                              shape=(len(ref['labels']),mask.size)).tocsr()
    counts=np.asarray(weights.sum(axis=1)).ravel()
    coverage=pd.DataFrame({'roi_id':ref['labels'],'label':[ref['lut'][j] for j in ref['labels']],
                           'equivalent_voxels':counts,'voxels_contributing':np.diff(weights.indptr)})
    coverage.to_csv(out/'coverage.csv',index=False)
    sparse.save_npz(out/'visual_weights.npz',weights)
    center=sample(ref['atlas'],transform(ref['group_to_atlas'],group_xyz),0).reshape(native.shape)
    center[~mask]=0; write_image(center.astype(np.int16),native,out/'parcels.nii.gz')
    stats=dict(subject=subject,group_to_native_bold_r=corr,group_to_native_brain_dice=group_dice,
               tissue_to_native_brain_dice=tissue_dice,mni_group_mask_dice=ref['mask_dice'],
               mni_group_world_error_mm=ref['world_error_mm'],visual_regions_available=int((counts>0).sum()),
               min_parcel_equivalent_voxels=float(counts.min()),median_parcel_equivalent_voxels=float(np.median(counts)),
               wm_voxels=int(np.count_nonzero(np.asarray(nib.load(out/'wm.nii.gz').dataobj))),
               csf_voxels=int(np.count_nonzero(np.asarray(nib.load(out/'csf.nii.gz').dataobj))))
    (out/'spatial_qc.json').write_text(json.dumps(stats,indent=2))
    return stats


def extract(root,subject,direction):
    src=root/'author_transforms'/subject; out=root/'spatial'/subject
    source=root/'author_aligned'/subject/(direction+'.nii.gz')
    native=nib.load(src/'bold3Tp2/brain.nii.gz'); bold=nib.load(source)
    if bold.shape!=(*native.shape,90) or not np.allclose(bold.affine,native.affine,atol=1e-4):
        raise ValueError(f'{source} does not match the author template and 90-volume acquisition')
    brain=np.asarray(native.dataobj,np.float32); mask=np.asarray(nib.load(src/'bold3Tp2/brain_mask.nii.gz').dataobj)>0
    data=np.asarray(bold.dataobj,dtype=np.float32); flat=data.reshape(-1,90)
    signal=flat.mean(axis=1); good=mask.ravel()&(signal>0)&np.isfinite(flat).all(axis=1)
    corr=float(np.corrcoef(signal[good],brain.ravel()[good])[0,1])
    if corr<.5: raise ValueError(f'{subject}/{direction} aligned BOLD vs reference r={corr:.3f}')
    weights=sparse.load_npz(out/'visual_weights.npz').multiply(good.astype(np.float32)).tocsr(); weights.eliminate_zeros()
    counts=np.asarray(weights.sum(axis=1)).ravel(); roi=(weights@flat)/np.where(counts>0,counts,np.nan)[:,None]
    tissues={}
    for tissue in ['wm','csf']:
        select=(np.asarray(nib.load(out/(tissue+'.nii.gz')).dataobj).ravel()>0)&good
        if select.sum()<10: raise ValueError(f'{subject}/{direction} missing {tissue}')
        tissues[tissue]=np.mean(flat[select],axis=0,dtype=np.float64)
    coverage=pd.read_csv(out/'coverage.csv')
    target=out/(direction+'.npz'); temp=out/(direction+'.partial.npz')
    np.savez_compressed(temp,roi=roi.T,roi_ids=coverage.roi_id.to_numpy(),counts=counts,
                        voxels_contributing=np.diff(weights.indptr),valid=(counts>0)&np.isfinite(roi).all(axis=1)&(np.std(roi,axis=1)>0),
                        **tissues)
    temp.replace(target)
    record=dict(subject=subject,run=direction,bold_template_r=corr,positive_brain_fraction=good.sum()/mask.sum(),
                covered_visual_regions=int((counts>0).sum()),min_run_equivalent_voxels=float(counts.min()))
    (out/(direction+'_qc.json')).write_text(json.dumps(record,indent=2))
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('root',type=Path)
    parser.add_argument('--stage',choices=['spatial','extract','all'],default='all')
    parser.add_argument('--subjects',nargs='+',default=SUBJECTS)
    args=parser.parse_args(); ref=references(args.root) if args.stage!='extract' else None
    for s in args.subjects:
        subject='sub-'+s
        if args.stage!='extract': print(native_maps(args.root,subject,ref),flush=True)
        if args.stage!='spatial':
            for d in ['retmapclw','retmapccw']: print(extract(args.root,subject,d),flush=True)


if __name__=='__main__':
    main()
