"""Summarize label-free registration and parcel coverage across every available scan."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fetch_spatial import SUBJECTS


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('root',type=Path); p.add_argument('out',type=Path)
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    subjects=[]; runs=[]; covers=[]
    for sid in SUBJECTS:
        sub='sub-'+sid; folder=args.root/'spatial'/sub
        subjects.append(json.loads((folder/'spatial_qc.json').read_text()))
        cov=pd.read_csv(folder/'coverage.csv'); cov.insert(0,'subject',sub); covers.append(cov)
        for d in ['retmapclw','retmapccw']:
            q=json.loads((folder/(d+'_qc.json')).read_text())
            with np.load(folder/(d+'.npz')) as f:
                if f['roi'].shape!=(90,162) or f['wm'].shape!=(90,) or f['csf'].shape!=(90,):
                    raise ValueError(f'{sub}/{d} unexpected time series shape')
                if not np.array_equal(f['roi_ids'],cov.roi_id.to_numpy()) or not f['valid'].all():
                    raise ValueError(f'{sub}/{d} missing measurements or parcel mismatch')
                if any(not np.isfinite(f[name]).all() for name in ['roi','wm','csf']):
                    raise ValueError(f'{sub}/{d} nonfinite time series')
                q.update(n_frames=f['roi'].shape[0],finite_variable_roi=int(f['valid'].sum()),
                         median_run_equivalent_voxels=float(np.median(f['counts'])),
                         minimum_distinct_bold_voxels=int(f['voxels_contributing'].min()))
            runs.append(q)
    people=pd.DataFrame(subjects); scans=pd.DataFrame(runs); coverage=pd.concat(covers,ignore_index=True)
    for name,table in [('spatial_subject_qc',people),('spatial_run_qc',scans),('spatial_parcel_coverage',coverage)]:
        table.to_csv(args.out/(name+'.csv'),index=False)
    tables=[]
    for level,group in [('participant',people),('run',scans),('participant_parcel',coverage)]:
        cols=group.select_dtypes('number').drop(columns=['roi_id'],errors='ignore')
        tables.append(pd.DataFrame({'level':level,'n':len(group),'min':cols.min(),'median':cols.median(),'max':cols.max()}).rename_axis('metric').reset_index())
    summary=pd.concat(tables); summary.to_csv(args.out/'spatial_qc_summary.csv',index=False)
    print(summary.to_string(index=False))


if __name__=='__main__':
    main()
