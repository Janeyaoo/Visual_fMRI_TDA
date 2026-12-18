"""Optional reconstruction of the bundled external input matrices from provider data."""
import argparse
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'cycles/code'))
import run_benchmark as benchmark

def main(visual,out):
    labels=next(iter(benchmark.load_sf(ROOT/'visual','discovery',benchmark.sf.DISCOVERY).values())).labels
    out.mkdir(parents=True,exist_ok=False)
    seen=set()
    for sub,session,direction,scan,frames,truth in benchmark.original_external_runs(visual,labels):
        name=f'{sub}_{session:03d}.npz'
        if name in seen:
            continue
        fields=dict(x=scan.residual,valid=scan.valid,labels=labels,key=scan.source)
        with np.load(ROOT/'visual/cneuromod_retinotopy_external/regional'/name,allow_pickle=False) as ref:
            for key,value in fields.items():
                np.testing.assert_array_equal(value,ref[key])
        np.savez_compressed(out/name,**fields)
        seen.add(name)
    assert len(seen)==22
    print('Verified all 22 run matrices against the external HDF5 and parcel labels.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('visual',type=Path,help='Parent of cneuromod_retinotopy_external with original inputs and clock.csv')
    p.add_argument('out',type=Path,help='Fresh output directory')
    args=p.parse_args()
    main(args.visual,args.out)
