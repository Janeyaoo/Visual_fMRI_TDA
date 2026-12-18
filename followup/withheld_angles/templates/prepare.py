"""Prepare scrambled brain-pattern matrices and a separate evaluation key. No coordinates are loaded."""
from pathlib import Path
import argparse, hashlib, json, csv, numpy as np
ROOT=Path(__file__).resolve().parent
def prepare(source,dest):
    inputs=dest/'blind_inputs';keys=dest/'evaluation'; inputs.mkdir(exist_ok=True,parents=True);keys.mkdir(exist_ok=True)
    rng=np.random.default_rng(20261204); records=[];meta={}
    for file,scan,sign in [('A','retmapclw',-1),('B','retmapccw',1)]:
        archive=source/(scan+'.npz')
        with np.load(archive,allow_pickle=False) as z: x=z['templates']
        assert x.shape==(16,162)
        shuffle=rng.permutation(16)
        np.save(inputs/(file+'.npy'),x[shuffle],allow_pickle=False)
        meta[file]={'source_file':archive.name,'source_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'matrix_sha256':hashlib.sha256((inputs/(file+'.npy')).read_bytes()).hexdigest()}
        for i,j in enumerate(shuffle):
            records.append(dict(matrix=file,blind_index=i,acquisition_step=int(j),rotation=scan,stimulus_deg=(sign*(11.25+22.5*int(j)))%360))
    with (keys/'key.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    (keys/'source.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--out',type=Path,default=ROOT);a=p.parse_args();prepare(a.source,a.out)
