"""Retrieve pointer-verified official StudyForrest transforms and tissue masks."""
import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

SUBJECTS=['01','02','03','04','05','06','09','10','14','15','16','17','18','19','20']
REV='0afa47d792c28d493a79ca8854c4ffa1a015347f'
REPO='https://raw.githubusercontent.com/psychoinformatics-de/studyforrest-data-templatetransforms/' + REV + '/'
STORAGE='https://datapub.fz-juelich.de/studyforrest/studyforrest/templatetransforms/'
SOURCES=['bold3Tp2/brain.nii.gz','bold3Tp2/brain_mask.nii.gz',
         'bold3Tp2/in_grpbold3Tp2/tmpl2subj_warp.nii.gz',
         't1w/brain_seg.nii.gz','t1w/in_bold3Tp2/xfm_6dof.mat']
GROUP=['brain.nii.gz','from_mni/MNI152_T1_1mm_brain_mask.nii.gz','xfm/tmpl2mni_12dof.mat']


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('out',type=Path)
    args=ap.parse_args(); args.out.mkdir(exist_ok=True,parents=True)
    paths=['templates/grpbold3Tp2/'+p for p in GROUP]+['sub-'+s+'/'+p for s in SUBJECTS for p in SOURCES]
    def one(p):
        for i in range(4):
            try:
                ptr=requests.get(REPO+p,timeout=20); ptr.raise_for_status()
                ref=ptr.text.strip(); url=STORAGE+ref[ref.index('.git/annex/objects/'):]
                key=re.search(r'(MD5|SHA256)E-s(\d+)--([a-f0-9]+)',ref)
                if key is None: raise ValueError('Unknown object key for '+p)
                alg=key[1].lower(); size=int(key[2]); checksum=key[3]
                if size>12_000_000: raise ValueError('Individual template member exceeds size budget')
                if alg=='sha256':
                    url='https://gin.g-node.org/studyforrest/imagespace-transformations/raw/master/'+p
                dest=args.out/p; dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.is_file() and hashlib.new(alg,dest.read_bytes()).hexdigest()==checksum:
                    return dict(path=p,bytes=size,url=url,algorithm=alg,checksum=checksum)
                response=requests.get(url,timeout=(15,70))
                if response.status_code==404:
                    url=STORAGE+p
                    response=requests.get(url,timeout=(15,70))
                response.raise_for_status()
                blob=response.content
                if len(blob)!=size or hashlib.new(alg,blob).hexdigest()!=checksum:
                    raise ValueError('Checksum mismatch for '+p)
                tmp=dest.with_name(dest.name+'.partial'); tmp.write_bytes(blob); tmp.replace(dest)
                return dict(path=p,bytes=size,url=url,algorithm=alg,checksum=checksum)
            except (requests.RequestException,ValueError):
                if i==3: raise
                time.sleep(2**i)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows=[]
        for idx,row in enumerate(pool.map(one,paths),1):
            rows.append(row)
            if idx%10==0: print(idx,'/',len(paths),'objects',flush=True)
    (args.out/'sources.json').write_text(json.dumps({'commit':REV,'files':rows},indent=2))
    print('Verified',sum(r['bytes'] for r in rows),'bytes in',len(rows),'objects')


if __name__=='__main__':
    main()
