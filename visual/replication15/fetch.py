"""Download StudyForrest retinotopy acquisitions, verifying every git-annex MD5."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import requests

HERE=Path(__file__).resolve().parent
MANIFEST=HERE.parent/'retinotopy/raw_wedge_manifest.csv'
COMMIT='f1bbd8ea23ff970fb09d80518eeac232ce73990b'
GITHUB=f'https://raw.githubusercontent.com/psychoinformatics-de/studyforrest-data-aligned/{COMMIT}'
DATAPUB='https://datapub.fz-juelich.de/studyforrest/studyforrest/aligned/'


def fetch(row,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    size=int(row['bytes']); checksum=row['annex_hash']
    if path.exists():
        if path.stat().st_size==size and hashlib.md5(path.read_bytes()).hexdigest()==checksum: return 'verified '+str(path)
        raise ValueError(f'Existing acquisition differs from manifest: {path}')
    partial=path.with_suffix('.partial')
    for retry in range(4):
        try:
            digest=hashlib.md5();count=0
            with requests.get(row['s3'],stream=True,timeout=(15,60)) as response,partial.open('wb') as output:
                response.raise_for_status()
                for block in response.iter_content(1024*1024):
                    output.write(block);count+=len(block);digest.update(block)
            if size!=count or digest.hexdigest()!=checksum: raise ValueError(f'Checksum mismatch: {path}')
            partial.replace(path);return 'received '+str(path)
        except (requests.RequestException,ValueError):
            if retry==3: raise
            time.sleep(2**retry)


def author_record(args):
    row,suffix=args;s=row['subject'];t=row['task'];name=f'{s}_task-{t}_run-1_bold{suffix}'
    url=f'{GITHUB}/{s}/in_bold3Tp2/{name}'
    response=requests.get(url,timeout=30);response.raise_for_status();pointer=response.text.strip()
    key=pointer.split('.git/annex/objects/',1)[1];m=re.fullmatch(r'MD5E-s(\d+)--([a-f0-9]{32})\.(?:txt|nii\.gz)',key.rsplit('/',1)[1]);assert m
    rel=f'author_aligned/{s}/{t}'+('.par' if suffix.endswith('txt') else '.nii.gz')
    return dict(subject=s,task=t,run=1,bytes=int(m[1]),annex_hash=m[2],pointer_url=url,s3=DATAPUB+'.git/annex/objects/'+key,local=rel)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('storage',type=Path);parser.add_argument('--raw',action='store_true');args=parser.parse_args()
    with MANIFEST.open() as f: rows=[r for r in csv.DictReader(f) if r['run']=='1']
    assert len(rows)==30 and len({r['subject'] for r in rows})==15
    with ThreadPoolExecutor(max_workers=8) as pool:
        if args.raw:
            rows=[{**r,'local':'raw/'+r['subject']+'/'+r['task']+'.nii.gz'} for r in rows]
        else:
            rows=list(pool.map(author_record,[(r,x) for r in rows for x in ('.nii.gz','_mcparams.txt')]))
            with (HERE/'author_aligned_manifest.csv').open('w') as csvfile:
                writer=csv.DictWriter(csvfile,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
        print(len(rows),sum(int(r['bytes']) for r in rows),flush=True)
        for message in pool.map(lambda r:fetch(r,args.storage/r['local']),rows):print(message,flush=True)
