"""Fit on five discovery participants; apply the frozen calibrations to new angles."""
from pathlib import Path
import argparse, csv, gzip, hashlib, json, math
from itertools import product
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
METHODS=('raw','mean','accuracy_grid','phase_harmonic')
MODELS=('H1_coordinate','ROI_template')
DIRS=('retmapclw','retmapccw')
DISC=('01','03','14','15','19')
TEST=('02','04','05','06','09','10','16','17','18','20')
DHASH='06e8c7831c665201fbb94ed036df27cdc82abf844592da0cd865c4ab2a3e7198'
THASH='fb27edf5dfe720fd715ad3a8dc7af96d89eac01db90572d43426bb2a4bd7ba7c'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def wrap(a):return math.atan2(math.sin(a),math.cos(a))
def quadrant(p):return math.floor((math.degrees(p)%360)/90)%4
def mean(seq):
    seq=list(seq)
    return math.fsum(seq)/len(seq)
def write_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def load_csv(path,discovery):
    ids=DISC if discovery else TEST
    assert sha(path)==(DHASH if discovery else THASH),path
    blocks=defaultdict(list);truth={}
    with gzip.open(path,'rt') as f:
        for r in csv.DictReader(f):
            model,dr,src,s,i=r['model'],r['target'],r['source'],r['subject'],int(r['frame'])
            t,p=float(r['target_rad']),float(r['pred_rad'])
            assert model in MODELS and dr in DIRS and src in DIRS and dr!=src and s in ids
            assert 0<=i<80 and math.isfinite(p) and math.isfinite(t)
            sign=-1 if dr=='retmapclw' else 1
            assert abs(wrap(t-sign*math.radians(11.25+22.5*(i%16))))<1e-11
            assert truth.setdefault((s,dr,i),t)==t
            blocks[model,dr].append((s,i,t,p))
    assert set(DISC).isdisjoint(TEST)
    for m,d in product(MODELS,DIRS):
        a=blocks[m,d]
        assert len(a)==len(set((s,i) for s,i,t,p in a))==80*len(ids)
        for s0 in ids:
            assert sum(s==s0 for s,i,t,p in a)==80
    return blocks

def transform(raw_angle_rad, one_model_direction_dict, method_id):
    """Apply frozen calibration to one angle; no target labels needed."""
    p=raw_angle_rad; d=one_model_direction_dict
    if method_id=='raw':return p
    if method_id=='mean':return wrap(p+d['delta'])
    if method_id=='accuracy_grid':return wrap(p+d['grid_offset'])
    if method_id=='phase_harmonic':
        return wrap(p+d['delta']+d['beta_cos']*(math.cos(p)-d['mean_cos'])+d['beta_sin']*(math.sin(p)-d['mean_sin']))
    raise ValueError(method_id)

def one_fit(rows):
    cx=mean(math.cos(t-p) for s,i,t,p in rows);sx=mean(math.sin(t-p) for s,i,t,p in rows)
    delta=math.atan2(sx,cx) if math.hypot(sx,cx)>=1e-12 else 0.
    opts=[math.radians(v/4.) for v in range(-45,46)]
    def key(off):
        return (-sum(quadrant(wrap(p+off))==quadrant(t) for s,i,t,p in rows),abs(off-delta),abs(off),off)
    grid=min(opts,key=key)
    mc=mean(math.cos(p) for s,i,t,p in rows);ms=mean(math.sin(p) for s,i,t,p in rows)
    v=[(math.cos(p)-mc,math.sin(p)-ms,math.sin(t-p-delta)) for s,i,t,p in rows]
    cc=mean(c*c for c,s,r in v);ss=mean(s*s for c,s,r in v);cs=mean(c*s for c,s,r in v)
    cy=mean(c*r for c,s,r in v);sy=mean(s*r for c,s,r in v);det=cc*ss-cs*cs
    assert det>1e-12, 'Degenerate predictors'
    x=(ss*cy-cs*sy)/det;y=(cc*sy-cs*cy)/det;b=math.hypot(x,y)
    mult=min(1,0.5/b) if b else 1.
    return dict(n=len(rows),delta=delta,grid_offset=grid,mean_cos=mc,mean_sin=ms,beta_cos=x*mult,beta_sin=y*mult,
                unrestricted_norm=b,cap_applied=bool(mult<1),grid_correct_discovery=-key(grid)[0],grid_n_candidates=len(opts))
def fit(discovery,out):
    a=load_csv(discovery,True);params={m:{d:one_fit(a[m,d]) for d in DIRS} for m in MODELS}
    (out/'fit.json').write_text(json.dumps(dict(protocol_sha256=sha(ROOT/'PROTOCOL.md'),code_sha256=sha(ROOT/'calibrate.py'),
        discovery_sha256=sha(discovery),discovery_subjects=DISC,units='radians',parameters=params),indent=2)+'\n')
def score(test,out):
    obj=json.loads((out/'fit.json').read_text())
    assert obj['discovery_sha256']==DHASH and sha(ROOT/'calibrate.py')==obj['code_sha256'] and sha(ROOT/'PROTOCOL.md')==obj['protocol_sha256']
    a=load_csv(test,False);frames=[];groups=defaultdict(list)
    for m,d in product(MODELS,DIRS):
        for s,i,t,p in a[m,d]:
            for name in METHODS:
                pred=transform(p,obj['parameters'][m][d],name)
                hit=int(quadrant(pred)==quadrant(t));err=math.degrees(abs(wrap(pred-t)))
                frames.append(dict(subject=s,target=d,frame=i,model=m,method=name,target_rad=t,original_rad=p,
                                   predicted_rad=pred,correct=hit,absolute_error_deg=err))
                for ss,dd in product((s,'all'),(d,'both')):groups[m,name,ss,dd].append((hit,err))
    scores=[]
    for (m,name,s,d),vals in sorted(groups.items()):
        n=len(vals);hits=sum(h for h,e in vals)
        scores.append(dict(model=m,method=name,subject=s,target=d,frames=n,hits=hits,
                           accuracy_pct=100*hits/n,mae_deg=mean(e for h,e in vals)))
    assert len(frames)==12800 and len(scores)==264
    write_csv(out/'heldout_scores.csv',[r for r in scores if r['subject']=='all'])
    write_csv(out/'heldout_subject_scores.csv',[r for r in scores if r['subject']!='all'])
    # Use a reproducible gzip stream, with fixed mtime and no filename header.
    import io
    with (out/'frame_predictions.csv.gz').open('wb') as raw, gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as gz, io.TextIOWrapper(gz,newline='') as f:
        w=csv.DictWriter(f,fieldnames=frames[0]);w.writeheader();w.writerows(frames)
    (out/'scoring_manifest.json').write_text(json.dumps(dict(fit_sha256=sha(out/'fit.json'),test_sha256=sha(test),test_subjects=TEST,rows=len(frames),unique_test_frames=1600,summary_sha256=sha(out/'heldout_scores.csv')),indent=2)+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['fit','score']);ap.add_argument('input',type=Path);ap.add_argument('--output',type=Path,default=ROOT)
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    (fit if args.stage=='fit' else score)(args.input,args.output)
