"""Replay the frozen transfer from the archived 162-parcel inputs."""
from external import *
import argparse

def replay(out):
    out.mkdir(exist_ok=True,parents=True)
    args=argparse.Namespace(models=ROUND/'results',clock=HERE/'clock.csv',out=out)
    lock=json.loads((HERE/'results/external_lock.json').read_text())
    assert lock['code']==source_hashes() and sha(args.clock)==lock['clock']
    assert sha(args.models/'lock.json')==LOCK
    orig=json.loads((args.models/"lock.json").read_text())
    if orig["codes"]!=exp.code_hashes():
        raise ValueError("StudyForrest classifier implementation changed")
    states={}
    for key,record in orig["fitted"].items():
        path=args.models/record["file"]
        if sha(path)!=record["sha256"]:
            raise ValueError(path)
        with np.load(path,allow_pickle=False) as items:
            states[key]=dict(items)
    clock=check_clock(args.clock)
    rows=[]
    for (s,session),group in clock.groupby(["subject","session"],sort=True):
        with np.load(HERE/'regional'/f'{s}_{session:03d}.npz',allow_pickle=False) as a:
            matrix,labels,valid,run=a['x'],a['labels'],a['valid'],str(a['key'])
        if list(labels)!=orig["label_order"] or matrix.shape!=(202,162) or len(valid)!=162:
            raise ValueError((run,matrix.shape,"unexpected parcel labels or coverage"))
        scan=exp.base.Scan(matrix,np.asarray(valid,dtype=bool),tuple(labels),np.nan,np.nan,run,"")
        for target,g in group.groupby("direction"):
            idx=g.frame.to_numpy(dtype=int)
            if np.any(idx<0) or np.any(idx>=len(matrix)):
                raise ValueError("Clock volume index is outside the timeseries")
            source=next(d for d in exp.base.DIRECTIONS if d!=target)
            for role in ROLES:
                r=orig["roles"][role]
                pred=[]
                for j in r["members"]:
                    key=f"{int(r['tda'])}_{j}_{source}"
                    mod=exp.FAMILIES[exp.CONFIG[j][0]]
                    pred.append(mod.predict(states[key],scan)[idx])
                signal=exp.combine(np.stack(pred)[None,:,:],list(range(len(pred))))
                angles=exp.corrected(signal,[target],r["offset"])[0]
                if not np.isfinite(angles).all():
                    raise ValueError("Invalid model output")
                rows.extend(dict(subject=s,session=session,frame=int(fr),target=target,source=source,
                                 model=role,target_deg=phi,pred_rad=a)
                            for fr,phi,a in zip(idx,g.physical_deg,angles))
    results=pd.DataFrame(rows)
    if len(results)!=len(clock)*len(ROLES):
        raise ValueError("Unequal test frames")
    results.to_csv(args.out/"external_predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    score(results,args.out)


if __name__=="__main__":
    replay(Path(sys.argv[1]))
