"""Select and freeze on the original five; use the frozen models for single-frame transfer."""
import argparse
import hashlib
import itertools
import json
import platform
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import inference15 as base
import curve
import ridge
import weighted

FAMILIES = {"weighted": weighted, "curve": curve, "ridge": ridge}
DEFAULTS = {"reliability_power": 0, "kernel": "knn3", "h1_fraction": 1.0}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    files = [HERE/"protocol.md", Path(__file__), Path(base.__file__), Path(base.quad.__file__),
             Path(base.ring.__file__), HERE/"audit.py", *(Path(mod.__file__) for mod in FAMILIES.values())]
    return {p.name: digest(p) for p in files}


def grid():
    return {family+":"+json.dumps(p, sort_keys=True, separators=(",", ":")): (family, p)
            for family, mod in FAMILIES.items() for p in mod.candidates()}


def original_key():
    return next(k for k, (f, p) in grid().items() if f == "weighted" and p == DEFAULTS)


def read_scans(path, subjects):
    scans = {(s, d):base.from_regional(path, s, d) for s in subjects for d in base.DIRECTIONS}
    if len({r.labels for r in scans.values()}) != 1:
        raise ValueError("Atlas label order differs")
    return scans


def train_model(scans, train, source, family, params, tda):
    training = {(s, source): scans[s, source] for s in train}
    return FAMILIES[family].fit(training, train, source, params, tda)


def angles_for(scan_direction):
    return np.tile(base.quad.phase_radians(scan_direction), 5)


def evaluate(test, truth):
    if test.shape != (80,) or not np.isfinite(test).all():
        raise ValueError("Nonfinite prediction or unexpected number of frames")
    correct = base.quad.quadrant(test) == base.quad.quadrant(truth)
    error = np.rad2deg(np.abs(np.angle(np.exp(1j*(test-truth)))))
    return int(correct.sum()), float(error.sum())


def collect_discovery(scans, people):
    rows = []
    for ntrain in (len(people)-1, len(people)-2):
        for train in itertools.combinations(people, ntrain):
            for source, target in (base.DIRECTIONS, base.DIRECTIONS[::-1]):
                truth = angles_for(target)
                for key, (family, params) in grid().items():
                    for tda in (False, True):
                        model = train_model(scans, train, source, family, params, tda)
                        for s in sorted(set(people)-set(train)):
                            angle = FAMILIES[family].predict(model, scans[s,target])
                            hits, error = evaluate(angle, truth)
                            rows.append(dict(train="|".join(train), n_train=ntrain, subject=s,
                                             target=target, tda=tda, config=key, hits=hits, error_deg_sum=error))
    return pd.DataFrame(rows)


def rank(scores):
    totals = scores.groupby(["tda","config"], as_index=False).agg(
        hits=("hits","sum"), error_deg_sum=("error_deg_sum","sum"), test_scans=("hits","size"))
    totals["accuracy"] = totals.hits/(80*totals.test_scans)
    totals["mae_deg"] = totals.error_deg_sum/(80*totals.test_scans)
    return totals.sort_values(["tda","hits","mae_deg","config"], ascending=[True,False,True,True])


def choose(ranking, tda):
    return ranking.loc[ranking.tda==tda,"config"].iloc[0]


def configurations(ranking):
    selected, other = choose(ranking, True), choose(ranking, False)
    return {"tda_selected": (selected, True), "ordinary_selected": (other, False),
            "matched_ablation": (selected, False), "original_tda": (original_key(), True),
            "original_template": (original_key(), False)}


def develop(regional, out):
    lock_file = out/"lock.json"
    if lock_file.exists():
        raise FileExistsError(f"Completed freeze already exists: {lock_file}")
    out.mkdir(parents=True, exist_ok=True)
    people = base.DISCOVERY
    scans = read_scans(regional, people)
    scores = collect_discovery(scans, people)
    scores.to_csv(out/"discovery_folds.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    outer = scores[scores.n_train==len(people)-1]
    inner = scores[scores.n_train==len(people)-2]
    ranking = rank(outer)
    ranking.to_csv(out/"discovery_grid.csv",index=False)
    nested_rows = []
    for person in people:
        allowed = inner[inner.subject.ne(person) & inner.train.map(lambda x: person not in x.split("|"))]
        inner_rank = rank(allowed)
        assert inner_rank.test_scans.eq(8).all()
        for label, (key, tda) in configurations(inner_rank).items():
            test = outer[outer.subject.eq(person) & outer.tda.eq(tda) & outer.config.eq(key)]
            assert len(test)==2
            nested_rows.append(dict(subject=person,model=label,config=key,hits=int(test.hits.sum()),
                                    frames=160,mae_deg=float(test.error_deg_sum.sum()/160)))
    pd.DataFrame(nested_rows).to_csv(out/"discovery_nested.csv",index=False)
    fits = {}
    for label, (key, tda) in configurations(ranking).items():
        family, params = grid()[key]
        record = dict(family=family,params=params,use_tda=tda,directions={})
        for source in base.DIRECTIONS:
            model = train_model(scans, people, source, family, params, tda)
            path = out/f"{label}_{source}.npz"
            if any(np.asarray(value).dtype.hasobject for value in model.values()):
                raise TypeError("Model must contain portable arrays")
            np.savez_compressed(path, **model)
            record["directions"][source] = {"file":path.name,"sha256":digest(path)}
        fits[label]=record
    data = dict(freeze_time=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),train=list(people),
                atlas_labels=list(next(iter(scans.values())).labels),
                discovery_input_sha256={f"{s}_{d}":v.digest for (s,d),v in scans.items()},
                source_code=source_hashes(),models=fits,python=platform.python_version(),
                versions={p:version(p) for p in ["numpy","scipy","pandas","ripser","nibabel"]},
                discovery_files={p.name:digest(p) for p in out.glob("discovery*") if p.is_file()})
    lock_file.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    print("Frozen",digest(lock_file))
    for key, value in fits.items():
        print(key,value["family"],value["params"])


def test(regional, out):
    frozen = out/"lock.json"
    lock = json.loads(frozen.read_text())
    if source_hashes()!=lock["source_code"] or tuple(lock["train"])!=base.DISCOVERY:
        raise ValueError("Frozen code, protocol or training subjects differ")
    for filename, sha in lock["discovery_files"].items():
        if digest(out/filename)!=sha:
            raise ValueError(filename)
    models={}
    for label, rec in lock["models"].items():
        for source, obj in rec["directions"].items():
            if digest(out/obj["file"])!=obj["sha256"]:
                raise ValueError("Model differs from frozen record")
            with np.load(out/obj["file"],allow_pickle=False) as raw:
                models[label,source] = dict(raw)
    scans=read_scans(regional,base.TEST)
    if list(next(iter(scans.values())).labels)!=lock["atlas_labels"]:
        raise ValueError("Target and source atlas order differ")
    rows=[]
    for s in base.TEST:
        for source,target in (base.DIRECTIONS,base.DIRECTIONS[::-1]):
            for label,rec in lock["models"].items():
                angle=FAMILIES[rec["family"]].predict(models[label,source],scans[s,target])
                truth=angles_for(target)
                evaluate(angle,truth)
                rows.extend(dict(subject=s,source=source,target=target,frame=i,model=label,
                                 target_rad=truth[i],pred_rad=a) for i,a in enumerate(angle))
    path=out/"test_predictions.csv.gz"
    pd.DataFrame(rows).to_csv(path,index=False,compression={"method":"gzip","mtime":0})
    meta=dict(lock_sha256=digest(frozen),prediction_sha256=digest(path),
              test_input_sha256={f"{s}_{d}":v.digest for (s,d),v in scans.items()})
    (out/"test_manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("Frozen predictions",len(rows),meta["prediction_sha256"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("develop","test"))
    parser.add_argument("regional",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    (develop if a.stage=="develop" else test)(a.regional,a.out)
