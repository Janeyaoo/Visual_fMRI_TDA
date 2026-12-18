"""Recover StudyForrest-convention physical wedge angles by actual logged flips and aperture centroids."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label

SUBJECTS = ("01","02","03","05")
FRAMES = 202
LAG = 6.0
TR = 1.49
DIRECTIONS = ("retmapccw","retmapclw")


def aperture_angles(path):
    if hashlib.md5(path.read_bytes()).hexdigest() != "3252212c6ba3d5b2e4b474961cbf3c4f":
        raise ValueError("Unexpected aperture set")
    with np.load(path,allow_pickle=False) as z:
        apertures = z["apertures"]
    if apertures.shape != (768,768,469):
        raise ValueError("Unexpected stimulus dimensions")
    basis = np.arange(768) - 383.5
    # Array columns increase to the screen's right. ImageStim's vertical flip places
    # texture row zero at the screen top. Negate the row axis to obtain Cartesian y.
    x = basis @ np.sum(apertures,axis=0,dtype=np.float64)
    y = -basis @ np.sum(apertures,axis=1,dtype=np.float64)
    theta = np.rad2deg(np.arctan2(y,x)) % 360
    # Avoid strided views over the entire volume in the component check.
    masks = np.ascontiguousarray(apertures.transpose(2,0,1))
    if any(label(m>127)[1]!=1 for m in masks):
        raise ValueError("Aperture is not a single connected wedge")
    step = np.diff(np.degrees(np.unwrap(np.radians(np.r_[theta,theta[:1]]))))
    if not (np.isclose(theta[0],45) and np.all((step>0.5)&(step<1.0))):
        raise ValueError("Stimulus progression inconsistent with printed convention")
    return theta


def label_run(path, theta, nvol=FRAMES, reference_s=TR/2, lag=LAG):
    """Return valid (zero-based original-volume, stimulus label) pairs for a complete run."""
    records=list(csv.DictReader(path.open(),delimiter="\t"))
    flips=[r for r in records if r["trial_type"]=="flip"]
    cycles=sum(r["trial_type"]=="cycle" for r in records)
    qc=dict(logged_flips=len(flips), logged_cycle_records=cycles,valid_run=False)
    expected=np.concatenate([np.tile(np.arange(469),4),np.tile(np.arange(468,-1,-1),4)])
    inds=np.asarray([int(float(r["aperture"])) for r in flips])
    times=np.asarray([float(r["onset"]) for r in flips])
    if not np.array_equal(inds,expected) or cycles!=8:
        qc["reason"]="incomplete display events"
        return [],qc
    if any(r["condition"]!="RETWEDGES" for r in flips) or np.any(np.diff(times)<=0):
        raise ValueError(f"Wrong task or nonmonotonic timestamps: {path}")
    block=4*469
    qc.update(valid_run=True,reason="",ccw_start_s=times[0],ccw_last_flip_s=times[block-1],
              cw_start_s=times[block],cw_last_flip_s=times[-1])
    rows=[]
    for frame in range(nvol):
        t_bold=frame*TR+reference_s
        t_stim=t_bold-lag
        for half,direction in enumerate(DIRECTIONS):
            start=half*block
            if times[start]<=t_stim<=times[start+block-1]:
                j=int(np.searchsorted(times,t_stim,side="right")-1)
                physical=float(theta[inds[j]])
                rows.append(dict(frame=frame,direction=direction,cycle=(j//469)%4+1,aperture=int(inds[j]),
                                 physical_deg=physical,quadrant=int(physical//90)+1,
                                 bold_time_s=t_bold,stimulus_time_s=t_stim,flip_onset_s=float(times[j])))
    return rows,qc


def write_csv(path, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build(input_dir, output_dir):
    theta=aperture_angles(input_dir/"apertures_wedge_newtr.npz")
    output_dir.mkdir(parents=True,exist_ok=True)
    frames=[]
    runs=[]
    for subject in SUBJECTS:
        for session in range(1,7):
            if subject=="03" and session==1:
                continue
            prefix=f"sub-{subject}_ses-{session:03d}_task-wedges"
            sidecar=json.loads((input_dir/(prefix+"_part-mag_bold.json")).read_text())
            if sidecar["RepetitionTime"]!=TR:
                raise ValueError("Unexpected scanner TR")
            path=input_dir/(prefix+"_events.tsv")
            rows,qc=label_run(path,theta)
            axis={"subject":subject,"session":session}
            frames.extend(axis|r for r in rows)
            runs.append(axis|qc|{"labeled_volumes":len(rows),"events_sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    write_csv(output_dir/"clock.csv",frames)
    write_csv(output_dir/"clock_run_qc.csv",runs)
    write_csv(output_dir/"clock_aperture_angles.csv",[dict(aperture=i,physical_deg=v) for i,v in enumerate(theta)])
    print(f"{len(runs)} runs audited, {sum(r['valid_run'] for r in runs)} complete, {len(frames)} labeled volumes")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir",type=Path)
    parser.add_argument("output_dir",type=Path)
    args=parser.parse_args()
    build(args.input_dir,args.output_dir)
