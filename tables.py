"""Export full-precision table data from archived numerical results."""
from pathlib import Path
import argparse, shutil, subprocess, sys, tempfile
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
sf=root/'visual/replication15'
tuned=sf/'decoder_round2/results/audit'
blends=sf/'decoder_fusion/results'
external=root/'visual/cneuromod_retinotopy_external/results'
opt=root/'cycles/optimized/results'
blind=root/'followup/withheld_angles'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('out',type=Path)
parser.add_argument('--appendix-only',action='store_true',help='Export the three updated appendix tables')
parser.add_argument('--details',type=Path,help='New directory for appendix audit files')
args=parser.parse_args()
if not __debug__:
    parser.error('Run without -O to retain numerical checks')
out=args.out.resolve()
details=args.details.resolve() if args.details else out/'appendix'
updated={'Table_A4','Table_B1','Table_B4'}
provisional={}
out.mkdir(parents=True,exist_ok=False)

def read(p):
    return pd.read_csv(root/p,dtype={'subject':str,'participant':str})

def save(name,df,n):
    assert len(df)==n,(name,len(df),n)
    if name in updated:
        provisional[name]=df
        return
    if args.appendix_only:
        return
    df.to_csv(out/(name+'.csv'),index=False)
    print(name,len(df))

save('Table_1',read(opt/'summary.csv'),36)
sys.path.insert(0,str(sf))
from frame_counts import aggregate
inputs=root/'followup/three_neighbour_followup/fit/inputs'
frames=pd.concat([read(inputs/'discovery5_predictions.csv.gz' if c=='discovery5' else sf/'results/unified/quadrants5to10/predictions.csv.gz').assign(cohort=c) for c in ['discovery5','replication10']])
counts=aggregate(frames)
counts=counts.copy()
counts['accuracy_pct']=100*counts.pop('accuracy')
save('Table_A1',counts,42)
models={'original_template':'physical','original_tda':'single_h1','matched_ablation':'ablation',
        'ordinary_selected':'weighted','tda_selected':'h1'}
both=read(blends/'scores.csv')
for cohort,code in [('studyforrest10','A2'),('cneuromod4','A3')]:
    if code=='A2':
        extra=read(tuned/'model_scores.csv').rename(columns={'accuracy':'metric','mean_angular_error_deg':'mae_deg'})
        single=read(sf/'decoder_improvement/results/model_scores.csv').query('model=="matched_ablation"').copy()
        single=single.rename(columns={'accuracy':'metric','mean_angular_error_deg':'mae_deg'}).assign(model='single_ablation')
        extra=pd.concat([extra,single])
    else:
        extra=read(external/'external_scores.csv').rename(columns={'subject_mean_ba':'metric','subject_mean_mae':'mae_deg'})
    extra.model=extra.model.replace(models)
    extra=extra[extra.model.isin(['single_ablation','single_h1','weighted'])].assign(cohort=cohort)
    df=pd.concat([both[both.cohort.isin([cohort,'discovery5'] if code=='A2' else [cohort])],extra])
    df=df[['cohort','target','model','hits','frames','metric','mae_deg']].copy()
    df['accuracy_pct' if code=='A2' else 'balanced_accuracy_pct']=100*df.pop('metric')
    assert not df.duplicated(['cohort','target','model']).any()
    save('Table_'+code,df,57 if code=='A2' else 30)
a=read(tuned/'paired_comparisons.csv').query('target=="both"').rename(columns={
    'mean_delta_pp':'delta_pp','bootstrap95_low_pp':'ci_low_pp','bootstrap95_high_pp':'ci_high_pp',
    'p_tda_greater':'p_one_sided','p_tda_greater_holm':'p_holm'}).assign(cohort='studyforrest10',model='h1')
b=read(external/'external_paired.csv').query('target=="both"').rename(columns={
    'control':'comparator','delta_ba_pp':'delta_pp','p_holm_within_scope':'p_holm'}).assign(cohort='cneuromod4',model='h1')
c=read(blends/'paired.csv').rename(columns={'p_holm_six':'p_holm'}).assign(model='fusion_h1')
d=read(blends/'equal_weight_details.csv').assign(model='fusion_equal_h1')
joined=pd.concat([a,b,c,d],ignore_index=True)
joined.comparator=joined.comparator.replace(models)
save('Table_A4',joined[['cohort','model','comparator','delta_pp','ci_low_pp','ci_high_pp','p_one_sided','p_holm']],20)

people=[]
for cohort,group in [('discovery','discovery5_loo'),('heldout','test10')]:
    geo=read(f'rings/geometry/results/{cohort}/participant_pairs.csv')
    score=read(f'rings/decoding/results/{group}/participant_scores.csv')
    mae=score[score.target!='both'].pivot(index='subject',columns='target',values='mae').add_suffix('_mae')
    people.append(geo.join(mae,on='subject').assign(cohort=cohort))
b1=pd.concat(people).merge(read('ring_phase/paired.csv'),on='subject',how='left',validate='one_to_one')
assert (b1.seam_ring_minus_wedge[b1.cohort=='heldout']>0).sum()==10
assert (b1.advantage_deg>0).sum()==10
save('Table_B1',b1,15)
delta=read(opt/'contrasts.csv').query('comparator=="h1"')[['cohort','n_cycles','accuracy_delta_pp','p_holm']]
save('Table_B2',delta.rename(columns={'accuracy_delta_pp':'optimized_minus_original_pp'}).merge(
    read(opt/'readout_control.csv'),on=['cohort','n_cycles'],validate='one_to_one'),6)
keys=read(blind/'templates/evaluation/key.csv')
raw=read(blind/'templates/blind_fit/raw_coordinates.csv').query('seed==0')
phases=[]
for direction,group in keys.merge(raw,on=['matrix','blind_index']).groupby('rotation'):
    g=group.sort_values('stimulus_deg')
    t=g.raw_angle_rad.to_numpy()
    phi=np.deg2rad(g.stimulus_deg.to_numpy())
    signs=np.array([1,-1])
    z=np.array([np.exp(1j*(phi-s*t)).mean() for s in signs])
    j=np.argmax(abs(z))
    angle=np.degrees(signs[j]*t+np.angle(z[j]))%360
    gap=(np.roll(angle,-1)-angle+180)%360-180
    phases.append(pd.DataFrame(dict(direction=direction,stimulus_deg=g.stimulus_deg,phase_deg=angle,step_deg=gap)))
save('Table_B3',pd.concat(phases),32)
runs=read(blind/'frames/run_scores.csv')
assert runs.usable.sum()==17 and (runs.holm_30<=.05).sum()==15
save('Table_B4',runs,30)

# Rebuild the former tables first. None of the final table exports serve as inputs.
def complete_appendix():
    def call(script,*args):
        subprocess.run([sys.executable,'-B',root/'appendix'/script,*args],check=True)
    details.mkdir(parents=True,exist_ok=False)
    full=details/'Table_B4_full_frame.csv'
    provisional['Table_B4'].to_csv(full,index=False)
    with tempfile.TemporaryDirectory() as scratch:
        for name,script in [('Table_A4','complete_a4.py'),('Table_B1','b1_discovery_loo.py')]:
            baseline=Path(scratch)/(name+'.csv')
            provisional[name].to_csv(baseline,index=False)
            call(script,'--repo',root,'--baseline',baseline,'--out',details/name[-2:].lower())
    call('check_predictions.py',root,details/'a4/Table_A4.csv')
    call('midpoint_lcc.py','--baseline',full,'--out',details/'b4')
    for name,path in [('Table_A4','a4/Table_A4.csv'),('Table_B1','b1/Table_B1_completed.csv'),
                      ('Table_B4','b4/Table_B4.csv')]:
        shutil.move(details/path,out/(name+'.csv'))
        print(name,len(provisional[name]))

complete_appendix()
