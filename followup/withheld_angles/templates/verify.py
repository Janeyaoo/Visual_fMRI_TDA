"""Replay fitting with only the anonymous matrices and the fitting code in an isolated directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,shutil,sys,csv,numpy as np
ROOT=Path(__file__).resolve().parent
def rows(f):return list(csv.DictReader(f.open()))
with TemporaryDirectory() as t:
    t=Path(t);shutil.copyfile(ROOT/'fit_blind.py',t/'fit_blind.py');shutil.copytree(ROOT/'blind_inputs',t/'blind_inputs')
    # The executable does not receive, and its isolated source directory does not contain,
    # any seed-to-physical mapping, stimulus labels, scan direction metadata or saved coordinates.
    subprocess.run([sys.executable,t/'fit_blind.py'],cwd=t,check=True)
    b,old=rows(t/'blind_fit/bars.csv'),rows(ROOT/'blind_fit/bars.csv')
    assert len(b)==len(old)==20
    for i,j in zip(b,old):
        assert i['matrix']==j['matrix'] and i['seed']==j['seed']
        for k in ['birth','death','lifetime','edges_at_midpoint','n_h1_bars']:assert abs(float(i[k])-float(j[k]))<1.e-9
    subprocess.run([sys.executable,ROOT/'evaluate.py','--fit',t/'blind_fit','--out',t/'now_unblind'],cwd=t,check=True,stdout=subprocess.DEVNULL)
    results=rows(t/'now_unblind/scores.csv');assert len(results)==20
    for r in results:
        assert abs(float(r['winding'])-1)<1e-8 and float(r['pairwise_circular_dist_discrepancy_deg'])<1e-7
        assert float(r['negative_gaps'])==0 and float(r['tied_gaps'])==int(r['matrix']=='B')
        assert abs(float(r['posthoc_aligned_MAE_deg'])-{'A':15.777159682126307,'B':10.070713698167193}[r['matrix']])<1e-7
    print('Label-free-input replay checks passed for both matrices and all 10 reorderings.')
