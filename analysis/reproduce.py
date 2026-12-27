"""Verify the supplement offline or rebuild analyses in a new directory."""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys, tempfile
import pandas as pd
ROOT=Path(__file__).resolve().parent
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def cmd(script,*args,cwd=ROOT):
    subprocess.run([sys.executable,'-B',str(ROOT/script),*map(str,args)],cwd=cwd,check=True)
def compare(d,ref,pattern='*.csv*'):
    # Three source diagnostics use full masks, atlas or confound files and are
    # excluded only when the corresponding original inputs are not supplied.
    files=sorted(d.glob(pattern))
    required={p.name for p in ref.glob(pattern)}
    if ref==ROOT/'external/results':
        required -= {'source_clock_metadata.csv','column_audit.csv','aperture_radii.csv'}
    missing=required-{p.name for p in files}
    if missing: raise ValueError(f'Missing results in {d}: {sorted(missing)}')
    if not files: raise ValueError(f'No files in {d}')
    for f in files:
        pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(ref/f.name),
                check_exact=False,rtol=1e-8,atol=1e-7,check_dtype=False)
    print('Verified',len(files),'tables against',ref.name)
def main():
    if not __debug__: raise RuntimeError('Enable Python assertions')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--study',type=Path,help='Extracted Visual_fMRI_TDA directory')
    ap.add_argument('--regional',type=Path,help='Folder of four CNeuroMod HDF5 files')
    ap.add_argument('--display',type=Path,help='Folder of CNeuroMod masks, logs and sidecars')
    ap.add_argument('--bundled-rings',action='store_true',
                    help='Refit the 22 CNeuroMod sessions from the distributed regional inputs')
    ap.add_argument('--simulate',action='store_true')
    ap.add_argument('--out',type=Path,help='New directory to retain outputs')
    args=ap.parse_args()
    if bool(args.regional)!=bool(args.display):ap.error('Use --regional and --display together')
    if args.bundled_rings and args.regional:
        ap.error('Choose bundled ring data or source directories, not both')
    for line in (ROOT/'MANIFEST.sha256').read_text().splitlines():
        sha,name=line.split('  ',1)
        if digest(ROOT/name)!=sha:raise ValueError('Changed file '+name)
    print('Supplement checksums passed.')
    with tempfile.TemporaryDirectory() as tmp:
        work=(args.out.resolve() if args.out else Path(tmp)/'new')
        work.mkdir(exist_ok=False,parents=True)
        geo=ROOT/'geometry_results'
        rev=ROOT/'reversal_results'
        ext=ROOT/'external/results'
        if args.study:
            sf=args.study.resolve()
            for name,sha in json.loads((ROOT/'study/input_sha256.json').read_text()).items():
                if digest(sf/name)!=sha:raise ValueError('Unexpected StudyForrest input '+name)
            geo=work/'geometry_results'
            rev=work/'reversal_results'
            cmd('study/geometry.py',sf,cwd=work)
            cmd('study/reversal.py',sf,'--reference',geo/'reversal.csv','--out',rev,cwd=work)
            compare(geo,ROOT/'geometry_results')
            compare(rev,ROOT/'reversal_results')
        if args.regional or args.bundled_rings:
            ext=work/'external'/'results'
            inputs = ['--offline'] if args.bundled_rings else [args.regional.resolve(),args.display.resolve()]
            cmd('external/analyze.py',*inputs,ext,cwd=work)
            compare(ext,ROOT/'external/results')
        cmd('external/check.py',ext)
        h=ROOT/'hrf/data'
        if args.simulate:
            h=work/'model'
            cmd('hrf/simulate.py','--out',h,cwd=work)
            cmd('hrf/verify.py',h,'--export-bounds',h/'bounds.csv')
            compare(h,ROOT/'hrf/data')
        cmd('hrf/verify.py',h)
        cmd('study/controls.py',geo,rev,ext,work/'checks',cwd=work)
        compare(work/'checks',ROOT/'checks')
        print('All requested comparisons passed.')
if __name__=='__main__':main()
