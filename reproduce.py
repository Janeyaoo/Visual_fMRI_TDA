"""Offline reproduction. All writable analysis paths are in a fresh working copy."""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent
SF = Path('visual/replication15')
CN = Path('visual/cneuromod_retinotopy_external')
THREADS = ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']
os.environ.update({key:'1' for key in THREADS})
os.environ['PYTHONDONTWRITEBYTECODE']='1'

def verify():
    """Verify each archived file independently of the scientific Python stack."""
    lines=(ROOT/'SHA256SUMS').read_text().splitlines()
    for line in lines:
        sha, name = line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('Checksum mismatch: '+name)
    print('Verified',len(lines),'archived files.',flush=True)

def prepare(work):
    """Expand shared inputs only in a separate workspace."""
    for name in ['followup','cycles','visual','rings','radial_distance','ring_phase','figures']:
        shutil.copytree(ROOT/name,work/name,ignore=shutil.ignore_patterns('.*','__pycache__'))
    for target,source in json.loads((ROOT/'shared_inputs.json').read_text()).items():
        dst,src=work/target,work/source
        if not all(f.resolve().is_relative_to(work.resolve()) for f in [dst,src]) or dst.exists():
            raise ValueError(target)
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,dst)

def run(mode, out):
    import pandas as pd
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as temp, (out/'run.log').open('w') as log:
        w=Path(temp)
        os.environ['MPLCONFIGDIR']=str(w/'mpl')
        os.environ['H1OPT_BASE_CODE']=str(w/'cycles/code')
        os.environ['XDG_CACHE_HOME']=str(w/'cache')
        prepare(w)
        def call(script,*args):
            print('Running',script,*args,flush=True)
            log.write(str(script)+' '+ ' '.join(map(str,args))+'\n')
            log.flush()
            result=subprocess.run([sys.executable,str(script),*map(str,args)],cwd=w,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode: raise RuntimeError(f'{script} failed. See {log.name}')
        def check(new, ref):
            pd.testing.assert_frame_equal(pd.read_csv(w/new),pd.read_csv(ROOT/ref),check_dtype=False,
                                         check_exact=False,atol=1e-7,rtol=1e-8)
            print('Matched',ref,flush=True)
        if mode in ['figures','all']:
            dest=out/'figures'
            dest.mkdir()
            call('figures/fig1/draw_workflow.py','--out',dest)
            call('figures/fig2/plot_combined_geometry.py','--out',dest)
            call('figures/fig3/plot_figure4.py','--out',dest/'position_decoding_vertical_bars.pdf','--values',dest/'bar_values.csv')
            check(dest/'bar_values.csv','figures/fig3/bar_values.csv')
            for file in ['study_workflow_main2.pdf','phase_geometry_main2.pdf','position_decoding_vertical_bars.pdf']:
                if (dest/file).stat().st_size<10000: raise ValueError(file)
        if mode in ['analysis','all']:
            reg=SF/'regional'
            call(SF/'inference15.py','replicate','--input',reg,'--out',out/'wedge')
            for key in ['replication10','discovery5','quadrants5to10']:
                check(out/'wedge'/key/'summary.csv',SF/'results/unified'/key/'summary.csv')
            call(SF/'frame_counts.py',reg,out/'wedge/quadrants5to10/predictions.csv.gz',out/'counts')
            for group in ['discovery','heldout']:
                call('rings/geometry/geometry.py',group,'--wedge',reg,'--out',out/'geometry','--jobs',2)
                check(out/'geometry'/group/'participant_pairs.csv',Path('rings/geometry/results')/group/'participant_pairs.csv')
            for stage in ['train','test']:
                call('rings/decoding/radial.py',stage,'--wedge',reg,'--out',out/'radius','--release','rings/protocol/heldout_release.json')
            check(out/'radius/test10/participant_scores.csv','rings/decoding/results/test10/participant_scores.csv')
            call('ring_phase/analyze.py','rings','ring_phase/fit_blind.py','--out',out/'ring_phase')
            check(out/'ring_phase/paired.csv','ring_phase/paired.csv')
            call('radial_distance/analyze_radial_agreement.py','--out',out/'distance')
            check(out/'distance/group_summary.csv','radial_distance/results/group_summary.csv')
            t=Path('followup/withheld_angles/templates')
            for name in ['fit_blind','evaluate','verify']:call(t/(name+'.py'))
            check(t/'evaluation/adjacent_gaps.csv',t/'evaluation/adjacent_gaps.csv')
            f=t.parent/'frames'
            for stage in ['prepare','fit','reveal']:call(f/'frame_probe.py',stage,'--regional',reg)
            call(f/'verify.py')
            check(f/'run_scores.csv',f/'run_scores.csv')
            cal=Path('followup/three_neighbour_followup/fit')
            for stage,cohort in [('fit','discovery5'),('score','replication10')]:
                call(cal/'calibrate.py',stage,cal/'inputs'/(cohort+'_predictions.csv.gz'))
            call(cal/'verify.py')
            call(cal.parent/'paired_tests.py')
            check(cal/'heldout_scores.csv',cal/'heldout_scores.csv')
            check(cal.parent/'paired_tests.csv',cal.parent/'paired_tests.csv')
            shutil.copytree(w/'followup',out/'followup')
            first=SF/'decoder_improvement'
            call(first/'compare.py','test',reg,first/'results')
            call(first/'audit.py',first/'results/test_predictions.csv.gz',out/'first')
            check(out/'first/model_scores.csv',first/'results/model_scores.csv')
            tuned=SF/'decoder_round2'
            call(tuned/'experiment.py','test',reg,tuned/'results')
            call(tuned/'verify.py',tuned/'results/predictions.csv.gz',SF/'decoder_improvement/results/test_predictions.csv.gz',out/'tuned')
            for file in ['model_scores.csv','paired_comparisons.csv']:check(out/'tuned'/file,tuned/'results/audit'/file)
            call(CN/'replay.py',out/'external')
            for file in ['external_scores.csv','external_paired.csv']:check(out/'external'/file,CN/'results'/file)
            blend=SF/'decoder_fusion'
            call(blend/'discovery.py','--project-root','.', '--output',out/'recovered.csv.gz')
            check(out/'recovered.csv.gz',blend/'results/discovery_predictions.csv.gz')
            call(blend/'fusion.py','evaluate','--external-path',out/'external/external_predictions.csv.gz')
            call(blend/'equal_weight_details.py')
            for name in ['scores','paired','equal_weight_details']:
                file=blend/'results'/(name+'.csv')
                check(file,file)
            shutil.copytree(w/blend/'results',out/'blends')
            call('cycles/code/run_benchmark.py','--visual','visual','--results',out/'base/results')
            call('cycles/code/score_benchmark.py','--results',out/'base/results')
            shutil.copytree(w/'cycles/code',out/'base/code')
            opt=Path('cycles/optimized/code')
            call(opt/'h1_optimize.py','--visual','visual','--results',out/'optimized')
            call(opt/'evaluate_locked.py','--visual','visual','--base',out/'base','--results',out/'optimized')
            call(opt/'score_optimized.py','--base',out/'base','--results',out/'optimized')
            for name in ['summary','readout_control','contrasts']:
                check(out/'optimized'/(name+'.csv'),opt.parent/'results'/(name+'.csv'))
        if mode in ['supplement','analysis','all']:
            call(ROOT/'analysis/reproduce.py', '--study', ROOT, '--simulate',
                 '--bundled-rings', '--out', out/'supplement')
        if mode in ['tables','all','analysis','appendix']:
            flags=['--appendix-only'] if mode=='appendix' else []
            call(ROOT/'tables.py', out/'tables','--details',out/'appendix',*flags)
            reference=Path('appendix/results')
            for csv in sorted((ROOT/reference).rglob('*.csv')):
                check(out/'appendix'/csv.relative_to(ROOT/reference),csv.relative_to(ROOT))
            summary=Path('b4/summary.json')
            if json.loads((out/'appendix'/summary).read_text())!=json.loads((ROOT/reference/summary).read_text()):
                raise ValueError('Largest-component summary mismatch')
        if mode in ['tables','all','analysis','supplement']:
            source = ROOT/'analysis' if mode=='tables' else out/'supplement'
            call(ROOT/'r6_tables.py', out/'tables', '--results', source)
            expected = {'Table_2.csv','Table_3.csv'} if mode=='supplement' else {
                p.name for p in (ROOT/'tables').glob('*.csv')
            }
        if mode=='appendix':
            expected={'Table_A4.csv','Table_B1.csv','Table_B4.csv'}
        if mode in ['tables','all','analysis','supplement','appendix']:
            if {p.name for p in (out/'tables').glob('*.csv')} != expected:
                raise ValueError('Unexpected set of exported tables')
            for name in sorted(expected):
                check(out/'tables'/name, 'tables/'+name)
    print('Completed',mode,out)

if __name__=='__main__':
    if not __debug__: raise SystemExit('Use Python without -O to retain scientific assertions.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['verify','prepare','figures','tables','appendix','supplement','analysis','all'])
    parser.add_argument('--out',type=Path,default=Path('reproduced'),help='New directory for results')
    args=parser.parse_args()
    verify()
    if args.mode=='prepare':
        args.out.mkdir(parents=True,exist_ok=False)
        prepare(args.out.resolve())
        for folder in ['analysis', 'tables', 'appendix']:
            shutil.copytree(ROOT/folder, args.out/folder, ignore=shutil.ignore_patterns('.*','__pycache__'))
        for script in ['tables.py','r6_tables.py','prepare_external.py']:
            shutil.copyfile(ROOT/script,args.out/script)
    elif args.mode!='verify':
        run(args.mode,args.out.resolve())
