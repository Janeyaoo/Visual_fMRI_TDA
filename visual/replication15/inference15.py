"""Replicate the StudyForrest phase-locked H1 and transfer a frozen quadrant decoder."""
import argparse
from dataclasses import dataclass
import gzip
import hashlib
import io
import itertools
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'retinotopy'))
import analyze as ring
sys.path.insert(0, str(HERE.parent / 'quadrants'))
import decode as quad

DISCOVERY = tuple(ring.SUBJECTS)
TEST = ('02', '04', '05', '06', '09', '10', '16', '17', '18', '20')
DIRECTIONS = tuple(ring.DIRECTIONS)
METRICS = ('fullrun_scaled_h1', 'angular_rho', 'shape_scaled_h1')
SEED = 20261201
PERMUTATIONS = 999
QUADRANT_DRAWS = 99_999
PHYSICAL_OFFSET = 15
N_PARCELS = 162


@dataclass
class Scan:
    residual: np.ndarray
    valid: np.ndarray
    labels: tuple
    mean_fd: float
    max_fd: float
    source: str
    digest: str


def hex_digest(data):
    return hashlib.sha256(data).hexdigest()


def clean(roi, motion, wm, csf, labels, valid, source, digest, fd=None):
    roi = np.asarray(roi, dtype=float)
    motion = np.asarray(motion, dtype=float)
    labels = tuple(str(v) for v in labels)
    if roi.shape != (90, N_PARCELS) or motion.shape != (90, 6) or len(labels) != N_PARCELS:
        raise ValueError(f'{source}: expected 90 frames, 162 parcels and 6 motion estimates')
    if len(set(labels)) != N_PARCELS or any('_Vis_' not in v for v in labels):
        raise ValueError(f'{source}: invalid Schaefer seven-network visual labels')
    signals = [np.asarray(v, dtype=float).reshape(-1) for v in (wm, csf)]
    if any(v.shape != (90,) for v in signals):
        raise ValueError(f'{source}: expected 90 tissue values')
    nuisance = np.column_stack([np.ones(90), np.arange(90), motion, *signals])
    if not np.isfinite(nuisance).all():
        raise ValueError(f'{source}: nonfinite confounds')
    mask = np.asarray(valid)
    if mask.shape != (N_PARCELS,) or not np.isin(mask, [False, True]).all():
        raise ValueError(f'{source}: invalid atlas coverage mask')
    mask = mask.astype(bool) & np.isfinite(roi).all(axis=0)
    mask[mask] &= (roi[:, mask].std(axis=0) > 1e-9) & (roi[:, mask].mean(axis=0) > 1e-9)
    if mask.sum() < 8:
        raise ValueError(f'{source}: fewer than eight usable visual parcels')
    data = roi[:, mask]
    data = 100 * (data / data.mean(axis=0) - 1)
    residual = np.zeros((80, N_PARCELS))
    residual[:, mask] = (data - nuisance @ np.linalg.lstsq(nuisance, data, rcond=None)[0])[5:85]
    if fd is None:
        movement = np.abs(np.diff(motion, axis=0))
        fd = np.r_[np.nan, movement[:, :3].sum(axis=1) + 50 * movement[:, 3:].sum(axis=1)]
    fd = np.asarray(fd, dtype=float).reshape(-1)
    if fd.shape != (90,) or not np.isfinite(fd[5:85]).all():
        raise ValueError(f'{source}: invalid framewise displacement')
    return Scan(residual, mask, labels, float(fd[5:85].mean()), float(fd[5:85].max()), source, digest)


def from_regional(root, subject, direction):
    file = root / f'sub-{subject}' / f'{direction}.npz'
    blob = file.read_bytes()
    with np.load(io.BytesIO(blob), allow_pickle=False) as a:
        required = {'roi', 'motion', 'wm', 'csf', 'labels', 'valid'}
        if not required.issubset(a.files):
            raise ValueError(f'{file}: missing fields {required - set(a.files)}')
        if a['labels'].dtype.kind not in ('S', 'U'):
            raise ValueError(f'{file}: use strings for named ROI correspondence')
        labels = a['labels'].astype(str).tolist()
        return clean(a['roi'], a['motion'], a['wm'], a['csf'], labels, a['valid'], str(file),
                     hex_digest(blob), a['fd'] if 'fd' in a.files else None)


def from_legacy(archive, subject, direction):
    stem = f'sub-{subject}/{direction}/regional.'
    image, sidecar, confounds = (archive.read(stem + ext) for ext in ('nii.gz', 'json', 'tsv'))
    m = json.loads(sidecar)
    if abs(m['RepetitionTime'] - 2) > .001 or m['NVolumesTotal'] != 90 or m['NVolumesRemoved'] != 0:
        raise ValueError('Unexpected legacy scan clock')
    idx = [i for i, name in enumerate(m['ROILabels']) if '_Vis_' in name]
    y = np.squeeze(nib.Nifti1Image.from_bytes(gzip.decompress(image)).get_fdata()).T[:, idx]
    v = pd.read_csv(io.BytesIO(confounds), sep='\t')
    return clean(y, v[ring.NUISANCE[:6]], v.white_matter, v.csf, [m['ROILabels'][i] for i in idx],
                 np.ones(N_PARCELS, bool), stem, hex_digest(image + sidecar + confounds),
                 v.framewise_displacement)


def shift_test(distribution, **labels):
    observed = float(distribution[0])
    null = np.asarray(distribution[1:])
    exceed = int(np.sum(null >= observed))
    return dict(**labels, observed=observed, null_median=float(np.median(null)),
                null_95=float(np.quantile(null, .95)), p=(1 + exceed) / (len(null) + 1),
                null_exceedances=exceed, permutations=len(null))


def prepare_geometry(scans, people):
    runs = {direction: [] for direction in DIRECTIONS}
    qc = []
    for subject in people:
        paired = scans[subject, DIRECTIONS[0]].valid & scans[subject, DIRECTIONS[1]].valid
        if paired.sum() < 8:
            raise ValueError(f'{subject}: fewer than eight parcels common to both directions')
        for direction in DIRECTIONS:
            scan = scans[subject, direction]
            y = scan.residual[:, paired]
            y = y - y.mean(axis=1, keepdims=True)
            scale = np.median(pdist(y))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f'{subject}/{direction}: degenerate run')
            runs[direction].append((y / scale).reshape(5, 16, -1))
            qc.append(dict(subject=subject, direction=direction, regions_available=int(scan.valid.sum()),
                           regions_paired=int(paired.sum()), mean_fd=scan.mean_fd, max_fd=scan.max_fd,
                           run_scale=float(scale), file=scan.source, source_sha256=scan.digest))
    return runs, qc


def geometry(scans, people, directory, calibration_offset=None):
    directory.mkdir(parents=True, exist_ok=True)
    runs, qc = prepare_geometry(scans, people)
    pd.DataFrame(qc).to_csv(directory / 'qc.csv', index=False)
    n = len(people)
    rng = np.random.default_rng(SEED)
    directions = {d: np.empty((PERMUTATIONS + 1, n + 1, 3)) for d in DIRECTIONS}
    profiles = np.empty((PERMUTATIONS + 1, n, 2, 16))
    drawn_shifts = np.zeros((PERMUTATIONS + 1, len(DIRECTIONS), n, 5), dtype=np.uint8)
    for it in range(PERMUTATIONS + 1):
        clouds_by_direction = []
        for j, direction in enumerate(DIRECTIONS):
            shifts = rng.integers(16, size=(n, 5)) if it else np.zeros((n, 5), int)
            drawn_shifts[it, j] = shifts
            clouds = ring.phase_clouds(runs[direction], shifts)
            distances = [ring.geometry(cloud) for cloud in clouds]
            group = np.mean(distances, axis=0)
            directions[direction][it] = [ring.metrics(edge) for edge in [*distances, group]]
            clouds_by_direction.append(clouds)
            if it == 0:
                np.savetxt(directory / f'{direction}_group_distances.csv', squareform(group), delimiter=',')
        profiles[it] = [ring.correlation_profiles(a, b) for a, b in zip(*clouds_by_direction)]
    rows = []
    for d in DIRECTIONS:
        for j, person in enumerate((*people, 'group')):
            for k, name in enumerate(METRICS):
                rows.append(shift_test(directions[d][:, j, k], subject=person, direction=d, metric=name))
    def profile_record(name, subject, series):
        rows.append(shift_test(series, subject=subject, direction='cross_direction', metric=name))
    average = profiles.mean(axis=1)
    for j, s in enumerate(people):
        profile_record('physical_stimulus_alignment', s, profiles[:, j, 0, PHYSICAL_OFFSET])
    profile_record('physical_stimulus_alignment', 'group', average[:, 0, PHYSICAL_OFFSET])
    profile_record('best_reverse_minus_best_forward', 'group',
                   average[:, 0].max(axis=-1) - average[:, 1].max(axis=-1))
    if tuple(people) == DISCOVERY:
        old_offset = int(profiles[0, :2, 0].mean(axis=0).argmax())
        valid = profiles[:, 2:].mean(axis=1)
        profile_record('reverse_locked_offset', '/'.join(people[2:]), valid[:, 0, old_offset])
        profile_record('best_reverse_minus_best_forward', '/'.join(people[2:]),
                       valid[:, 0].max(axis=-1) - valid[:, 1].max(axis=-1))
        calibration_offset = int(average[0, 0].argmax())
    else:
        old_offset = None
        if calibration_offset is None:
            raise ValueError('Fixed discovery-five offset required')
        profile_record('reverse_discovery5_locked_offset', 'group', average[:, 0, calibration_offset])
    np.savez_compressed(directory / 'permutation_statistics.npz', **directions, profiles=profiles)
    np.savez_compressed(directory / 'cycle_shifts.npz', shifts=drawn_shifts, subjects=people,
                        directions=DIRECTIONS, axes=('iteration','direction','subject','cycle'))
    summary = pd.DataFrame(rows)
    summary.to_csv(directory / 'summary.csv', index=False)
    p = summary[summary.subject.eq('group')].set_index(['direction', 'metric']).p
    decision = dict(both_H1_pass=bool(all(p[d, METRICS[0]] <= .05 for d in DIRECTIONS)),
                    four_criteria_pass=bool(all(p[d, m] <= .05 for d in DIRECTIONS for m in METRICS[:2])),
                    subjects=list(people), physical_offset=PHYSICAL_OFFSET, discovery5_offset=calibration_offset,
                    original_two_person_offset=old_offset, permutations=PERMUTATIONS, random_seed=SEED)
    (directory / 'protocol.json').write_text(json.dumps(decision, indent=2))
    return calibration_offset


def centered_for_decoder(scan, mask):
    available = scan.valid[mask]
    if available.sum() < 8:
        raise ValueError('Fewer than eight training parcels available in target')
    y = scan.residual[:, mask].copy()
    y -= y[:, available].mean(axis=1, keepdims=True)
    y[:, ~available] = 0  # Imputation at the mean of this frame's measured training parcels.
    return y


def fit_coordinate(scans, source, train):
    mask = np.logical_and.reduce([scans[s, source].valid for s in train])
    if mask.sum() < 8:
        raise ValueError('Insufficient common source-only predictor features')
    patterns = [centered_for_decoder(scans[s, source], mask).reshape(5, 16, -1).mean(axis=0) for s in train]
    templates = quad.unit(np.mean([quad.unit(x) for x in patterns], axis=0))
    source_angles = quad.phase_radians(source)
    coordinates, fit = quad.circular_coordinates(templates, source_angles)
    return mask, templates, coordinates, fit


def freeze_templates(scans, directory):
    """Persist two numeric source-only models before reading the replication subjects."""
    directory.mkdir(parents=True, exist_ok=True)
    models = {}
    for source in DIRECTIONS:
        record = directory / (source + '.json')
        numeric = directory / (source + '.npz')
        inputs = {s: scans[s,source].digest for s in DISCOVERY}
        code = {p.name:hex_digest(p.read_bytes()) for p in (Path(__file__), Path(quad.__file__), Path(ring.__file__))}
        if record.exists():
            locked = json.loads(record.read_text())
            if locked['inputs'] != inputs or locked['code'] != code or locked['model_sha256'] != hex_digest(numeric.read_bytes()):
                raise ValueError(f'Source model provenance or analysis code changed: {record}')
            with np.load(numeric, allow_pickle=False) as model:
                models[source] = (model['mask'], model['templates'], model['coordinates'], locked['fit'])
            continue
        mask, templates, coordinates, fit = fit_coordinate(scans, source, DISCOVERY)
        np.savez_compressed(numeric, mask=mask, templates=templates, coordinates=coordinates)
        record.write_text(json.dumps(dict(source=source, train=DISCOVERY, inputs=inputs, code=code,
                              fit=fit, model_sha256=hex_digest(numeric.read_bytes())), indent=2, default=float))
        models[source] = (mask, templates, coordinates, fit)
    return models


def predict(scans, source, target, train, tests, frozen=None):
    mask, templates, coordinates, fit = frozen if frozen is not None else fit_coordinate(scans, source, train)
    source_angles = quad.phase_radians(source)
    target_angles = quad.phase_radians(target)
    rows = []
    imputed = []
    for s in tests:
        if s in train:
            raise ValueError('Held-out subject appears in training')
        scan = scans[s, target]
        missing = int(np.sum(mask & ~scan.valid))
        imputed.append(dict(subject=s, source=source, target=target, n_train_features=int(mask.sum()),
                            n_observed=int(mask.sum()) - missing, n_imputed=missing))
        frames = centered_for_decoder(scan, mask)
        for model, angles in [('H1_coordinate', coordinates), ('ROI_template', source_angles)]:
            estimated = quad.decode_frames(frames, templates, angles)
            rows.extend(dict(subject=s, source=source, target=target, frame=int(i), model=model,
                             target_rad=float(target_angles[i % 16]), pred_rad=float(value))
                        for i, value in enumerate(estimated))
    return rows, dict(train='|'.join(train), test='|'.join(tests), source=source, target=target,
                      n_train_features=int(mask.sum()), train_features='|'.join(np.asarray(scans[train[0], source].labels)[mask]),
                      **fit), imputed


def summarize_predictions(predictions):
    overall, individual = [], []
    for (source, target, model), subset in predictions.groupby(['source', 'target', 'model']):
        details = dict(source=source, target=target, model=model)
        counts = []
        errors = []
        for person, block in subset.groupby('subject'):
            block = block.sort_values('frame')
            if not np.array_equal(block.frame, np.arange(80)):
                raise ValueError('Expected one complete target scan')
            actual = quad.quadrant(block.target_rad)
            predicted = quad.quadrant(block.pred_rad)
            if not np.array_equal(np.bincount(actual, minlength=4), np.full(4, 20)):
                raise ValueError('Unbalanced target quadrants')
            hits = np.array([(predicted == np.roll(actual, k)).sum() for k in range(16)])
            error = float(np.rad2deg(np.abs(np.angle(np.exp(1j * (block.pred_rad - block.target_rad))))).mean())
            individual.append(dict(**details, subject=person, hits=int(hits[0]), ba=hits[0] / 80, circular_mae_deg=error))
            counts.append(hits)
            errors.append(error)
        # Exact dynamic program over all 16^N run-wise shifts, including ties at the observation.
        hist = np.array([1], dtype=np.int64)
        for hits in counts:
            hist = np.convolve(hist, np.bincount(hits, minlength=81))
        n = len(counts)
        observed = int(sum(v[0] for v in counts))
        total = 16 ** n
        if int(hist.sum()) != total:
            raise ValueError('Exact phase-shift enumeration overflow')
        tail = int(hist[observed:].sum())
        rng = np.random.default_rng(SEED)
        shift = rng.integers(16, size=(QUADRANT_DRAWS, n))
        sims = np.asarray(counts)[np.arange(n), shift].sum(axis=1)
        overall.append(dict(**details, n_subjects=n, frames=80*n, hits=observed, ba=observed/(80*n),
                            circular_mae_deg=np.mean(errors), tail=tail, shifts=total, p_shift=tail/total,
                            mc_draws=QUADRANT_DRAWS, mc_seed=SEED,
                            p_shift_mc=(1+np.sum(sims>=observed))/(1+QUADRANT_DRAWS)))
    summary = pd.DataFrame(overall)
    for _, group in summary.groupby('model'):
        for key in ['p_shift','p_shift_mc']:
            p = group[key].sort_values()
            if len(p) != 2:
                raise ValueError('Two transfer directions required')
            summary.loc[p.index, key+'_holm_two'] = np.minimum(1, np.maximum.accumulate(p.to_numpy() * [2, 1]))
    per_person = pd.DataFrame(individual)
    paired = per_person.pivot(index=['source','target','subject'], columns='model', values='ba').reset_index()
    paired['delta_h1_minus_roi'] = paired.H1_coordinate - paired.ROI_template
    return summary, per_person, paired


def quadrants(scans, directory, legacy, frozen=None):
    directory.mkdir(parents=True, exist_ok=True)
    predictions, fits, masks = [], [], []
    for source, target in (DIRECTIONS, DIRECTIONS[::-1]):
        folds = [(tuple(s for s in DISCOVERY if s != test), (test,)) for test in DISCOVERY] if legacy else [(DISCOVERY, TEST)]
        for train, test in folds:
            model = None if legacy else frozen[source]
            rows, fit, missing = predict(scans, source, target, train, test, model)
            predictions.extend(rows); fits.append(fit); masks.extend(missing)
    pred = pd.DataFrame(predictions)
    pred.to_csv(directory / 'predictions.csv.gz', index=False, compression={'method':'gzip','mtime':0})
    pd.DataFrame(fits).to_csv(directory / 'fold_parameters.csv', index=False)
    pd.DataFrame(masks).to_csv(directory / 'roi_coverage.csv', index=False)
    summary, people, differences = summarize_predictions(pred)
    summary.to_csv(directory / 'summary.csv', index=False)
    people.to_csv(directory / 'participants.csv', index=False)
    differences.to_csv(directory / 'individual_differences.csv', index=False)
    comparisons = []
    for (source, target), block in differences.groupby(['source','target']):
        delta = np.rint(80 * block.delta_h1_minus_roi.to_numpy()).astype(int)
        signs = np.array(list(itertools.product((-1, 1), repeat=len(delta))))
        totals = signs @ delta
        observed = int(delta.sum())
        comparisons.append(dict(source=source, target=target, n_subjects=len(delta),
                                mean_delta=float(delta.mean()/80), h1_wins=int((delta>0).sum()),
                                ties=int((delta==0).sum()), n_exchanges=len(totals),
                                p_h1_greater=float(np.mean(totals>=observed)),
                                p_two_sided=float(np.mean(np.abs(totals)>=abs(observed)))))
    comparisons = pd.DataFrame(comparisons)
    ordered = comparisons.p_h1_greater.sort_values()
    comparisons.loc[ordered.index, 'p_h1_greater_holm_two'] = np.minimum(1, np.maximum.accumulate(ordered.to_numpy()*[2,1]))
    comparisons.to_csv(directory / 'model_comparison.csv', index=False)


def check_legacy(directory):
    reference = HERE.parent / 'retinotopy' / 'results'
    maximum = {}
    with np.load(directory / 'discovery5' / 'permutation_statistics.npz') as measured, np.load(reference / 'permutation_statistics.npz') as expected:
        for key in ('profiles', *DIRECTIONS):
            maximum[key] = float(np.abs(measured[key] - expected[key]).max())
            np.testing.assert_allclose(measured[key], expected[key], atol=1e-12, rtol=1e-12)
    idx = ['source','target','subject','model','frame']
    def read(file): return pd.read_csv(file, dtype={'subject':str}).set_index(idx).sort_index()
    pp = read(directory / 'quadrants5' / 'predictions.csv.gz')
    old = read(HERE.parent / 'quadrants' / 'predictions.csv.gz')
    if not pp.index.equals(old.index): raise ValueError('Legacy quadrant rows changed')
    circular = np.angle(np.exp(1j*(pp.pred_rad-old.pred_rad)))
    maximum['prediction_radians'] = float(np.abs(circular).max())
    np.testing.assert_allclose(circular, 0., atol=1e-12)
    summary = pd.read_csv(directory / 'quadrants5' / 'summary.csv').sort_values(['source','model'])
    old = pd.read_csv(HERE.parent / 'quadrants' / 'summary.csv').sort_values(['source','model'])
    np.testing.assert_allclose(summary.p_shift, old.p_shift, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(summary.p_shift_holm_two, old.p_holm_two, rtol=1e-12, atol=1e-15)
    (directory / 'regression_check.json').write_text(json.dumps(dict(legacy_subjects=DISCOVERY,
        legacy_prediction_rows=len(pp), permutations=PERMUTATIONS, max_abs_error=maximum, passed=True), indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['legacy-check','discovery','replicate'])
    ap.add_argument('--input',type=Path,required=True,help='Legacy ZIP for regression, or regional/ root for unified extraction')
    ap.add_argument('--out',type=Path,required=True)
    args = ap.parse_args()
    if args.stage == 'legacy-check':
        with ZipFile(args.input) as z:
            scans = {(s,d):from_legacy(z,s,d) for s,d in itertools.product(DISCOVERY,DIRECTIONS)}
    else:
        scans = {(s,d):from_regional(args.input,s,d) for s,d in itertools.product(DISCOVERY,DIRECTIONS)}
    if len({scan.labels for scan in scans.values()}) != 1:
        raise ValueError('Atlas region names or ordering changed between runs')
    offset = geometry(scans, DISCOVERY, args.out / 'discovery5')
    if args.stage == 'legacy-check':
        quadrants(scans, args.out / 'quadrants5', True)
        check_legacy(args.out)
    else:
        frozen = freeze_templates(scans, args.out / 'source_models')
        if args.stage == 'replicate':
            scans.update({(s,d):from_regional(args.input,s,d) for s,d in itertools.product(TEST,DIRECTIONS)})
            if len({scan.labels for scan in scans.values()}) != 1:
                raise ValueError('Source and target atlas labels or ordering differ')
            geometry(scans, TEST, args.out / 'replication10', offset)
            geometry(scans, tuple(sorted(DISCOVERY + TEST)), args.out / 'pooled15', offset)
            quadrants(scans, args.out / 'quadrants5to10', False, frozen)
    print('Completed', args.stage, str(args.out), flush=True)


if __name__ == '__main__': main()
