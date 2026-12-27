# CNeuroMod ring reversal

This exploratory analysis tests whether opposite sweeps correspond more closely at the same radius bin or at the same elapsed sweep bin. It uses a different retinotopy study from the one in which the contrast was developed. The four people already contributed to the CNeuroMod wedge analysis. The ring experiment refits templates within each person across sessions. It tests generalization of the contrast, with no claim that StudyForrest model parameters transfer.

## Refit from the included time series

From this directory, run the commands below with the analysis environment and a new destination.

    python analyze.py --offline refit
    python check.py refit

The [regional](regional/) directory contains one compressed NumPy file per participant and session. For each file, `roi` is the 202 × 162 visual time series before per-volume centring, stored in the source float32 precision. `onset_s` contains 8 × 420 numerical flip onsets in seconds. The first four sweeps expand and the next four contract. The extraction checks the mask index of every flip before dropping the redundant indices. The reader reconstructs this order and rematches frames independently at each lag. No stimulus images, whole-brain series, participant forms or free-text log fields are distributed.

The subjects in this task (01, 02, 03 and 05) opted into [open sharing through CONP](https://docs.cneuromod.ca/contents/access.html). [Study and sharing information](https://docs.cneuromod.ca/contents/ethics.html) covers the original project. See [source and reuse notes](../../SOURCES.md) for attribution. Public codes refer only to this dataset.

## Optional reconstruction from original sources

The reference run used Python 3.11, NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.3, ripser 0.6.14 and the h5dump 1.12.1 command. The default reader uses h5py. Alternatively set the H5DUMP environment variable to the h5dump executable. For example, export H5DUMP=h5dump in a shell where h5dump is on PATH. Run from this directory with Python assertions enabled. The downloads require curl. Input files are retrieved into a separate local cache. The original 1,000-column HDF5 files, scans, display logs and stimulus masks are excluded.

    python series.py cache
    python fetch.py cache/display
    python series.py cache --audit-clock
    python analyze.py cache/inputs cache/display rerun --export-inputs extracted
    python check.py rerun

If the public input files are already available, use their directories in the last two commands and skip downloads. The optional --export-inputs argument writes the two arrays per session into a new directory. Both routes refit the same six result tables. Only the original-source route also audits the weighted radii from the masks into aperture_radii.csv. Use results/ for reference values and choose a different output directory for a fresh run. Different SVD signs and coordinate orientations do not affect shortest-arc errors. A frozen copy of the internal plan is in PLAN.md. The plan was written after inspecting session availability and stimulus timing, before computing ring outcomes. Its checksum verifies contents and does not certify priority or public registration.

## Sources and timing

- [CNeuroMod retinotopy](https://docs.cneuromod.ca/datasets/retinotopy.html), [regional processing](https://docs.cneuromod.ca/contents/timeseries.html), [data access](https://docs.cneuromod.ca/contents/access.html) and [St-Laurent et al.](https://doi.org/10.1038/s41597-026-06591-y) describe the external study. The [task code](https://github.com/courtois-neuromod/task_stimuli/blob/79d45b6baa1b0a0b3442683b3b7c2dc478bdcf82/src/tasks/retinotopy.py) sets blank intervals and uses the ring masks in forward then reverse order. Regional and display source manifests include pinned URLs and SHA-256 checksums.
- All 22 ring series in the released participant HDF5 files had complete display logs. Participants 01 and 02 each contributed six sessions, 03 contributed sessions 002–006 and 05 contributed 001 and 003–006. These are the ring runs available in the HDF5 files. The 22 wedge runs in the paper are a different selection. The source clock audit of all ring fMRIPrep confounds found 202 rows per run with no non-steady-state exclusions. The slice-time reference was 0.685 or 0.686 s. We retained the original volume-midpoint convention (0.745 s) at a TR of 1.49 s. Each of eight active sweeps showed 420 masks in about 28 s. We excluded inter-sweep blanks by using the first and last actual flips of each sweep. Because the sweeps are separated by blanks, we did not transfer the StudyForrest endpoint test.
- The mean aperture radius weighted by opacity increased strictly with mask index, with unequal increments. Consecutive sets of 30 indices define 14 ordered bins. They represent approximately equal times, with unequal radial widths. For an expanding or contracting test sweep, the equal-radius bin keeps the same mask-index bin in the training direction. The equal-time bin reverses it. For the labelled-step control the presentation and radius order differ only by reflection and rotation, which preserve the distances compared here.
- We read columns 1–81 and 501–581 (one-based) from each released Schaefer 1,000 time series. A local cross-check verified all 1,000 positive labels per atlas and exact agreement between these columns and all 22 published visual wedge arrays. The optional check_atlas.py takes the previous CNeuroMod working directory containing inputs/ (including subject segmentations and the atlas lookup), the extracted Visual_fMRI_TDA directory and an output folder. It uses nibabel and h5dump. The auxiliary atlas files are unnecessary for estimating the reported ring outcomes.

## Methods and findings

For each participant, we held out one complete session and fitted the opposite sweep direction on the remaining sessions. Within a training session we averaged spatially centred frames by bin and normalized each mean to unit length. We averaged templates equally across training sessions and normalized them again. Each test frame was centred and normalized independently. The direct comparison used Euclidean distances to the two reference templates. Circular predictions used inverse-distance weighting of the three nearest templates. The H1 coordinate used the longest finite bar over F47, midpoint scale, connectedness and integer triangle closure checks, followed by least-squares smoothing. All 44 direction fits succeeded at every lag. Principal component and labelled-step projections used the same neighbours and weights. We averaged errors across frames within direction, then equally across directions, held-out sessions and people.

| Lag | Eligible frames | H1 radius / time (degrees) | PCA radius / time (degrees) | Step radius / time (degrees) | Direct radius / time (unit-vector distance) | People favouring radius for each method |
|---|---:|---:|---:|---:|---:|---:|
| 4 s | 3,317 | 25.09 / 76.55 | 31.88 / 104.49 | 32.89 / 97.14 | 1.040 / 1.449 | 4/4 |
| 6 s | 3,343 | 35.60 / 82.24 | 40.20 / 101.54 | 40.91 / 95.32 | 1.099 / 1.426 | 4/4 |
| 8 s | 3,344 | 68.51 / 75.02 | 79.07 / 97.21 | 79.99 / 94.28 | 1.361 / 1.404 | 3/4 |

At the primary six-second lag the radius match was closer in all four people for every method. At eight seconds, the advantage was smaller and reversed in participant 01. The finding depends on time alignment and extends to ordinary template distances. The comparison cannot separate radius from correlated aperture properties. Frames, repeated sessions and overlapping training sets do not provide independent subjects. We report no confirmatory population test with four people.

## Output files

- runs.csv and source_clock_metadata.csv record display and fMRIPrep audits. column_audit.csv records the auxiliary wedge check.
- aperture_radii.csv and alignment.csv document the aperture metric and frame-to-bin mapping. Volumes, bins, aperture indices and within-sweep flips are zero-based.
- fits.csv records every held-out session, training list, test direction, sample count and coordinate check. The training direction is opposite to the test direction.
- scores.csv, people.csv and summary.csv give held-out directional means, individual means and participant-weighted means. Positive time minus radius favours the radius match. The direct metric is dimensionless and the other methods use degrees.
