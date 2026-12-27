# Data sources and reuse

## StudyForrest

- [Retinotopic mapping data paper](https://doi.org/10.1038/sdata.2016.93) and [OpenNeuro ds000113, version 1.3.0](https://openneuro.org/datasets/ds000113/versions/1.3.0). The data paper describes the [PDDL](https://opendatacommons.org/licenses/pddl/1-0/) dedication for the data it releases.
- [Motion-corrected images at the pinned revision](https://github.com/psychoinformatics-de/studyforrest-data-aligned/tree/f1bbd8ea23ff970fb09d80518eeac232ce73990b) and [stimulus movie source](https://github.com/psychoinformatics-de/studyforrest-data-phase2/tree/01ed46012d5a6bcb384e8a5e6b0be62824cb09a3/code/stimulus/retinotopic_mapping/videos). The [input manifest](visual/replication15/author_aligned_manifest.csv) records wedge sources. No movies are included.
- The [Schaefer atlas paper](https://doi.org/10.1093/cercor/bhx179) describes the parcellation. This archive uses the 162 visual labels from the seven-network 1,000-parcel ordering. See visual/replication15/atlas.py and spatial.py.
- Wedges are in visual/replication15/regional. Rings are in rings/data/regional. Each has 15 participants × two directions. Each NPZ stores roi (90 volumes × 162 columns), wm, csf, motion, fd, labels, roi_ids and valid. The analysis uses 80 frames after nuisance regression and cropping. See [the wedge plan](visual/replication15/locked_plan.md) and [the ring protocol](rings/geometry/protocol_source.md).
- Figure 1 includes a processed anatomical slice and colour overlays from participant 01. Its measured inputs are identified by [hashes](figures/fig1/provenance.json). No full anatomical volume is included. Confirm the source-specific terms for the aligned and anatomical derivatives before distribution.

## CNeuroMod

- [Retinotopy](https://docs.cneuromod.ca/datasets/retinotopy.html), [time series](https://docs.cneuromod.ca/contents/timeseries.html) and [data paper](https://doi.org/10.1038/s41597-026-06591-y). See the provider's [access conditions](https://docs.cneuromod.ca/contents/access.html), [license](https://docs.cneuromod.ca/contents/license.html) and [citation and acknowledgement guidance](https://docs.cneuromod.ca/HOWTOCITE.html).
- The four participants used here (01, 02, 03, 05) are in the CC0 group. No restricted participant 04 data from CNeuroMod are included. StudyForrest 04 is unrelated. Third-party stimuli are excluded.
- visual/cneuromod_retinotopy_external/regional contains 22 NPZ files indexed by participant and session. Each file contains x (202 × 162), labels, valid and the original dataset key. clock.csv maps eligible frame indices to physical angles and directions. The source had 23 wedge runs. One incomplete display log was excluded. See clock_run_qc.csv.
- [Pinned source](https://github.com/courtois-neuromod/retinotopy.timeseries/tree/59594f9b3a9a2a5bf02d129572509dde16b6bb13/timeseries/schaefer1000), [input checksums](visual/cneuromod_retinotopy_external/inputs.csv) and [external lock](visual/cneuromod_retinotopy_external/results/external_lock.json). To validate the packaged arrays against separately obtained HDF5 files, subject segmentations and atlas order, see `python prepare_external.py --help`. Place the original inputs under cneuromod_retinotopy_external/inputs and the provided clock.csv one level above inputs. Pass the parent of cneuromod_retinotopy_external as the first argument.

### Cross-session ring analysis

The [retinotopy task](https://docs.cneuromod.ca/datasets/retinotopy.html) and [public sharing list](https://docs.cneuromod.ca/contents/access.html) identify the four eligible participants used in this analysis. The [ethics documentation](https://docs.cneuromod.ca/contents/ethics.html) distinguishes the MRI study and the participants’ decisions to share data. Reusers should check any requirements applicable to their own research.

- [Ring inputs](analysis/external/regional/) are derived from the [four pinned HDF5 files](analysis/external/regional_sources.csv) and the [timing sources](analysis/external/display_sources.json). They contain the 162 visual columns and numeric flip onsets only. Full regional downloads, original acquisition metadata, videos, masks and event files are excluded.
- [Extraction and reanalysis](analysis/external/README.md) includes the original source route, the compact offline route, checks of the visual column selection and an audit of display timing. Only the original source route requires the stimulus masks to recompute the aperture radius curve.
- [StudyForrest input checksums](analysis/study/input_sha256.json) tie the lag analysis to the repository's regional time series, cohort identifiers and locked predictions. The [haemodynamic model](analysis/hrf/) uses only simulated inputs.

## Attribution

Cite the source studies and respect the terms for each original dataset and third-party asset. No additional license is granted here for author-created material.
