# Decoding Visual Position from Human fMRI Responses Using Persistent Homology

Research data and code for the three figures, Table 1 and Appendices A and B of the manuscript. [中文说明](README_zh.md) · [Result map](RESULTS.md) · [Data sources and terms](SOURCES.md) · [Validation](VALIDATION.md)

**To inspect the results**, open the nine CSV files in [tables](tables/) and the submitted-size artwork in [figures/reference](figures/reference/). No software installation or MRI download is needed to read these results. For the 30 individual wedge scans, see [Table B.4](tables/Table_B4.csv). Rows with disconnected graphs are retained.

## Run locally

Tested with Python 3.11.15 on macOS arm64. From the unpacked folder, use a terminal. The checksum check uses the standard library. Install the pinned scientific packages once. The main workflow then runs offline.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python reproduce.py verify
python -m pip install -r requirements.txt
python reproduce.py all --out reproduced
```

Choose a new output directory for each run. A failed command leaves its diagnostics in run.log under that directory. Keep assertions enabled. For a shorter run choose one command below.

```sh
python reproduce.py tables --out table_check
python reproduce.py figures --out figure_check
python reproduce.py analysis --out analysis_check
```

- **tables** exports nine full-precision CSVs from archived inputs and compares them to the distributed tables. Each row represents a model, condition, participant or run. See [RESULTS.md](RESULTS.md) for units.
- **figures** draws the three figures from their archived numerical inputs and checks plotted decoding values. Figure 1 uses a measured slice and overlays plus task schematics. Its optional SVG converter is rsvg-convert. The Matplotlib PDF fallback worked on the test machine.
- **analysis** reruns wedge and ring analyses, both phase diagnostics, calibration, held-out prediction from frozen models, cross-study transfer, blends and the training-cycle benchmark. It checks numerical outputs against the archive and runs the table export. Comparison tolerance for CSV outputs is 1e-7 absolute and 1e-8 relative. Individual analysis scripts also check input hashes and study design.
- **all** runs figures and analysis in a temporary working copy. Figures and table exports use archived inputs so they can be run independently. The analysis checks the recomputed results separately. Intermediate logs, regenerated outputs and the distributed reference files have distinct paths.

## Scope

The entry point starts at the regional time series, verified stimulus clock and selected intermediate data. No raw MRI volumes, stimulus movies, credentials or display logs are needed. First-stage processing scripts, source links and hashes are included for provenance. Optional raw-data utilities require separately obtained images, transforms, source logs or atlases. Do not run the source download scripts for the offline workflow.

StudyForrest discovery and replication participants are disjoint. The transfer cohort is a different dataset. The locked wedge tests, subsequent analyses of the same participants and exploratory comparisons have different evidential roles. The dated plans are project records. No public preregistration is claimed. Participant identifiers are source codes. Read identifiers as strings, with the dataset prefix, to preserve leading zeros and prevent cross-study joins.

## Shared inputs

Each distinct file is stored once. The driver reads shared_inputs.json to restore the paths expected by individual studies in a temporary working copy. To inspect or run individual scripts with their original relative inputs, use `python reproduce.py prepare --out work` and enter the new work directory. See [SOURCES.md](SOURCES.md) for attribution and reuse conditions.
