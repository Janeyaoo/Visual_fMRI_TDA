# Spatial Information in Persistent Loops of Human Visual fMRI Responses

This repository accompanies the R12 manuscript. It contains the regional measurements, analysis code, derived results and plotting inputs for three figures, three main tables and eight appendix tables.

[中文说明](README_zh.md) · [Results by section](RESULTS.md) · [Data sources and terms](SOURCES.md) · [Validation](VALIDATION.md)

## Read the results

- [Manuscript tables](tables/) and [reference figures](figures/reference/) open without running the code. The [figure guide](figures/README.md) describes each source and the rendering environment.
- [Table 2](tables/Table_2.csv) reports endpoint separation and the radius comparison in ten held-out StudyForrest participants. [Table 3](tables/Table_3.csv) reports the cross-session comparison for four CNeuroMod participants. At a 6 s lag, matching opposite sweeps by radius reduced mean arc distance by 64.46° and 46.64°, respectively, relative to matching by elapsed time. Both differences were smaller at 8 s.
- The [analysis supplement](analysis/) includes the haemodynamic simulation, checks at 4, 6 and 8 s, locked decoder contrasts, 1,999 angle reassignments and session-level fits.

## Reproducing the R12 appendix

- [Table A.4](tables/Table_A4.csv) reports all 20 paired contrasts. The [inference record](appendix/results/a4/A4_inference.csv) identifies test families and post hoc additions. The [six calibration comparisons](followup/three_neighbour_followup/paired_tests.csv) in Section 4.3 form a separate family.
- [Table B.1](tables/Table_B1.csv) includes the five discovery participants. Each was evaluated once using the other four for training. The ten held-out participants were evaluated with templates trained on all five.
- [Full-frame results](appendix/results/Table_B4_full_frame.csv) support the abstract. In 17 of 30 wedge runs the coordinate covered all 80 frames. Phase agreement passed Holm correction in 15 of 30 runs. Runs without complete coordinates entered only the adjustment with p = 1.
- [Table B.4](tables/Table_B4.csv) gives the post hoc analysis at the same midpoint, using each run’s largest connected component. The [frame mask](appendix/results/b4/frame_mask.csv) retains 75–80 frames per run. With a separate Holm correction, 28 of 30 runs showed significant agreement. See the [appendix guide](appendix/README.md).

## Reproduce locally

The checksum check uses the Python standard library. After installing the pinned dependencies, the main workflow runs offline. Use Python 3.11 with assertions enabled and choose a new output directory each time.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python reproduce.py verify
python -m pip install -r requirements.txt
python reproduce.py all --out reproduced
```

For a shorter run, replace the last command with one of these.

| Command | What it checks |
| --- | --- |
| `python reproduce.py appendix --out appendix_check` | Recompute and verify A.4, B.1 and B.4, including the earlier full-frame results. |
| `python reproduce.py tables --out table_check` | Rebuild all 11 tables from the archived inputs, including the R12 appendix calculations. |
| `python reproduce.py supplement --out ring_check` | Refit the supplementary analyses, rerun the simulation, check the archived results and regenerate Tables 2 and 3 from fresh outputs. |
| `python reproduce.py figures --out figure_check` | Regenerate the three figures, check the underlying inputs and compare bar values. |
| `python reproduce.py analysis --out analysis_check` | Rerun the numerical pipeline, including the supplement and all tables. |

The full run combines figures and analysis. See the output directory for run.log, tables, figures and intermediate results. The numerical comparisons allow 1e-7 absolute and 1e-8 relative error. The individual analysis scripts also check input hashes, group splits and experimental design. To inspect the original script layout, run `python reproduce.py prepare --out work`. This restores the paths listed in [shared_inputs.json](shared_inputs.json) in a separate copy.

## Scope of the rerun

The workflow starts with regional time series, stimulus timing and selected intermediate results. StudyForrest discovery and test groups are disjoint. The CNeuroMod wedge analysis transfers the fitted models. The ring analysis refits templates within each participant across sessions. Participant codes are dataset-specific and must be read as strings with leading zeros. The dated plans document internal analyses.

The offline commands use frozen parameters for the historical single-frame decoder searches. They refit the training-cycle benchmark and the reversal experiments. Image preprocessing and third-party downloads are separate from these commands. See [SOURCES.md](SOURCES.md) for source hashes, eligibility and the optional checks from original inputs. No full MRI volumes, stimulus movies or original event logs are distributed.
