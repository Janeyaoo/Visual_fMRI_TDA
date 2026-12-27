# Spatial Information in Persistent Loops of Human Visual fMRI Responses

## R12 supplementary experiments

The code and derived data here cover the paired decoder comparison, endpoint and reversal checks, simulation, random angle reassignments and cross-session ring analyses. [The result map](../RESULTS.md) links them to the main analyses and appendix tables. The section and table numbers below follow the R12 manuscript.

### Offline commands

Use Python 3.11 with the [root requirements](../requirements.txt). To run only this subdirectory, its four pinned packages are sufficient for the offline commands. Keep assertions enabled. Run from this directory and use new output directories.

    python reproduce.py
    python reproduce.py --simulate --study .. --bundled-rings --out fresh

The first command verifies the archive, checks the stored model and CNeuroMod results, reconstructs 1,999 angle reassignments and recomputes the summary statistics, sign tests and bootstrap intervals. The second regenerates the model grid, fits the StudyForrest analyses from the regional series and frozen wedge predictions, and refits CNeuroMod ring templates from the [distributed regional measurements](external/regional/). It validates all 67 StudyForrest inputs against [their checksums](study/input_sha256.json). No raw image or network access is required.

The flags can be used independently. The driver uses archived results for any unrequested stage. Every new numerical table is compared against the archive within 1e-7 absolute and 1e-8 relative tolerance. The [top-level driver](../reproduce.py) also regenerates manuscript Tables 2 and 3 from the new outputs.

### Optional audit of CNeuroMod inputs

Instead of --bundled-rings, pass the four regional HDF5 files and the display records in separate directories as shown below. See [input instructions](external/README.md) for source links, access, checksum checks and input extraction. Use the root environment with h5py or set H5DUMP to the h5dump executable.

    python reproduce.py --regional /path/to/inputs --display /path/to/display --out fresh-external

The source route additionally checks the aperture masks. The original MRI volumes, full HDF5 files and event logs remain at their source. The plans describe internal choices and do not establish public preregistration.

### Result map

| Manuscript | Computation | Files to inspect |
|---|---|---|
| 3.2, 4.1, 5.2, Table 2 | study/geometry.py and study/controls.py | geometry_results/endpoint.csv, checks/lag_summary.csv |
| 3.6, 4.3 | study/geometry.py counts archived predictions in pairs | geometry_results/locked.csv, checks/locked_summary.csv |
| 5.1 | hrf/simulate.py, hrf/verify.py | hrf/README.md, hrf/data/noiseless.csv, sensitivity.csv, draws.csv.gz, kernel.csv, centroids.csv.gz |
| 4.2, 5.2 | study/reversal.py reconstructs training coordinates, held-out matches and per-person means | reversal_results/summary.csv, by_direction.csv, by_person.csv, frame_errors.csv.gz, verification.json |
| 5.2 angle control | study/controls.py | reversal_results/neighbours_6s.csv, template_angles.csv, checks/angle_maps.csv, angle_draws.csv, angle_summary.csv |
| 5.3, Table 3 | external/analyze.py and external/check.py | external/results/people.csv, fits.csv, alignment.csv, scores.csv, summary.csv |
| Main paper figures 1–3, Table 1 and appendices A–B | [Result index](../RESULTS.md) | repository root |

### Interpretation and resampling

The primary persistence contrast compares wedge minus ring. The explanatory endpoint contrast is ring minus wedge. Each participant contributes one direction-averaged contrast. Only rows with omitted_cycle set to none enter Table 2. Alternative lags shift the entire 80-frame window. The two-sided exact sign tests in the table are unadjusted comparisons with zero at each lag. They do not test differences between lags. The fixed discovery templates are held constant in pointwise percentile intervals. We resample the ten participant-level differences with replacement 100,000 times using NumPy default_rng seed 20261219. The locked contrast is coordinate minus physical-angle accuracy in percentage points. In both studies a positive reversal contrast favours radius. StudyForrest lag refits use identical timing in train and test sets.

At six seconds each row of neighbours_6s.csv contains three 1-based training steps and their normalised inverse-distance weights. We randomly reassign the 16 fitted angles, first for contraction training and then expansion training, with one NumPy default_rng stream seeded at 20261220. The mapping is shared by all test participants within direction. Columns source_for_step_j in angle_maps.csv specify the 1-based angle assigned to step j. Draw 0 is the observed assignment. Draws 1–1999 jointly change the angles used for circular projection and both references, with neighbour identities, weights and pairings fixed. Each draw averages frames, then directions, then participants. The distribution measures sensitivity to ordering and smoothness conditional on those matches. Its quantiles are descriptive and are not confidence limits or a population null distribution.

The model uses Euclidean pattern distances on the run scale. Human projected errors are angles. The direct CNeuroMod control uses Euclidean distance between unit vectors. Comparisons between coordinates with different angular spacing do not measure absolute spatial precision. CNeuroMod ring models are refitted within person across held-out sessions. The 22 sessions and overlapping training sets represent four participants.
