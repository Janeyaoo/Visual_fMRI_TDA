# R12 reproducibility checks

The analysis ran on macOS arm64 with Python 3.11.15 and the package versions in [requirements.txt](requirements.txt). The measurements below are reproduced from archived regional signals and the specified intermediate data. No manuscript PDF is needed.

## Local checks

From the project root, choose unused output directories.

```sh
python reproduce.py verify
python reproduce.py appendix --out appendix_check
python reproduce.py tables --out exported
python reproduce.py supplement --out refitted
python reproduce.py all --out complete
```

The commands verify file integrity, recompute the revised appendix, export all tables, refit the supplementary analyses and run the combined workflow. See run.log in the output directories for individual steps.

| Check | Result |
| --- | --- |
| StudyForrest inputs | 30 wedge and 30 ring runs from 15 participants. The supplement validates 67 input files against their digests. |
| CNeuroMod wedge inputs | All 22 distributed visual arrays matched the corresponding 162 columns of the source HDF5 data. |
| CNeuroMod ring inputs | Four open participants, 22 sessions. The original HDF5 and display route and the compact offline route produced byte-identical alignment, runs, fits, scores, people and summary CSVs. The source route separately checks 420 aperture radii. |
| Locked wedge prediction | 1,253/1,600 for the coordinate decoder and 1,290/1,600 for the physical template. Mean paired difference −2.3125 percentage points, conditional 95% percentile interval [−3.625, −1.0625]. |
| Section 4.3 | The two grid contrasts with adjusted p below 0.05 correspond to −49 and −57 correct predictions out of 1,600. |
| A.4 | All 20 contrasts report a difference in percentage points, two interval endpoints, a raw p value and a Holm-adjusted p value. |
| B.1 | Five leave-one-out discovery fits. Mean arc errors were 31.05° for radius and 95.44° for time. The original ten held-out results are unchanged. |
| B.4 | Full coordinates in 17/30 and significant phase agreement in 15/30. The post hoc analysis retained 2,377 of 2,400 frames, with 10/10 discovery and 18/20 held-out runs significant after separate Holm adjustment. |
| Training-cycle analysis | All 36 rows regenerated. Matched Fourier control and paired contrasts checked separately. |
| Filtering | 60 noiseless configurations, 7,740 measurements and 180 grid summaries checked against the simulation data. |
| StudyForrest reversal | At 6 s, 10/10 positive endpoint differences, two-sided sign test p = 0.001953125. Mean radius advantage 64.46°. The median over 1,999 random reassignments was 11.79°, with a maximum of 44.67°. |
| CNeuroMod reversal | 132 direction fits at three lags and 528 method scores. Mean radius advantage 46.64° at 6 s and 6.51° at 8 s. |
| Manuscript tables | All 11 CSV exports matched their reference values. Tables 2 and 3 were also regenerated from fresh participant and session results. |
| Manuscript figures | All three reference PDFs matched the R12 manuscript sources. The figure script checked the bar data. See [rendering details](figures/README.md) for the separate graphics environment. |

## Interpretation

The numerical rerun starts from regional time series, verified stimulus timing and some selected intermediate results. It uses frozen fits for the historical single-frame searches and archived frame predictions for calibration. The training-cycle analysis refits its six methods. Ring phase checks stored templates against recomputed fits. R12 Tables 2 and 3 use the freshly computed records in the full run. The [appendix workflow](appendix/README.md) recalculates A.4, B.1 and B.4. Other table and figure exports use archived inputs. The driver also checks the regenerated analysis results. Figure appearance can vary by backend.

The optional [source workflow](analysis/external/README.md) verified four HDF5 and 45 display inputs and compared 27 numerical tables across the full supplementary analysis. The offline workflow checks the same estimates without requiring original imaging files, display logs or masks. Image preprocessing and the historical decoder searches are outside these tests. The dated analysis plans and older source manifests describe the original inputs. SHA256SUMS covers the current distribution.
