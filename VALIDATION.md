# Validation of the local candidate

The analysis and figure pipeline was run on macOS arm64 with Python 3.11.15 and the package versions in requirements.txt. Archive checks use SHA256SUMS. Run `python reproduce.py all --out results` to list the numerical comparisons.

| Check | Observed result |
|---|---|
| StudyForrest regional inputs | 30 wedge and 30 ring runs from 15 participants |
| External inputs | 22 eligible runs from 4 participants. Extraction from original HDF5 inputs, masks and label order matched all distributed arrays. |
| Held-out wedge prediction | H1 coordinate 1,253/1,600 and physical template 1,290/1,600 |
| Geometry | 10/10 positive ring-minus-wedge endpoint differences. Two-sided exact sign test 0.001953125 |
| Single-run phase | 17/30 complete coordinates and 15/30 significant after Holm correction |
| Training-cycle comparison | All 36 rows of the summary regenerated. Matched Fourier control and paired contrasts checked separately. |
| Manuscript tables | 803 numerical entries compared to the LaTeX tables at displayed precision. No discrepancy in those entries. Identifiers, row labels and missing cells excluded. |
| Figures | Figure 2 JPEG matched byte for byte. Figure 3 bar data matched. Figures 1 and 3 were visually compared side by side with the manuscript PDFs. Minor rendering differences remain. The exact three manuscript files are in figures/reference. |

## Boundaries of the check

The run starts from regional measurements, with selected archived inputs. It does not regenerate the original MRI preprocessing, recover the acquisition logs or repeat the historic model search for the tuned single-frame decoders. It uses those frozen fits for held-out prediction. The training-cycle analysis refits its six methods. Calibration uses archived discovery and replication frame-level predictions. Ring phase uses frozen templates and verifies them against recomputed fits. The figures and table exports use saved analysis inputs, separately from numerical reruns. Reporting precision checks are not an independent statistical review.

The source archives retain historical hashes, including those for original scripts and input manifests. The distribution uses relative paths, extracted visual-parcel arrays and a dedicated release checksum manifest for ring geometry. SHA256SUMS covers the distributed files.
