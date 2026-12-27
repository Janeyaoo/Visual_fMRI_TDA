# R12 appendix checks

From the repository root, use Python 3.11 with the [listed dependencies](../requirements.txt) and a fresh output directory.

    python reproduce.py appendix --out fresh_appendix

This command verifies the repository checksums and runs the three analyses offline. It exports A.4, B.1 and B.4 to `fresh_appendix/tables/` and supporting files to `fresh_appendix/appendix/`. The log is `fresh_appendix/run.log`. The commands `tables`, `analysis` and `all` include these steps. Leave Python assertions enabled.

[The table exporter](../tables.py) first regenerates provisional tables from the archived model comparisons, geometric results and full-frame scores. It fits or verifies the additions below before writing the three final tables. The [published table files](../tables/) and [supporting results](results/) serve as checks on this replay. The standalone supplement uses the updated B.1 participant split. No new subjects or experiments were added.

## A.4 · Paired differences in wedge decoding

- [Completed table](../tables/Table_A4.csv) · [Inference and seeds](results/a4/A4_inference.csv) · [Participant differences](results/a4/A4_participant_differences.csv)
- [Complete and verify the table](complete_a4.py) · [Independent prediction check](check_predictions.py)

The comparison is the first model minus the comparator in percentage points. Each participant contributes one difference pooled over directions. StudyForrest uses accuracy on 160 frames per person. CNeuroMod uses the mean of the four quadrant recalls per person. The script checks the original 80 numeric cells and adds eight interval bounds for the CNeuroMod ensemble contrasts and twelve raw or adjusted probabilities for the fixed 50% blends. These additions were post hoc.

The exact one-sided sign-flip tests include ties in the upper tail. Holm adjustment covers four ensemble contrasts within each cohort, six selected-blend contrasts across cohorts and, separately, six fixed-blend contrasts across cohorts. The pointwise 95% intervals use the 2.5th and 97.5th percentiles of 100,000 paired participant bootstrap means for ensembles and 20,000 for blends. CNeuroMod has only four participants. Its intervals are descriptive and the smallest attainable one-sided probability is 1/16.

The six exploratory calibration contrasts in Sections 3.6 and 4.3 form a separate family of two-sided tests. See [calibration tests](../followup/three_neighbour_followup/paired_tests.csv) and [the original code](../followup/three_neighbour_followup/paired_tests.py). Running `analysis` or `all` repeats them.

## B.1 · Leave-one-participant-out ring reversal

[Table B.1](../tables/Table_B1.csv) combines the original geometry and rank errors with the arc distances. At the 6 s lag, [the script](b1_discovery_loo.py) leaves out one discovery participant and fits two opposite-direction mappings using the other four. Each of ten fits scores 80 frames. The discovery values describe overlapping training sets. Only the ten held-out participants contribute to the sign test for the radius advantage.

The mean equal-radius and equal-time distances in the five discovery participants were 31.05° and 95.44°. In the CSVs, `phase_error_deg` is the equal-time distance and `advantage_deg` is equal time minus equal radius. The script also checks the frozen five-person fits against 3,200 held-out predictions, including both same- and opposite-direction checks. Only the 1,600 opposite-direction predictions contribute to the ten held-out rows.

[Training folds](results/b1/folds.csv) · [Training coordinates](results/b1/source_coordinates.csv) · [By direction](results/b1/discovery_by_direction.csv) · [Participant means](results/b1/discovery_paired.csv) · [Group means](results/b1/discovery_means.csv). The replay additionally emits the discovery frame-level file and validation diagnostics.

## B.4 · Whole runs and the largest connected component

[Original full-frame table](results/Table_B4_full_frame.csv) · [R12 table](../tables/Table_B4.csv) · [Geometry](results/b4/geometry.csv) · [Original frame mask](results/b4/frame_mask.csv) · [Counts](results/b4/summary.json)

Both analyses cover the same 30 StudyForrest wedge scans. Each scan has 80 frames. The [full-frame analysis](../followup/withheld_angles/frames/) recovered coordinates in 17 scans. Disconnected scans retained empty phase statistics and received a probability of 1 only for the 30-test Holm adjustment. The abstract and Section 4.2 report 15 significant scans, five in discovery and ten in held-out testing.

[The post hoc analysis](midpoint_lcc.py) computes the longest interval over the field of order 47 on all 80 shuffled frames and uses its midpoint throughout. It restricts the same cocycle to the unique largest connected component, verifies integer closure on all triangles and fits a relative circular coordinate before restoring labels. It retains 75–80 frames per scan, or 2,377 of 2,400 frames. The other components are singletons. The retained frames keep their original cycle and step indices in all 999 sets of shifts. Each set draws a separate shift for each revolution. The one-sided probability is (1 + exceedances) / 1,000, counting ties. A separate Holm correction across the 30 measured probabilities gives 28 significant scans, ten in discovery and eighteen in held-out testing.

In the R12 CSV, `R`, `p` and `p_Holm` refer to the largest connected component. Columns ending in `_R9` retain the earlier full-frame results. The unchanged raw probabilities of the 17 connected runs can have different adjusted values because the other 13 runs now supply measured probabilities. For example, participant 01 clockwise has raw p = 0.005 and adjusted p = 0.075 in the full-frame analysis and 0.030 in the post hoc analysis. Of 28 significant post hoc runs, 16 originally had full coordinates and 12 did not.

Use `cloud` to join the run table and frame mask. Frame numbers start at zero, while cycle and step numbers start at one. Coordinates in the mask are in radians and omitted for excluded frames. The replay writes shuffled coordinates and null arrays locally. Participant IDs retain leading zeros and are specific to each dataset.
