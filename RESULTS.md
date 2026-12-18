# Where to find each result

All paths start at the archive root. The study labels below follow the current manuscript. Historical filenames such as plot_figure4.py and study_workflow_main2.pdf are retained to keep the export code and its source records together.

| Manuscript item | Reader file | Numerical source and computation |
|---|---|---|
| Figure 1 | [Workflow](figures/reference/study_workflow_main2.pdf) | [draw_workflow.py](figures/fig1/draw_workflow.py) loads workflow_data.npz and checks selected measured traces and intervals. extract_workflow.py records the upstream extraction. |
| Figure 2 | [Response geometry](figures/reference/phase_geometry_main2_900dpi.jpg) | [plot_combined_geometry.py](figures/fig2/plot_combined_geometry.py) uses fig2/data. Wedge distances and shift tests, ring distances, nulls, endpoint contrasts and radius scores are retained. |
| Figure 3 | [Decoding](figures/reference/position_decoding_vertical_bars.pdf) | [plot_figure4.py](figures/fig3/plot_figure4.py) reads three participant-level CSVs in fig3/inputs. [Bar values](figures/fig3/bar_values.csv) include accuracy and bootstrap summaries. |
| Table 1 | [36 model conditions](tables/Table_1.csv) | cycles/code fits five baseline methods. cycles/optimized/code adds optimized H1. See [summary](cycles/optimized/results/summary.csv) and [model selection](cycles/optimized/results/h1_dev_grid.csv). For logistic regression use quadrant_center_mae_deg. |
| A.1 | [Locked predictions](tables/Table_A1.csv) | visual/replication15/frame_counts.py aggregates [frame predictions](followup/three_neighbour_followup/fit/inputs/). Discovery uses leave-one-participant-out predictions. The combined sample is descriptive. |
| A.2 | [StudyForrest scores](tables/Table_A2.csv) | visual/replication15 contains decoder_improvement, decoder_round2 and decoder_fusion. The latter stores discovery and held-out blends separately. |
| A.3 | [Transfer scores](tables/Table_A3.csv) | [External scores](visual/cneuromod_retinotopy_external/results/external_scores.csv) and [blends](visual/replication15/decoder_fusion/results/scores.csv). Use participant-averaged balanced accuracy. |
| A.4 | [Paired contrasts](tables/Table_A4.csv) | [StudyForrest](visual/replication15/decoder_round2/results/audit/paired_comparisons.csv), [CNeuroMod](visual/cneuromod_retinotopy_external/results/external_paired.csv), [selected blend](visual/replication15/decoder_fusion/results/paired.csv) and [equal weights](visual/replication15/decoder_fusion/results/equal_weight_details.csv). Blank cells have no reported estimate or test. |
| B.1 | [Participant geometry](tables/Table_B1.csv) | rings/geometry/results and rings/decoding/results provide distances and radial rank errors. [Ring reversal](ring_phase/paired.csv) compares radius and elapsed time only in the ten held-out participants. |
| B.2 | [Matched Fourier control](tables/Table_B2.csv) | cycles/optimized/results/contrasts.csv compares optimized vs original H1. readout_control.csv compares ranks vs physical angles using the matched readout. |
| B.3 | [Template phases](tables/Table_B3.csv) | followup/withheld_angles/templates fits anonymous matrices. tables.py aligns seed 0 after fitting. All ten permutations are retained in evaluation/. |
| B.4 | [Individual runs](tables/Table_B4.csv) | followup/withheld_angles/frames contains shuffled matrices, unblinding key and [scores](followup/withheld_angles/frames/run_scores.csv). Disconnected runs have no complete coordinate. |

## Additional results in the text

- Section 4.1 uses [wedge group rows](visual/replication15/results/unified/replication10/summary.csv), [paired endpoint tests](rings/geometry/results/heldout/paired_summary.csv) and [radial distance agreement](radial_distance/results/group_summary.csv). The primary joint wedge criterion was unmet.
- Section 4.2 includes [template diagnostics](followup/withheld_angles/templates/evaluation/scores.csv), [frame summaries](followup/withheld_angles/frames/summary.csv) and [ring phase results](ring_phase/summary.json).
- Section 4.3 includes [three-neighbour calibration](followup/three_neighbour_followup/fit/heldout_scores.csv) and [paired tests](followup/three_neighbour_followup/paired_tests.csv). The 60% H1 blend was selected in discovery. The 50% blend uses fixed weights.
- Section 4.4 uses [training subsets](cycles/results/subsets.csv) and [participant scores](cycles/optimized/results/subject_scores.csv). All ten two-cycle and ten three-cycle subsets and the single five-cycle set share the same test frames.

## Reading the data

retmapclw and retmapccw denote clockwise and counterclockwise rotation. retmapcon and retmapexp denote contraction and expansion. The target is the test direction. StudyForrest has 80 scored frames per direction per participant. CNeuroMod has 3,696 scored frames across 22 runs. Average quadrant recall per participant first, then average across participants. Do not compute balanced accuracy as total hits divided by frames.

In exported tables, pct denotes percent, pp percentage points, deg degrees and mae mean absolute error. Radius MAE is measured in rank steps. In intermediate files metric and accuracy often range from 0 to 1. The case-sensitive model IDs h1, h1_opt, pca, physical, ridge and logistic in Table 1 are different from the tuned ensemble models in Appendix A. There h1 denotes the ensemble, physical the physical curve, single_h1 the single curve, weighted the reliability-weighted curve and ablation the ensemble without topological inputs. fusion_equal_h1 and fusion_h1 give 50% and 60% H1 weights. The ablated blends use 50%, 60% and 80% for equal, same and tuned, respectively.
