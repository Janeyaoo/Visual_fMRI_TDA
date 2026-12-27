# Rebuilding the three R12 figures

The PDFs in [reference](reference/) are the exact files used in the manuscript. To regenerate the figures with the main analysis environment, run `python reproduce.py figures --out r12-plots` from the repository root. Choose a new output directory. The driver reconstructs shared inputs in a temporary workspace and writes plots to `r12-plots/figures/`.

| Figure | R12 reference | Inputs and checks |
| --- | --- | --- |
| 1 | [StudyForrest workflow](reference/study_workflow_main2.pdf) | [Drawing code](fig1/draw_workflow.py) checks the [measured arrays](fig1/workflow_data.npz) against their digest and compares persistence lengths with the held-out group summary. Panel a uses a derived axial section. See [extraction records](fig1/provenance.json) and [data sources](../SOURCES.md). Panel e is schematic. |
| 2 | [Response geometry](reference/phase_geometry_main2.pdf) | [Drawing code](fig2/plot_combined_geometry.py) checks each [source digest](fig2/data/provenance.json) and uses the wedge and ring distances, null distributions, paired results and radial errors. The PDF combines vector labels and plots with 1200 ppi matrices. The renderer also produces a JPEG preview. The older JPEG in legacy/ predates these figures and is excluded from the manuscript references. |
| 3 | [Decoding](reference/position_decoding_vertical_bars.pdf) | [Drawing code](fig3/plot_figure4.py) recalculates [bar values](fig3/bar_values.csv) from counts and scores in [inputs](fig3/inputs/). The filename retains an earlier figure number. |

## Matching the manuscript rendering

The original rendering used a separate graphics environment with Python 3.12, NumPy 2.4.4, Matplotlib 3.10.1, Pillow 12.2.0 and `rsvg-convert` 2.58.0 on PATH. Keep it separate from the Python 3.11 analysis environment. In a fresh graphics environment, start in the repository root and use new directories for the staged data and outputs.

```sh
python -m pip install numpy==2.4.4 matplotlib==3.10.1 Pillow==12.2.0
rsvg-convert --version
python reproduce.py prepare --out r12-stage
python r12-stage/figures/fig1/draw_workflow.py --out r12-rendered
python r12-stage/figures/fig2/plot_combined_geometry.py --out r12-rendered
python r12-stage/figures/fig3/plot_figure4.py --out r12-rendered/position_decoding_vertical_bars.pdf --values r12-rendered/bar_values.csv
```

The prepare step expands [shared inputs](../shared_inputs.json), including Figure 1's group geometry table and Figure 2's linked data. No external imaging files are required for these plots. If librsvg is unavailable, Figure 1 falls back to the Matplotlib PDF backend. Different graphics versions, fonts and backends can change output appearance.

In a local reproduction with the graphics versions above, all three PDFs matched the reference images when rasterised at 170 dpi with the same Poppler installation. The regenerated bar values matched the archived CSV byte for byte. PDF metadata such as creation times can vary.
