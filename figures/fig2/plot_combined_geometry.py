"""Render the compact 11-panel whole-page StudyForrest geometry plate.

All panels are drawn from traceable archival numbers in data/.
Usage: python plot_combined_geometry.py [--data DATA_DIR] [--out OUTPUT_DIR]
Dependencies: NumPy, Matplotlib and Pillow. Exports the 900 dpi JPEG used by main2.tex.
"""
from argparse import ArgumentParser
from collections import defaultdict
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 165.1, 206.5
INK, SLATE, PALE = "#172E3A", "#627781", "#CED7DA"
WEDGE, RING, LINKS = "#00689A", "#A84C0A", "#9AAAB0"
RING_TASKS = {"Expansion": "retmapexp", "Contraction": "retmapcon"}


def read_csv(path):
    with path.open(newline="") as handle:
        return list(DictReader(handle))


def permutation_p(values):
    # Draw zero is the observed statistic. The probabilities are one-sided.
    assert values.shape == (1000,) and np.isfinite(values).all()
    return (1 + np.count_nonzero(values[1:] >= values[0])) / len(values)


def load(data):
    manifest = json.loads((data / "provenance.json").read_text())
    for name, record in manifest["records"].items():
        assert sha256((data / name).read_bytes()).hexdigest() == record["sha256"], name
    people = manifest["cohort"]
    assert len(people) == len(set(people)) == 10

    distances = {name: np.zeros((16, 16)) for name in ("CW", "CCW", *RING_TASKS)}
    wedge_positions = defaultdict(set)
    for row in read_csv(data / "wedge_distances.csv"):
        i, j = int(row["phase_i"]) - 1, int(row["phase_j"]) - 1
        key = row["rotation"]
        assert (i, j) not in wedge_positions[key] and 0 <= i < 16 and 0 <= j < 16
        wedge_positions[key].add((i, j))
        distances[key][i, j] = float(row["distance"])
    assert all(len(items) == 256 for items in wedge_positions.values())
    ring_positions = defaultdict(set)
    for row in read_csv(data / "ring_distances.csv"):
        i, j = int(row["sweep_bin_a"]) - 1, int(row["sweep_bin_b"]) - 1
        key = row["direction"]
        assert (i, j) not in ring_positions[key] and 0 <= i < j < 16
        ring_positions[key].add((i, j))
        distances[key][i, j] = distances[key][j, i] = float(row["group_response_distance"])
    assert all(len(items) == 120 for items in ring_positions.values())
    for matrix in distances.values():
        assert np.array_equal(matrix, matrix.T) and (matrix.diagonal() == 0).all()
        assert matrix.max() <= 1.05  # Shared colour range from Figure 2.

    nulls = defaultdict(dict)
    for row in read_csv(data / "wedge_nulls.csv"):
        nulls[row["metric"], row["rotation"]][int(row["draw"])] = float(row["value"])
    for row in read_csv(data / "radial_nulls.csv"):
        nulls["radial_rho", row["direction"]][int(row["draw"])] = float(row["rho"])
    series = {key: np.array([subset[i] for i in range(1000)]) for key, subset in nulls.items()}
    with np.load(data / "h1_null.npz", allow_pickle=False) as bundle:
        assert bundle["subjects"][:-1].tolist() == people
        group = list(bundle["subjects"]).index("group_RDM")
        tasks = list(bundle["tasks"])
        for condition, task in RING_TASKS.items():
            series["fullrun_scaled_h1", condition] = bundle["statistics"][:, tasks.index(task), group]
        for condition, task in {"CW": "retmapclw", "CCW": "retmapccw"}.items():
            np.testing.assert_allclose(series["fullrun_scaled_h1", condition],
                                       bundle["statistics"][:, tasks.index(task), group], atol=1e-10, rtol=0)
    radial_summary = {row["direction"]: row for row in read_csv(data / "radial_summary.csv")}
    for condition, row in radial_summary.items():
        values = series["radial_rho", condition]
        assert np.isclose(values[0], float(row["observed_rho"]))
        assert np.isclose(permutation_p(values), float(row["p_one_sided"]))
    assert np.isclose(permutation_p(series["angular_rho", "CW"]), .436)
    assert np.isclose(permutation_p(series["angular_rho", "CCW"]), .529)
    assert all(permutation_p(vals) == .001 for (name, _), vals in series.items()
               if name == "fullrun_scaled_h1")

    paired = {row["subject"]: row for row in read_csv(data / "participant_pairs.csv")}
    persistence = np.array([[float(paired[p][f"h1_{kind}"]) for kind in ("wedge", "ring")]
                            for p in people])
    endpoint = np.array([[float(paired[p][f"seam_{kind}"]) for kind in ("wedge", "ring")]
                         for p in people])
    paired_stats = {row["metric"]: row for row in read_csv(data / "paired_summary.csv")}
    for delta, key in ((persistence[:, 0] - persistence[:, 1], "h1_wedge_minus_ring"),
                       (endpoint[:, 1] - endpoint[:, 0], "seam_ring_minus_wedge")):
        row = paired_stats[key]
        assert np.isclose(np.median(delta), float(row["median"]))
        assert np.count_nonzero(delta > 0) == int(row["positive"])
    mae_rows = [row for row in read_csv(data / "radial_mae.csv")
                if row["target"] in RING_TASKS.values()]
    assert len(mae_rows) == 20 and all(int(row["frames"]) == 80 for row in mae_rows)
    assert all(float(row["baseline_mae"]) == 4.0 for row in mae_rows)
    scores = {(row["subject"], row["target"]): float(row["mae"]) for row in mae_rows}
    mae = np.array([[scores[p, direction] for direction in ("retmapcon", "retmapexp")]
                    for p in people])
    assert np.all(mae < 4.0) and np.allclose(mae.mean(axis=0), [2.40, 2.30], atol=.005)
    return distances, series, radial_summary, persistence, endpoint, mae, paired_stats


def axes_mm(fig, x, y, width, height):
    return fig.add_axes([x/WIDTH, 1-(y+height)/HEIGHT, width/WIDTH, height/HEIGHT])


def label(fig, x, y, letter, title):
    fig.text(x/WIDTH, 1-y/HEIGHT, letter, fontsize=10.8, weight="bold", va="baseline")
    fig.text((x+6)/WIDTH, 1-y/HEIGHT, title, fontsize=8.4, weight="bold", va="baseline")


def apply_figure_style():
    # Match the Figure 2 palette and type while keeping one runnable script.
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.3, "axes.labelsize": 7.4,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.direction": "out",
        "ytick.direction": "out", "xtick.major.size": 2.3, "ytick.major.size": 2.3,
        "xtick.major.width": .55, "ytick.major.width": .55, "axes.linewidth": .60,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": SLATE,
        "axes.labelcolor": INK, "text.color": INK, "ytick.color": INK, "xtick.color": INK,
        "axes.labelpad": 2, "savefig.bbox": None, "pdf.fonttype": 42,
    })


def heatmap(fig, matrix, name, letter, col, axis_name):
    x = (12.0, 51.2, 90.4, 129.6)[col]
    label(fig, x, 14.8, letter, name)
    ax = axes_mm(fig, x, 19.0, 27.2, 27.2)
    edges = np.arange(.5, 17, 1)
    image = ax.pcolormesh(edges, edges, matrix, cmap="viridis", vmin=0, vmax=1.05,
                          shading="flat", edgecolors="face", linewidth=.21, antialiased=False)
    ax.set(aspect="equal", xlim=(.5, 16.5), ylim=(.5, 16.5),
           xticks=[1, 4, 8, 12, 16], yticks=[1, 4, 8, 12, 16])
    ax.tick_params(pad=1.2)
    if col in (0, 2):
        ax.set_ylabel(axis_name)
    else:
        ax.tick_params(labelleft=False)
    return image


def draw_heatmaps(fig, distances):
    groups = ((12, 78.4, "Rotating wedge"), (90.4, 156.8, "Radial ring"))
    for left, right, name in groups:
        fig.text((left+right)/(2*WIDTH), 1-5.0/HEIGHT, name, fontsize=7.2,
                 color=SLATE, weight="bold", ha="center")
        fig.add_artist(Line2D([left/WIDTH, right/WIDTH], [1-7.4/HEIGHT]*2,
                              transform=fig.transFigure, lw=.55, color=PALE))
    image = None
    for col, (key, name, letter, axis) in enumerate([
        ("CW", "Clockwise", "a", "Phase bin"),
        ("CCW", "Counterclockwise", "b", "Phase bin"),
        ("Expansion", "Expanding", "c", "Sweep bin"),
        ("Contraction", "Contracting", "d", "Sweep bin"),
    ]):
        image = heatmap(fig, distances[key], name, letter, col, axis)
    bar = fig.colorbar(image, cax=axes_mm(fig, 55.5, 54.6, 44, 2.05),
                       orientation="horizontal", ticks=[0, .5, 1])
    bar.ax.tick_params(length=2, pad=1.1, labelsize=6.7)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.outline.set_linewidth(.4)
    fig.text(104/WIDTH, 1-56.1/HEIGHT, "Scaled distance", color=SLATE, va="center", fontsize=7.0)


def null_panel(fig, data, title, letter, col, top, limits, ticks, axis_name, color,
               statistic_symbol="L", probability_symbol="p"):
    label(fig, (8, 89)[col], top, letter, title)
    x = (23.5, 104.5)[col]
    axes_top, axes_height = top + 6.7, 25
    ax = axes_mm(fig, x, axes_top, 38.7, axes_height)
    bounds = (-.49, 1.49)
    bins = np.linspace(*limits, 55)
    centers = (bins[:-1] + bins[1:])/2
    annotation_x = x + 42.1
    divider_x = (x + 40.4) / WIDTH
    fig.add_artist(Line2D([divider_x]*2,
                          [1-(top+10.4)/HEIGHT, 1-(top+29.0)/HEIGHT],
                          transform=fig.transFigure, lw=.5, color=PALE))
    for y, (condition, sample, probability) in zip((1, 0), data):
        null = sample[1:]
        counts, _ = np.histogram(null, bins=bins)
        assert counts.sum() == 999 and limits[0] <= sample[0] <= limits[1]
        width = .197 * counts / counts.max()
        ax.axhline(y, lw=.4, color="#e7edef", zorder=0)
        ax.fill_between(centers, y-width, y+width, color=PALE, step="mid", linewidth=0)
        ax.vlines(np.median(null), y-.20, y+.20, color=SLATE, lw=.72)
        ax.scatter(sample[0], y, marker="D", s=22, color=color, edgecolor="white",
                   lw=.50, zorder=3)
        data_row_y = axes_top + (bounds[1]-y)/(bounds[1]-bounds[0])*axes_height
        # Each pair of lines is centred vertically on its corresponding null profile.
        fig.text(annotation_x/WIDTH, 1-(data_row_y-1.8)/HEIGHT,
                 rf"${statistic_symbol} = {sample[0]:.3f}$",
                 fontsize=7.5, color=color, ha="left", va="center")
        fig.text(annotation_x/WIDTH, 1-(data_row_y+1.8)/HEIGHT,
                 rf"${probability_symbol} = {probability:.3f}$",
                 fontsize=7.2, ha="left", va="center")
    ax.set(xlim=limits, ylim=bounds, xticks=ticks, yticks=[1, 0],
           yticklabels=[row[0] for row in data], xlabel=axis_name)
    ax.tick_params(axis="y", length=0, pad=2.8)
    ax.tick_params(axis="x", pad=1.6)
    ax.spines["left"].set_visible(False)


def paired_panel(fig, values, title, letter, panel, labels, ylabel, ylim, yticks,
                 p_label=None, reference=None, radial=False):
    x = (13.2, 66.9, 120.6)[panel]
    label(fig, x-5, 159.8, letter, title)
    ax = axes_mm(fig, x, 166.7, 37.1, 29.4)
    if reference is not None:
        style = (0, (3, 2)) if radial else (0, (1, 2))
        ax.axhline(reference, ls=style, lw=.8, c=SLATE, zorder=0)
        if radial:
            ax.annotate("Fixed midpoint", (.5, reference), xytext=(0, 1.5),
                        textcoords="offset points", ha="center", fontsize=6.2, color=SLATE)
    colors = (RING, RING) if radial else (WEDGE, RING)
    markers = ("s", "D") if radial else ("o", "s")
    offsets = np.linspace(-.048, .048, len(values))
    for delta, pair in zip(offsets, values):
        ax.plot([delta, 1+delta], pair, color=LINKS, lw=.58, zorder=1)
    for side, (color, marker) in enumerate(zip(colors, markers)):
        ax.scatter(side+offsets, values[:, side], s=13, c=color, marker=marker,
                   edgecolor="white", lw=.4, zorder=3)
        median = np.median(values[:, side])
        ax.hlines(median, side-.13, side+.13, color=color, lw=1.55, zorder=4)
    ax.set(xlim=(-.25, 1.25), ylim=ylim, yticks=yticks, xticks=[0, 1], xticklabels=labels,
           ylabel=ylabel)
    ax.tick_params(axis="x", length=0, pad=3)
    if p_label:
        ax.text(.48, .96, p_label, transform=ax.transAxes, fontsize=6.8, ha="center", va="top")


def make_figure(data, output):
    distances, series, radial, persistence, endpoint, mae, paired = load(data)
    apply_figure_style()
    fig = plt.figure(figsize=(WIDTH/25.4, HEIGHT/25.4))
    draw_heatmaps(fig, distances)

    h1, angles, radii = "fullrun_scaled_h1", "angular_rho", "radial_rho"

    def raw_rows(metric, conditions):
        return [(name, series[metric, name], permutation_p(series[metric, name]))
                for name in conditions]

    ring_names = ["Expansion", "Contraction"]
    null_panel(fig, raw_rows(h1, ["CW", "CCW"]), "Longest persistent loop (Wedge)",
               "e", 0, 68.2, (0, .35), [0, .1, .2, .3], r"Longest $H_1$ lifetime", WEDGE)
    null_panel(fig, raw_rows(h1, ring_names), "Longest persistent loop (Ring)",
               "f", 1, 68.2, (0, .35), [0, .1, .2, .3], r"Longest $H_1$ lifetime", RING)
    limit = (.28, 1)
    ticks = [.3, .5, .7, .9]
    null_panel(fig, raw_rows(angles, ["CW", "CCW"]), "Angular-distance agreement",
               "g", 0, 112.7, limit, ticks, r"Spearman $\rho$", WEDGE, statistic_symbol=r"\rho")
    radial_rows = [(name, series[radii, name], float(radial[name]["p_holm_two_directions"]))
                   for name in ring_names]
    null_panel(fig, radial_rows, "Radial-distance agreement", "h", 1, 112.7, limit,
               ticks, r"Spearman $\rho$", RING, statistic_symbol=r"\rho",
               probability_symbol=r"p_{\mathrm{Holm}}")

    hlife = float(paired["h1_wedge_minus_ring"]["p_exact_two_sided"])
    ep = float(paired["seam_ring_minus_wedge"]["p_exact_two_sided"])
    paired_panel(fig, persistence, "Paired loop persistence", "i", 0, ["Wedge", "Ring"],
                 r"$H_1$ lifetime", (0, .40), [0, .1, .2, .3], p_label=f"$p$ = {hlife:.2f}")
    paired_panel(fig, endpoint, "Endpoint separation", "j", 1, ["Wedge", "Ring"],
                 "Endpoint index", (-.16, .41), [-.1, 0, .1, .2, .3],
                 p_label=f"$p$ = {ep:.5f}", reference=0)
    paired_panel(fig, mae, "Radial decoding", "k", 2, ["Contraction", "Expansion"],
                 "MAE (radius steps)", (0, 4.55), [0, 1, 2, 3, 4], reference=4, radial=True)

    fig.legend(handles=[
        Patch(facecolor=PALE, edgecolor="none", label="999 cycle shifts"),
        Line2D([], [], color=SLATE, marker="D", ls="none", markersize=3.6, label="Observed statistic"),
        Line2D([], [], color=SLATE, lw=.64, label="Same participant"),
    ], loc="lower center", bbox_to_anchor=(.5, .013), ncol=3, fontsize=7.1,
               handlelength=1.7, columnspacing=1.6, borderaxespad=0)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for element in fig.findobj(matplotlib.text.Text):
        if element.get_visible() and element.get_text().strip():
            bbox = element.get_window_extent(renderer)
            assert fig.bbox.contains(bbox.x0, bbox.y0) and fig.bbox.contains(bbox.x1, bbox.y1), element.get_text()
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "phase_geometry_main2_900dpi.jpg", dpi=900, facecolor="white",
                pil_kwargs={"quality": 100, "subsampling": 0, "optimize": True})
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    make_figure(args.data, args.out)
