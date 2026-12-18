"""Rebuild Figure 4 from participant-level counts and scores (NumPy and Matplotlib)."""

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 468, 489  # Preserve the dimensions of the manuscript figure in PDF points.
BAR_WIDTH_PT = .34 * 187 / 5.04  # Original panel b: 0.34 units on a 187 pt axis spanning 5.04 units.
SEED, RESAMPLES = 20261210, 100_000
INK, SLATE, GRID = "#172E3A", "#546973", "#DCE4E7"
BLUE, GREY = "#0070A3", "#ADBDC4"
MODELS = [
    ("physical", "Physical\ncurve"),
    ("h1", "H₁\nensemble"),
    ("ablation", "Ensemble\nablation"),
    ("fusion_equal_h1", "50% H₁\nblend"),
    ("fusion_h1", "60% H₁\nblend"),
]
COHORTS = (("studyforrest10", "StudyForrest", 10), ("cneuromod4", "CNeuroMod", 4))
DIRECTIONS = ("retmapclw", "retmapccw", "both")
READOUTS = (("H1_coordinate", "H₁ coordinate", BLUE),
            ("ROI_template", "Physical-angle template", GREY))
CONTRASTS = (
    ("h1", "physical", "H₁ ensemble − Physical curve"),
    ("h1", "ablation", "H₁ ensemble − Ensemble ablation"),
    ("fusion_equal_h1", "physical", "50% H₁ blend − Physical curve"),
    ("fusion_h1", "physical", "60% H₁ blend − Physical curve"),
)
FIELDS = ("panel", "group", "model", "metric", "value", "correct", "frames", "method", "ci_low", "ci_high")


def records(name):
    with (ROOT / "inputs" / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def fmt(value):
    rounded = Decimal(str(round(float(value), 10))).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    return format(rounded, ".2f")


def calibration_scores():
    rows = records("smooth_calibration.csv") + records("locked_uncorrected.csv")
    subjects = sorted({row["subject"] for row in rows})
    indexed = {(r["model"], r["method"], r["target"], r["subject"]): r for r in rows}
    assert len(subjects) == 10 and len(rows) == len(indexed) == 80
    idx = np.random.Generator(np.random.PCG64(SEED)).integers(0, len(subjects), (RESAMPLES, len(subjects)))
    scores = []
    for model, _, _ in READOUTS:
        for method in ("raw", "phase_harmonic"):
            for group in DIRECTIONS:
                directions = DIRECTIONS[:2] if group == "both" else (group,)
                hits, frames = [], []
                for subject in subjects:
                    selected = [indexed[model, method, target, subject] for target in directions]
                    assert all(0 <= int(r["hits"]) <= int(r["frames"]) == 80 for r in selected)
                    hits.append(sum(int(r["hits"]) for r in selected))
                    frames.append(sum(int(r["frames"]) for r in selected))
                subject_pct = 100 * np.asarray(hits) / frames
                value = 100 * sum(hits) / sum(frames)
                assert np.isclose(np.mean(subject_pct), value)
                low, high = np.quantile(subject_pct[idx].mean(axis=1), [.025, .975], method="linear")
                scores.append(dict(panel="a", group=group, model=model, method=method, metric="accuracy_pct",
                                   value=value, correct=sum(hits), frames=sum(frames), ci_low=low, ci_high=high))
    return scores


def curve_scores():
    rows = records("curves.csv")
    scores, participant_accuracy = [], {}
    for cohort, _, n in COHORTS:
        assert sum(row["cohort"] == cohort for row in rows) == len(MODELS) * n
        for code, _ in MODELS:
            selected = [row for row in rows if (row["cohort"], row["model"]) == (cohort, code)]
            by_person = {r["subject"]: float(r["metric"]) * 100 for r in selected}
            assert len(selected) == len(by_person) == n
            participant_accuracy[cohort, code] = by_person
            if cohort == "studyforrest10":
                accuracy = 100 * sum(int(r["hits"]) for r in selected) / sum(int(r["frames"]) for r in selected)
                accuracy_metric = "accuracy_pct"
            else:
                accuracy = np.mean(list(by_person.values()))
                accuracy_metric = "balanced_accuracy_pct"
            for metric, value in ((accuracy_metric, accuracy),
                                  ("angular_mae_deg", np.mean([float(r["mae_deg"]) for r in selected]))):
                scores.append(dict(panel="b", group=cohort, model=code, metric=metric, value=value))
    return scores, participant_accuracy


def draw(output, panel_a, panel_b, participant_accuracy):
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.3, "axes.labelsize": 7.3, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
        "ytick.color": INK, "axes.edgecolor": SLATE, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .55, "hatch.linewidth": .65, "pdf.fonttype": 42, "savefig.bbox": None,
    })
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))

    def text(x, y, label, **opts):
        return fig.text(x / WIDTH, 1 - y / HEIGHT, label, va="center", **opts)

    def heading(letter, y, label):
        text(5, y, letter, weight="bold", fontsize=11)
        text(23, y, label, weight="bold", fontsize=8.7)

    def legend(handles, x, y, cols, handlelength=1.05, **opts):
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(x / WIDTH, 1 - y / HEIGHT),
                   bbox_transform=fig.transFigure, frameon=False, ncol=cols, borderpad=0,
                   borderaxespad=0, columnspacing=1.4, handlelength=handlelength, handletextpad=.5,
                   fontsize=7, **opts)

    def axes(x, y, w, h):
        ax = fig.add_axes([x / WIDTH, 1 - (y + h) / HEIGHT, w / WIDTH, h / HEIGHT])
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=.45, color=GRID)
        ax.tick_params(axis="x", length=0, pad=3)
        ax.tick_params(axis="y", direction="out", length=2.4, width=.55, pad=2.5)
        return ax

    def bar_width(ax):
        xmin, xmax = ax.get_xlim()
        axis_width_pt = ax.get_position().width * WIDTH
        return BAR_WIDTH_PT * (xmax - xmin) / axis_width_pt

    def fill_style(color, corrected=False):
        # Matplotlib takes hatch ink from edgecolor. A zero perimeter linewidth
        # emits a fill-only PDF path, including when the fill contains hatching.
        return dict(facecolor=color, linewidth=0, edgecolor=INK if corrected else "none",
                    hatch="////" if corrected else None)

    heading("a", 9, "Quadrant decoding in StudyForrest")
    legend([Patch(**fill_style(c), label=label) for _, label, c in READOUTS], 23, 25, 2)
    legend([Patch(**fill_style("#CED6D9", corrected), label=label)
            for corrected, label in [(False, "Uncorrected"), (True, "First-harmonic correction")]], 256, 25, 2, handlelength=2.0)
    ax = axes(40, 42, 413, 71)
    ax.set(xlim=(-.50, 2.50), ylim=(0, 100), yticks=[0, 25, 50, 75, 100], ylabel="Accuracy (%)",
           xticks=range(3), xticklabels=["Clockwise", "Counterclockwise", "Both directions"])
    for row in panel_a:
        i = DIRECTIONS.index(row["group"])
        m = int(row["model"] == "ROI_template")
        post = int(row["method"] == "phase_harmonic")
        x = i + [-.276, -.114, .114, .276][2 * m + post]
        color = READOUTS[m][2]
        ax.bar(x, row["value"], width=bar_width(ax), **fill_style(color, post), zorder=2)
        ax.errorbar(x, row["value"], yerr=[[row["value"] - row["ci_low"]], [row["ci_high"] - row["value"]]],
                    fmt="none", ecolor=INK, elinewidth=.9, capsize=2.25, capthick=.85, zorder=4)
        ax.annotate(fmt(row["value"]), (x, row["ci_high"]), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.55)
    heading("b", 143, "Tuned curves and blends")
    legend([Patch(**fill_style(c), label=label) for c, label in [(BLUE, "With H₁"), (GREY, "Without H₁")]],
           326, 143, 2)
    scores = {(r["group"], r["model"], r["metric"]): r["value"] for r in panel_b}
    for j, (cohort, name, n) in enumerate(COHORTS):
        left, w = [38, 268][j], 187
        text(left + w / 2, 162, f"{name} (n = {n})", ha="center", weight="bold", fontsize=8)
        metric = ["accuracy_pct", "balanced_accuracy_pct"][j]
        for key, label, top, h, max_y in [(metric, ["Accuracy (%)", "Balanced acc. (%)"][j], 175, 61, 100),
                                          ("angular_mae_deg", "Angular MAE (°)", 252, 57, 40)]:
            error_panel = key == "angular_mae_deg"
            ax = axes(left, top, w, h)
            ax.set(xlim=(-.52, 4.52), ylim=(0, max_y), yticks=[0, max_y / 2, max_y], xticks=range(5), ylabel=label)
            ax.set_xticklabels([label if error_panel else "" for _, label in MODELS], fontsize=6.8)
            for i, (code, _) in enumerate(MODELS):
                value = scores[cohort, code, key]
                color = GREY if code in ("physical", "ablation") else BLUE
                ax.bar(i, value, width=bar_width(ax), **fill_style(color))
                ax.annotate(fmt(value), (i, value), xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=6.9)
    heading("c", 352, "Paired changes in quadrant accuracy")
    legend([Line2D([], [], ls="none", marker=marker, markerfacecolor=fill, markeredgecolor=edge,
                   markeredgewidth=.7, markersize=4.5, label=label) for marker, fill, edge, label in
            [("o", "white", SLATE, "Participant"), ("D", BLUE, BLUE, "Mean")]], 328, 352, 2)
    for j, (cohort, name, n) in enumerate(COHORTS):
        left, w = [156, 315][j], 141
        text(left + w / 2, 371, f"{name} (n = {n})", ha="center", weight="bold", fontsize=7.7)
        ax = fig.add_axes([left / WIDTH, 1 - 449 / HEIGHT, w / WIDTH, 65 / HEIGHT])
        ax.set(xlim=(-5, 5), ylim=(3.5, -.5), xticks=[-4, -2, 0, 2, 4], yticks=[])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", length=2.3, width=.55, pad=2)
        ax.axvline(0, color="#90A1A7", lw=.7, ls=(0, (2.5, 2.6)))
        for row, (test, base, label) in enumerate(CONTRASTS):
            if not j:
                text(7, 384 + (row + .5) * 65 / 4, label, fontsize=7.2)
            test_by_id, base_by_id = participant_accuracy[cohort, test], participant_accuracy[cohort, base]
            assert test_by_id.keys() == base_by_id.keys()
            delta = [test_by_id[p] - base_by_id[p] for p in sorted(test_by_id)]
            assert max(abs(v) for v in delta) < 4.8
            levels = [0, -.22, .22]
            placed = [[] for _ in levels]
            for value in sorted(delta):
                for level, values in zip(levels, placed):
                    if all(abs(value - other) > .33 for other in values):
                        values.append(value)
                        ax.scatter(value, row + level - .08, s=12.5, facecolor="white",
                                   edgecolor=SLATE, linewidth=.65, zorder=2)
                        break
                else:
                    raise ValueError(f"Participant point collision in {cohort}: {label}")
            ax.scatter(np.mean(delta), row + .27, s=20, marker="D", color=BLUE, linewidth=.32, zorder=3)
    text(306, 478, "Paired difference (percentage points)", ha="center", fontsize=7.6)
    fig.savefig(output, metadata={"Title": "Quadrant decoding and angular error", "CreationDate": None})
    plt.close(fig)


def write_values(path, scores):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in scores:
            writer.writerow({k: fmt(v) if k in ("value", "ci_low", "ci_high") else v for k, v in row.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT.parents[1] / "figures" / "position_decoding_vertical_bars.pdf")
    parser.add_argument("--values", type=Path, default=ROOT / "bar_values.csv")
    args = parser.parse_args()
    a = calibration_scores()
    b, by_participant = curve_scores()
    draw(args.out, a, b, by_participant)
    write_values(args.values, a + b)
