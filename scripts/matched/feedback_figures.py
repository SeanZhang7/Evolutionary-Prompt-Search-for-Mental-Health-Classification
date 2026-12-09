"""Figures for the three-seed, three-class DepSign component-feedback experiment."""

from pathlib import Path
from statistics import fmean

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


LABELS = {"not_depression": "No depression", "moderate": "Moderate", "severe": "Severe"}
INK, TEAL, ORANGE, BLUE = "#183447", "#007D72", "#B55120", "#436A9E"
GRID = "#D8E0E4"
HEATMAP = LinearSegmentedColormap.from_list("post_count", ["#F3F7F6", "#75BBB0", "#00554E"])


def _figure(title, size):
    fig = Figure(figsize=size, layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    fig.get_layout_engine().set(w_pad=0.13, h_pad=0.12)
    fig.suptitle(title, fontsize=17, fontweight="bold", color=INK)
    return fig


def _chart(fig, caption, ylabel):
    ax = fig.subplots()
    ax.set_title(caption, fontsize=10, color=INK, pad=13)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.tick_params(length=0, pad=6, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color(GRID)
    return ax


def _generation_axis(ax, generations):
    ax.set_xticks([g["generation"] for g in generations])
    ax.set_xlabel("Generation (G0 = initial population)", fontsize=11, labelpad=8)


def _legend(fig, ax, columns):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=columns, frameon=False,
               columnspacing=1.5, fontsize=10)


def _evolution(generations):
    fig = _figure("Fitness over ten generations", (8.8, 5.1))
    ax = _chart(fig, "100 search posts  ·  each point averages the three seed runs",
                "Search macro-F1")
    xs = [g["generation"] for g in generations]
    ax.plot(xs, [g["best_macro_f1"] for g in generations], color=TEAL, linewidth=2.5,
            marker="o", markersize=5, label="Best retained prompt")
    ax.plot(xs, [g["mean_macro_f1"] for g in generations], color=ORANGE, linewidth=2.2,
            linestyle="--", marker="s", markersize=4, label="Mean of ten retained prompts")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    _generation_axis(ax, generations)
    _legend(fig, ax, 2)
    return fig


def _f1_comparison(initial, winners):
    fig = _figure("Initial and evolved prompts on the confirmation set", (9.4, 5.2))
    ax = _chart(fig, "300 confirmation posts  ·  each winner was selected on the 100 search posts",
                "Confirmation F1")
    xs = list(range(4))

    def scores(metrics):
        return [metrics["macro_f1"], *(metrics["per_class"][key]["f1"] for key in LABELS)]

    ax.scatter([x - 0.24 for x in xs], scores(initial), color=INK, s=46, marker="s",
               label="Initial best (G0)", zorder=3)
    per_seed = [scores(winners[seed]) for seed in sorted(winners)]
    for (offset, marker, color), seed, values in zip(
        [(-0.03, "o", TEAL), (0.1, "^", BLUE), (0.23, "D", ORANGE)],
        sorted(winners), per_seed, strict=True
    ):
        ax.scatter([x + offset for x in xs], values, color=color, edgecolors="white",
                   linewidths=0.65, s=54, marker=marker, label=f"Seed {seed}", zorder=4)
    means = [fmean(values) for values in zip(*per_seed, strict=True)]
    ax.hlines(means, [x - 0.08 for x in xs], [x + 0.28 for x in xs],
              color=INK, linewidth=2.2, label="Winners’ mean", zorder=2)
    ax.set_xticks(xs, ["Macro-F1", *LABELS.values()])
    ax.set_xlim(-0.52, 3.52)
    ax.set_ylim(0, 1.02)
    _legend(fig, ax, 5)
    return fig


def _confusions(initial, winners):
    fig = _figure("Confusion matrices on the same 300 confirmation posts", (10.6, 7.6))
    axes = fig.subplots(2, 2).ravel()
    panels = [("Initial best (G0)", initial)]
    panels.extend((f"Evolved winner  ·  seed {seed}", winners[seed]) for seed in sorted(winners))
    maximum = max(max(row) for _, metrics in panels for row in metrics["confusion_matrix"]["values"])
    norm = Normalize(0, max(1, maximum))
    for ax, (title, metrics) in zip(axes, panels, strict=True):
        matrix = metrics["confusion_matrix"]
        rows, cols, values = matrix["rows"], matrix["columns"], matrix["values"]
        image = ax.imshow(values, cmap=HEATMAP, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_title(title, fontsize=12, color=INK, fontweight="bold", pad=8)
        ax.set_xticks(range(len(cols)), [LABELS.get(label, label) for label in cols], fontsize=9)
        ax.set_yticks(range(len(rows)), [LABELS[label] for label in rows], fontsize=9)
        ax.set_xlabel("Predicted label", fontsize=10)
        ax.set_ylabel("True label", fontsize=10)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for y, row in enumerate(values):
            for x, count in enumerate(row):
                ax.text(x, y, str(count), ha="center", va="center", fontsize=12,
                        color="white" if norm(count) > 0.63 else INK)
    colorbar = fig.colorbar(image, ax=axes.tolist(), location="bottom", shrink=0.65, aspect=40)
    colorbar.set_label("Number of posts in each cell", fontsize=10)
    colorbar.locator = MaxNLocator(nbins=6, integer=True)
    colorbar.update_ticks()
    return fig


def _similarity(generations):
    fig = _figure("Label-definition similarity to the initial wording", (8.8, 5.1))
    ax = _chart(fig, "Best prompt so far on the 100 search posts  ·  mean across the three seed runs",
                "TF-IDF cosine similarity to G0")
    xs = [g["generation"] for g in generations]
    styles = [(TEAL, "-", "o"), (ORANGE, "--", "s"), (BLUE, "-.", "^")]
    for (key, label), (color, linestyle, marker) in zip(LABELS.items(), styles, strict=True):
        ys = [g["label_similarity"][key] for g in generations]
        ax.plot(xs, ys, color=color, linestyle=linestyle, marker=marker, linewidth=2.2,
                markersize=4.5, label=label)
    ax.set_ylim(-0.025, 1.035)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    _generation_axis(ax, generations)
    _legend(fig, ax, 3)
    return fig


def write_figures(output, generations, initial, winners):
    """Write four PNGs from validated trajectories and confirmation-set metrics."""
    output = Path(output)
    for filename, plot, args in (
        ("evolution_f1.png", _evolution, (generations,)),
        ("initial_vs_best_f1.png", _f1_comparison, (initial, winners)),
        ("confusion_matrix.png", _confusions, (initial, winners)),
        ("similarity_curve.png", _similarity, (generations,)),
    ):
        fig = plot(*args)
        fig.savefig(output / filename, dpi=185)
