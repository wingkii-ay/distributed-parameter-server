"""Static benchmark figures (matplotlib, light surface).

Palette: validated categorical slots 1 and 2 from the reference data-viz
palette (blue #257de0, orange #f47230). The orange step is below 3:1 contrast
on white, so every chart carries visible value labels and the experiment report
provides a table view.
"""

from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
from matplotlib.ticker import MaxNLocator  # noqa: E402

SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

CONFIG_STYLE = {
    "single_worker": {
        "label": "Single worker",
        "color": "#257de0",
        "linestyle": "-",
    },
    "two_workers": {
        "label": "Two workers",
        "color": "#f47230",
        "linestyle": (0, (5, 2)),
    },
}
CONFIG_ORDER = ("single_worker", "two_workers")

FIGURE_NAMES = {
    "loss": "loss_curves.png",
    "time": "training_time_comparison.png",
    "final_loss": "final_loss_comparison.png",
}


def load_summary(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _apply_base_style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
            "font.size": 9,
            "axes.facecolor": SURFACE,
            "figure.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 1.0,
            "axes.labelcolor": TEXT_PRIMARY,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelcolor": TEXT_SECONDARY,
            "ytick.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )


def _style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1.0, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _title(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=26)
    ax.text(
        0.0,
        1.02,
        subtitle,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        color=TEXT_SECONDARY,
    )


def _new_figure(width: float = 7.2, height: float = 4.3):
    fig = plt.figure(figsize=(width, height), dpi=160)
    return fig, fig.add_axes([0.13, 0.16, 0.84, 0.60])


def _loss_curve(summary: dict, key: str) -> dict:
    return summary["configs"][key]["aggregate"]["loss_curve"]


def plot_loss_curves(summary: dict, output: Path) -> Path:
    fig, ax = _new_figure(7.4, 4.4)
    rounds = None
    for key in CONFIG_ORDER:
        curve = _loss_curve(summary, key)
        rounds = curve["rounds"]
        mean = curve["mean"]
        std = curve["std"]
        lower = [m - s for m, s in zip(mean, std)]
        upper = [m + s for m, s in zip(mean, std)]
        style = CONFIG_STYLE[key]
        ax.fill_between(
            rounds,
            lower,
            upper,
            color=style["color"],
            alpha=0.10,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            rounds,
            mean,
            color=style["color"],
            linewidth=2.0,
            linestyle=style["linestyle"],
            label=style["label"],
            zorder=3,
        )

    ax.set_xlabel("Training round")
    ax.set_ylabel("Global loss")
    ax.set_xlim(0, max(rounds) if rounds else 100)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.set_ylim(bottom=0)
    _style_axes(ax)
    ax.grid(axis="x", visible=False)
    runs = summary["experiment"]["runs_per_config"]
    _title(
        ax,
        "Global training loss per round",
        f"Mean ± 1 std across {runs} runs; round r is evaluated before round r's update",
    )
    ax.legend(loc="upper right")

    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def _bar_height(ax: plt.Axes, target_pixels: float = 20.0) -> float:
    """Approximate a 20 px bar thickness in data units for this axes size."""
    fig_height = ax.figure.get_size_inches()[1] * ax.figure.dpi
    axes_height = ax.get_position().height * fig_height
    y_span = ax.get_ylim()[1] - ax.get_ylim()[0]
    return max(y_span * target_pixels / axes_height, 0.01)


def _horizontal_bar_chart(
    summary: dict,
    output: Path,
    *,
    title: str,
    subtitle: str,
    categories: list[str],
    values: dict[str, list[float]],
    errors: dict[str, list[float]],
    x_label: str,
    value_format: str,
) -> Path:
    fig, ax = _new_figure(7.4, 4.2)
    base_positions = list(range(len(categories) - 1, -1, -1))  # top to bottom
    ax.set_ylim(-0.6, len(categories) - 0.4)
    height = _bar_height(ax)
    gap = height * 0.08
    group_offset = (height + gap) / 2.0

    for index, key in enumerate(CONFIG_ORDER):
        style = CONFIG_STYLE[key]
        offset = (-1 if index == 0 else 1) * group_offset
        positions = [position + offset for position in base_positions]
        ax.barh(
            positions,
            values[key],
            height=height,
            color=style["color"],
            xerr=errors[key],
            error_kw={
                "ecolor": TEXT_SECONDARY,
                "elinewidth": 1.0,
                "capsize": 2,
                "capthick": 1.0,
            },
            label=style["label"],
            zorder=2,
        )
        for y, value, error in zip(positions, values[key], errors[key]):
            ax.text(
                value + error + max(values[key]) * 0.02,
                y,
                value_format.format(value),
                va="center",
                ha="left",
                fontsize=9,
                color=TEXT_PRIMARY,
            )

    ax.set_yticks(base_positions)
    ax.set_yticklabels(categories)
    ax.set_xlabel(x_label)
    longest = max(
        value + error
        for key in CONFIG_ORDER
        for value, error in zip(values[key], errors[key])
    )
    ax.set_xlim(0, longest * 1.35)
    _style_axes(ax, grid_axis="x")
    _title(ax, title, subtitle)
    ax.legend(loc="lower right")
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_training_time(summary: dict, output: Path) -> Path:
    values = {
        key: [
            summary["configs"][key]["aggregate"]["training_seconds"]["mean"],
            summary["configs"][key]["aggregate"]["end_to_end_seconds"]["mean"],
        ]
        for key in CONFIG_ORDER
    }
    errors = {
        key: [
            summary["configs"][key]["aggregate"]["training_seconds"]["std"],
            summary["configs"][key]["aggregate"]["end_to_end_seconds"]["std"],
        ]
        for key in CONFIG_ORDER
    }
    runs = summary["experiment"]["runs_per_config"]
    return _horizontal_bar_chart(
        summary,
        output,
        title="Training and end-to-end time",
        subtitle=f"Mean ± 1 std across {runs} runs; labels are means",
        categories=[
            "Training\n(incl. worker startup)",
            "End-to-end\n(orchestrator)",
        ],
        values=values,
        errors=errors,
        x_label="Seconds",
        value_format="{:.3f}s",
    )


def plot_final_loss(summary: dict, output: Path) -> Path:
    values = {
        key: [summary["configs"][key]["aggregate"]["final_loss"]["mean"]]
        for key in CONFIG_ORDER
    }
    errors = {
        key: [summary["configs"][key]["aggregate"]["final_loss"]["std"]]
        for key in CONFIG_ORDER
    }
    runs = summary["experiment"]["runs_per_config"]
    return _horizontal_bar_chart(
        summary,
        output,
        title="Final global loss after training",
        subtitle=f"Mean ± 1 std across {runs} runs, evaluated at the final parameters",
        categories=["Final loss"],
        values=values,
        errors=errors,
        x_label="Loss",
        value_format="{:.6f}",
    )


def create_figures(
    summary: dict, output_dirs: Sequence[Path]
) -> list[Path]:
    _apply_base_style()
    written: list[Path] = []
    for directory in output_dirs:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        written.append(plot_loss_curves(summary, directory / FIGURE_NAMES["loss"]))
        written.append(
            plot_training_time(summary, directory / FIGURE_NAMES["time"])
        )
        written.append(
            plot_final_loss(summary, directory / FIGURE_NAMES["final_loss"])
        )
    return written
