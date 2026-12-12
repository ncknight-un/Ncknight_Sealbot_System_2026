#!/usr/bin/env python3
"""Create comparison figures from the saved CNN and LSTM test results.

CNN:  grouped bar chart comparing the stacked and shared-encoder CNN tests.
LSTM: simplified plots comparing inputs, splits, and window lengths.
"""
import argparse
import csv
import math
import statistics
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = HERE / "tests_12_03"

# LSTM comparison settings
LSTM_WINDOWS = (1, 16, 64)
LSTM_INPUTS = {
    "imu": "IMU only",
    "pose": "Pose",
    "posediff": "Pose + change",
    "diff": "Change only",
    "diffnoseen": "Change only (no detection)",
}
LSTM_INPUT_ORDER = tuple(LSTM_INPUTS)
LSTM_COLORS = ("#E69F00", "#0072B2", "#D55E00", "#009E73", "#CC79A7")



# ---------------------------------------------------------------------------
# CNN comparison
# ---------------------------------------------------------------------------


def read_cnn_results(path):
    required = {"setting", "seed", "test_bal_pct"}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required columns: {', '.join(sorted(missing))}")

        results = {}
        for line, row in enumerate(reader, start=2):
            try:
                score = float(row["test_bal_pct"])
                seed = int(row["seed"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line} has an invalid score or seed") from exc
            if not math.isfinite(score) or not 0 <= score <= 100:
                raise ValueError(f"{path}:{line} has an invalid balanced-accuracy score: {score}")
            setting = row["setting"].strip()
            if not setting:
                raise ValueError(f"{path}:{line} has an empty setting")
            results.setdefault(setting, []).append((seed, score))

    if not results:
        raise ValueError(f"{path} contains no result rows")
    return results


def cnn_setting_label(setting):
    if setting == "mixed":
        return "Random split"
    if setting.startswith("holdout_"):
        return "Hold out " + setting.removeprefix("holdout_")
    return setting


def make_cnn_plot(stacked, paired, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    settings = list(stacked)
    if set(settings) != set(paired):
        only_stacked = sorted(set(settings) - set(paired))
        only_paired = sorted(set(paired) - set(settings))
        raise ValueError(
            "The CNN summaries must contain the same settings "
            f"(stacked only: {only_stacked}; shared-encoder only: {only_paired})"
        )

    colors = ("#0072B2", "#D55E00")
    labels = ("Stacked CNN", "Shared-encoder pair CNN")
    summaries = (stacked, paired)
    x = np.arange(len(settings))
    width = 0.34

    fig, ax = plt.subplots(figsize=(max(8.5, 2.2 * len(settings)), 5.2))
    for model_idx, (summary, color, label) in enumerate(zip(summaries, colors, labels)):
        means = []
        deviations = []
        runs_by_setting = []
        for setting in settings:
            runs = summary[setting]
            scores = [score for _, score in runs]
            means.append(statistics.mean(scores))
            deviations.append(statistics.stdev(scores) if len(scores) > 1 else 0.0)
            runs_by_setting.append(runs)

        offsets = x + (model_idx - 0.5) * width
        bars = ax.bar(
            offsets,
            means,
            width=width,
            yerr=deviations,
            capsize=4,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            label=label,
            zorder=2,
        )

        for bar, mean, deviation, runs in zip(bars, means, deviations, runs_by_setting):
            center = bar.get_x() + bar.get_width() / 2
            # Keep run markers distinct while preserving their seed labels in the CSV.
            jitter = np.linspace(-0.055, 0.055, len(runs)) if len(runs) > 1 else [0.0]
            ax.scatter(
                [center + j for j in jitter],
                [score for _, score in runs],
                s=26,
                facecolor="white",
                edgecolor="#202124",
                linewidth=0.9,
                zorder=3,
            )
            ax.annotate(
                f"{mean:.1f}%",
                (center, mean + deviation),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#202124",
            )

    ax.axhline(
        25,
        color="#666666",
        linestyle="--",
        linewidth=1.2,
        label="Chance (25%)",
        zorder=1,
    )
    ax.set_xticks(x, [cnn_setting_label(setting) for setting in settings])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Test balanced accuracy (%)")
    fig.suptitle(
        "CNN Test Comparison",
        x=0.07,
        y=0.99,
        ha="left",
        weight="bold",
        fontsize=14,
    )
    fig.text(
        0.07,
        0.94,
        "Bars show mean across seeds; whiskers show ±1 SD; circles show individual runs.",
        fontsize=9,
        color="#555555",
    )
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.tick_params(axis="y", length=0, colors="#555555")
    ax.tick_params(axis="x", length=0, pad=9)

    fig.tight_layout(rect=(0, 0, 1, 0.90))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# LSTM comparison
# ---------------------------------------------------------------------------


def read_lstm_results(path, expected_directions=None):
    required = {"direction", "input", "hidden", "window", "seed", "test_bal"}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required columns: {', '.join(sorted(missing))}")

        results = {}
        seen_runs = set()
        for line, row in enumerate(reader, start=2):
            try:
                direction = row["direction"].strip()
                input_name = row["input"].strip()
                hidden = int(row["hidden"])
                window = int(row["window"])
                seed = int(row["seed"])
                score = float(row["test_bal"])
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line} has an invalid result row") from exc

            if expected_directions is not None and direction not in expected_directions:
                continue
            if expected_directions is None and not direction.startswith("holdout_"):
                continue
            if input_name not in LSTM_INPUTS:
                continue
            if window not in LSTM_WINDOWS:
                continue
            if not math.isfinite(score) or not 0 <= score <= 100:
                raise ValueError(f"{path}:{line} has an invalid balanced-accuracy score: {score}")

            run_key = (direction, input_name, hidden, window, seed)
            if run_key in seen_runs:
                raise ValueError(f"{path}:{line} duplicates run {run_key}")
            seen_runs.add(run_key)
            results.setdefault((direction, input_name, window), []).append(score)

    return results


def mean_and_sd(scores):
    if not scores:
        raise ValueError("No matching LSTM runs found for a plotted group")
    return statistics.mean(scores), statistics.stdev(scores) if len(scores) > 1 else 0.0


def lstm_split_label(direction):
    if direction == "mixed":
        return "Random split"
    if direction.startswith("holdout_"):
        parts = direction.removeprefix("holdout_").split("_")
        if len(parts) == 3:
            return f"Hold out {parts[0]}/{parts[1]}/{parts[2][-2:]}"
    return direction


def summarize_lstm(results, directions):
    by_split = {}
    by_window = {}
    for direction in directions:
        by_split[direction] = {}
        by_window[direction] = {}
        for input_name in LSTM_INPUT_ORDER:
            scores = [
                score
                for window in LSTM_WINDOWS
                for score in results.get((direction, input_name, window), [])
            ]
            by_split[direction][input_name] = mean_and_sd(scores)
            by_window[direction][input_name] = {
                window: mean_and_sd(results.get((direction, input_name, window), []))
                for window in LSTM_WINDOWS
            }
    return by_split, by_window


def make_lstm_plots(by_split, by_window, directions, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [LSTM_INPUTS[name] for name in LSTM_INPUT_ORDER]
    means = np.array([[by_split[d][name][0] for name in LSTM_INPUT_ORDER] for d in directions])

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for ax, direction in zip(axes.flat, directions):
        values = by_split[direction]
        bars = [
            values[name][0]
            for name in LSTM_INPUT_ORDER
        ]
        deviations = [
            values[name][1]
            for name in LSTM_INPUT_ORDER
        ]
        y = np.arange(len(LSTM_INPUT_ORDER))
        ax.barh(
            y,
            bars,
            xerr=deviations,
            capsize=3,
            color=LSTM_COLORS,
            edgecolor="white",
            linewidth=0.7,
            zorder=2,
        )
        for yi, value in zip(y, bars):
            deviation = values[LSTM_INPUT_ORDER[yi]][1]
            ax.text(value + deviation + 1.2, yi, f"{value:.1f}%", va="center", fontsize=8)
        ax.axvline(25, color="#666666", linestyle="--", linewidth=1.1, zorder=1)
        ax.set_title(lstm_split_label(direction), loc="left", weight="bold", fontsize=10)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 115)
        ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=0, colors="#555555")
    fig.suptitle("LSTM Input Comparison by Split", x=0.08, y=0.99, ha="left", weight="bold")
    fig.text(
        0.08,
        0.95,
        "Mean across shared windows (1, 16, 64), hidden sizes, and seeds; bars show ±1 SD; dashed line = 25% chance.",
        fontsize=9,
        color="#555555",
    )
    fig.text(0.5, 0.04, "Test balanced accuracy (%)", ha="center")
    fig.tight_layout(rect=(0.04, 0.07, 1, 0.91))
    path = output_dir / "lstm_input_by_split.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    image = ax.imshow(means.T, cmap="YlGnBu", vmin=25, vmax=90, aspect="auto")
    heatmap_labels = [
        "Random\nsplit" if direction == "mixed" else f"{lstm_split_label(direction).removeprefix('Hold out ')}\nheld out"
        for direction in directions
    ]
    ax.set_xticks(np.arange(len(directions)), heatmap_labels)
    ax.set_yticks(np.arange(len(LSTM_INPUT_ORDER)), labels)
    ax.set_title("LSTM Input Comparison Summary", loc="left", weight="bold", pad=14)
    for row in range(means.shape[1]):
        for col in range(means.shape[0]):
            value = means[col, row]
            ax.text(
                col,
                row,
                f"{value:.1f}%",
                ha="center",
                va="center",
                color="white" if value >= 62 else "#202124",
                fontsize=9,
                weight="bold",
            )
    colorbar = fig.colorbar(image, ax=ax, pad=0.03)
    colorbar.set_label("Mean balanced accuracy (%)")
    ax.tick_params(length=0, axis="both", pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(
        0.08,
        0.02,
        "Mean across shared windows (1, 16, 64), hidden sizes, and seeds. Color scale starts at chance (25%).",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path = output_dir / "lstm_input_heatmap.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    x = np.arange(len(LSTM_WINDOWS))
    for ax, direction in zip(axes.flat, directions):
        for input_idx, input_name in enumerate(LSTM_INPUT_ORDER):
            stats = [by_window[direction][input_name][window] for window in LSTM_WINDOWS]
            values = [item[0] for item in stats]
            errors = [item[1] for item in stats]
            ax.errorbar(
                x,
                values,
                yerr=errors,
                marker="o",
                markersize=4,
                linewidth=1.7,
                capsize=2,
                color=LSTM_COLORS[input_idx],
                label=LSTM_INPUTS[input_name],
            )
        ax.axhline(25, color="#777777", linestyle="--", linewidth=1)
        ax.set_title(lstm_split_label(direction), loc="left", weight="bold", fontsize=10)
        ax.set_xticks(x, ["1\n0.02 s", "16\n0.25 s", "64\n0.98 s"])
        ax.set_ylim(15, 100)
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(length=0, colors="#555555")
    fig.suptitle("LSTM Performance by Window", x=0.08, y=0.99, ha="left", weight="bold")
    fig.text(
        0.08,
        0.95,
        "Mean across hidden sizes and seeds; error bars show ±1 SD. Only windows shared by both tests are shown.",
        fontsize=9,
        color="#555555",
    )
    fig.text(0.5, 0.04, "Window length (frames; 65 frames = 1 second)", ha="center")
    fig.text(0.04, 0.5, "Test balanced accuracy (%)", rotation="vertical", va="center")
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.56, 0.92), ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0.06, 0.07, 1, 0.84))
    path = output_dir / "lstm_window_trends.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return (
        output_dir / "lstm_input_by_split.png",
        output_dir / "lstm_input_heatmap.png",
        output_dir / "lstm_window_trends.png",
    )


def run_cnn(results_dir, output=None):
    stacked_path = results_dir / "03_cnn_stacked" / "summary.csv"
    paired_path = results_dir / "04_cnn_shared_encoder" / "summary.csv"
    output = output or results_dir / "cnn_test_comparison.png"

    stacked = read_cnn_results(stacked_path)
    paired = read_cnn_results(paired_path)
    make_cnn_plot(stacked, paired, output)
    return [output]


def run_lstm(results_dir):
    mixed_path = results_dir / "01_lstm_mixed" / "results.csv"
    holdout_path = results_dir / "02_lstm_holdout_session" / "results.csv"

    mixed = read_lstm_results(mixed_path, {"mixed"})
    holdout = read_lstm_results(holdout_path)
    holdout_directions = sorted(
        {key[0] for key in holdout},
        key=lambda direction: tuple(int(part) for part in direction.removeprefix("holdout_").split("_")),
    )
    if not holdout_directions:
        raise ValueError(f"{holdout_path} contains no held-out session results")
    directions = ["mixed", *holdout_directions]
    results = {**mixed, **holdout}
    by_split, by_window = summarize_lstm(results, directions)
    return list(make_lstm_plots(by_split, by_window, directions, results_dir))


def main():
    parser = argparse.ArgumentParser(
        description="Create comparison figures from the saved CNN and LSTM test results."
    )
    parser.add_argument(
        "--model",
        choices=("all", "cnn", "lstm"),
        default="all",
        help="which comparison to create (default: all)",
    )
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"test results folder (default: {DEFAULT_RESULTS_DIR})",
    )
    parser.add_argument(
        "--cnn_out",
        type=Path,
        help="CNN output image path (default: <results_dir>/cnn_test_comparison.png)",
    )
    args = parser.parse_args()

    saved = []
    try:
        if args.model in ("all", "cnn"):
            saved += [("CNN", path) for path in run_cnn(args.results_dir, args.cnn_out)]
        if args.model in ("all", "lstm"):
            saved += [("LSTM", path) for path in run_lstm(args.results_dir)]
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    for kind, path in saved:
        print(f"Saved {kind} comparison figure: {path.resolve()}")


if __name__ == "__main__":
    main()
