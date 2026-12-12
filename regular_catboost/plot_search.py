import argparse
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import pandas as pd


def plot_results(results_path, figure_path):
    results = pd.read_csv(results_path)
    groups = list(results.groupby("window")["mean_macro_f1"])
    windows = [window for window, _ in groups]
    winner = results.loc[results["mean_macro_f1"].idxmax()]

    figure = Figure(figsize=(7.2, 4.2), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.boxplot([scores for _, scores in groups], positions=windows, widths=0.45, showfliers=False)
    for window, scores in groups:
        offsets = [(i - (len(scores) - 1) / 2) * 0.22 / max(1, len(scores) - 1) for i in range(len(scores))]
        axis.scatter([window + offset for offset in offsets], scores, color="#2978a0", zorder=3)
    axis.scatter(winner["window"], winner["mean_macro_f1"], color="#b13f28", marker="*", s=120, zorder=4, label="Best config")
    axis.set_xticks(windows)
    axis.set_xlabel("Context words on each side")
    axis.set_ylabel("Mean cross-validation macro-F1")
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.set_title("CatBoost configuration scores by context window")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="best")
    figure.savefig(figure_path, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot the macro-F1 distribution from CatBoost search results.")
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plot_results(args.results, args.output or args.results.with_name("macro_f1.png"))
