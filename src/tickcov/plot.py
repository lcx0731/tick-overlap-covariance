"""Render the two fixed-clock comparisons from the saved report."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


def draw(report, path):
    clean, noisy = report["scenarios"]
    points = clean["grids"]
    seconds = [g["seconds"] for g in points]
    ink, gray, teal, rust = "#132D42", "#475E70", "#00786B", "#B4441B"
    with plt.rc_context({"font.size": 10, "text.color": ink, "axes.labelcolor": gray,
                         "xtick.color": gray, "ytick.color": gray}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.5))
        fig.subplots_adjust(left=.073, right=.96, top=.70, bottom=.22, wspace=.22)
        fig.text(.056, .90, "When the quotes arrive at different times", fontsize=20, weight="bold")
        fig.text(.056, .825, "Synthetic log prices   /   600 seconds   /   Fixed clocks   /   "
                 f"{report['paths']:,} paired paths per noise level", color=gray, fontsize=11)
        for ax in (left, right):
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", linewidth=.8, color="#DCE4EC")
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=7)
            ax.set_xscale("log")
            ax.set_xticks([1, 2, 5, 10, 20, 30, 60, 120])
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.minorticks_off()
            ax.set_xlim(.9, 134)
            ax.set_xlabel("Grid spacing in seconds (log scale)", labelpad=9)

        left.set_title("A    Mean covariance estimate", loc="left", fontsize=12, color=ink,
                       weight="bold", pad=14)
        left.set_ylim(0, .71)
        left.axhline(clean["hy"]["mean"], color=ink, ls="--", lw=1.7)
        left.text(1, .626, "Target and HY expectation", fontsize=9, color=ink)
        left.plot(seconds, [g["previous"]["mean"] for g in points], color=teal, lw=2.3,
                  label="Previous tick, theory")
        left.scatter(seconds, [g["previous"]["simulation_mean"] for g in points],
                     s=32, edgecolor=teal, facecolor="white", lw=1.5, zorder=3,
                     label="Simulation, clean quotes")
        left.legend(loc="lower right", frameon=False, fontsize=9)

        right.set_title("B    Root mean squared error", loc="left", fontsize=12,
                        color=ink, weight="bold", pad=14)
        right.set_ylim(.12, .83)
        for data, name, color, marker in [(clean, "Clean", teal, "o"), (noisy, "Noisy", rust, "s")]:
            right.plot(seconds, [g["previous"]["rmse"] for g in data["grids"]],
                       marker=marker, lw=2, ms=5, color=color, label=name + " grid")
            right.axhline(data["hy"]["rmse"], ls="--", color=color, lw=1.6, label=name + " HY")
        right.legend(frameon=False, ncol=2, loc="upper center", fontsize=9, columnspacing=2.5)
        fig.text(.056, .046, "HY = Hayashi–Yoshida. Dashed lines use the original clocks. "
                 "Noisy quotes add independent Gaussian errors with SD 0.15.", color=gray, fontsize=9)
        fig.savefig(path, dpi=150, metadata={"Software": "tickcov"})
        plt.close(fig)
