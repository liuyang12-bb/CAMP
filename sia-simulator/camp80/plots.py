"""Plot seed-paired placement and completion-time outcomes."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root):
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))["summary"]
    scenarios = [(w, p) for w in ("W1", "W2") for p in ("P1", "P2", "P3", "P4")]
    panels = (
        ("Fixed: placement effect on Goodput", "fixed", "D_vs_B_aggregate_goodput_pct"),
        ("Closed: change in average JCT", "closed", "D_vs_B_mean_jct_s_pct"),
        ("Closed: change in makespan", "closed", "D_vs_B_makespan_s_pct"),
    )
    for filename, subset in (("placement-and-jct.png", panels),):
        fig, axes = plt.subplots(1, len(subset), figsize=(14.6, 5.2), sharey=True, layout="constrained")
        for ax, (title, phase, field) in zip(axes, subset):
            for i, (w, p) in enumerate(scenarios):
                result = summary[w][p][phase]["paired_comparisons"][field]
                center = result["mean"]
                ax.errorbar(center, i, xerr=[[center - result["min"]],
                                            [result["max"] - center]],
                            marker="o", linestyle="none", capsize=4,
                            color="#157184" if w == "W1" else "#a74629")
            ax.axvline(0, color="#68737e", lw=1, ls="--")
            ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
            ax.set_xlabel("D relative to B (%)")
            ax.grid(axis="x", color="#d9e0e7", linewidth=.7)
            ax.set_axisbelow(True)
            ax.spines[["right", "top", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0)
        axes[0].set_yticks(range(len(scenarios)), [f"{w} / {p}" for w, p in scenarios])
        axes[0].invert_yaxis()
        fig.suptitle("CAMP v1.2 | 80 jobs on 80 GPUs", fontsize=16, fontweight="bold",
                     horizontalalignment="left", x=.01)
        fig.text(.01, -.01, "Points are paired-seed means. Bars span all 10 seeds.", fontsize=9,
                 color="#36434d")
        fig.savefig(root / filename, dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    plot(parser.parse_args().results)
