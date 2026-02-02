from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

ROOT = Path(__file__).resolve().parent
RES1 = ROOT / "res1"
RES2 = ROOT / "res2"

RES1_FIG = RES1 / "figures"
RES2_FIG = RES2 / "figures"
RES1_FIG.mkdir(parents=True, exist_ok=True)
RES2_FIG.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "blue": "#5B7DB1",
    "light_blue": "#A9C0E8",
    "orange": "#F0A14B",
    "green": "#69B38D",
    "red": "#E3706E",
    "gray": "#9D9D9D",
    "purple": "#8C8EB8",
}


def apply_style():
    sns.set_theme(style="whitegrid", context="notebook", font="DejaVu Sans")
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "axes.titlepad": 10,
        }
    )


def short_name(name: str, max_len: int = 10) -> str:
    if not isinstance(name, str):
        return ""
    if len(name) <= max_len:
        return name
    return name[: max_len - 1] + "…"


def plot_q1_flow_ci():
    fv = pd.read_csv(RES1 / "q1_fan_votes.csv")
    if fv.empty:
        return

    # pick week with max contestants
    counts = fv.groupby(["season", "week"]).size().reset_index(name="n")
    top = counts.sort_values(["n", "season", "week"], ascending=[False, True, True]).iloc[0]
    season = int(top["season"])
    week = int(top["week"])
    sub = fv[(fv["season"] == season) & (fv["week"] == week)].copy()

    # top 8 by inferred fan vote mean
    sub = sub.sort_values("fan_vote_mean", ascending=False).head(8)
    names = [short_name(n) for n in sub["celebrity_name"].tolist()]
    mean = sub["fan_vote_mean"].to_numpy()
    std = sub["fan_vote_std"].to_numpy()
    lo = np.clip(mean - 1.96 * std, 0, 1)
    hi = np.clip(mean + 1.96 * std, 0, 1)

    apply_style()
    fig = plt.figure(figsize=(10.5, 5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.1])

    # flowchart
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_axis_off()
    steps = [
        "Bayes + Dirichlet prior",
        "Apply elimination constraints",
        "Posterior mean / std",
        "KL entropy + accuracy",
    ]
    y = 0.9
    for i, text in enumerate(steps):
        box = FancyBboxPatch(
            (0.05, y - 0.13),
            0.9,
            0.1,
            boxstyle="round,pad=0.02,rounding_size=0.04",
            fc=PALETTE["purple"],
            ec="#6E6F9D",
            lw=1.2,
            alpha=0.9,
        )
        ax0.add_patch(box)
        ax0.text(0.5, y - 0.08, text, ha="center", va="center", fontsize=9, color="white")
        if i < len(steps) - 1:
            ax0.annotate(
                "",
                xy=(0.5, y - 0.15),
                xytext=(0.5, y - 0.2),
                arrowprops=dict(arrowstyle="-|>", lw=1, color="#8E90B4"),
            )
        y -= 0.2
    ax0.text(0.05, 0.05, f"Example: S{season} Week {week}", fontsize=9, color="#555")

    # errorbar plot
    ax1 = fig.add_subplot(gs[0, 1])
    x = np.arange(len(names))
    ax1.errorbar(x, mean, yerr=[mean - lo, hi - mean], fmt="o", color=PALETTE["blue"],
                 ecolor=PALETTE["light_blue"], elinewidth=2, capsize=3)
    ax1.scatter(x, mean, color=PALETTE["blue"], s=40, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20, ha="right")
    ax1.set_ylabel("Inferred Fan Vote Share")
    ax1.set_title("Q1: Posterior Mean with 95% CI")
    ax1.set_ylim(0, max(hi) * 1.15)

    plt.tight_layout()
    out = RES1_FIG / "q1_pretty_flow_ci.png"
    if out.exists():
        out.unlink()
    plt.savefig(out, dpi=200)
    plt.close()


def plot_q2_barline_donut():
    season_summary = pd.read_csv(RES2 / "q2_season_summary.csv")
    week_df = pd.read_csv(RES2 / "q2_week_comparison.csv")
    if season_summary.empty or week_df.empty:
        return

    # pick top 10 seasons by divergence ratio
    season_summary = season_summary.copy()
    season_summary["abs_diff"] = season_summary["avg_std_rank_diff"].abs()
    top = season_summary.sort_values("divergence_ratio", ascending=False).head(10)

    # bias composition (rank method)
    bias_counts = week_df["rank_bias"].value_counts()
    labels = ["both", "fan", "judge", "other"]
    values = [int(bias_counts.get(k, 0)) for k in labels]
    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["red"]]

    apply_style()
    fig = plt.figure(figsize=(10.5, 5))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1])

    # bar + line
    ax0 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(top))
    ax0.bar(x, top["divergence_ratio"], color=PALETTE["blue"], alpha=0.85, label="Divergence ratio")
    ax1 = ax0.twinx()
    ax1.plot(x, top["abs_diff"], color=PALETTE["orange"], marker="o", linewidth=2, label="|Mean rank diff|")
    ax0.set_xticks(x)
    ax0.set_xticklabels(top["season"].astype(int), rotation=0)
    ax0.set_xlabel("Season (top 10 by divergence)")
    ax0.set_ylabel("Divergence ratio")
    ax1.set_ylabel("|Mean standardized rank diff|")
    ax0.set_title("Q2: Divergence vs Rank-Diff (Top Seasons)")

    # donut
    ax2 = fig.add_subplot(gs[0, 1])
    wedges, _ = ax2.pie(values, colors=colors, startangle=90,
                        wedgeprops=dict(width=0.35, edgecolor="white"))
    ax2.set_aspect("equal")
    ax2.set_title("Bias Composition (Rank)")
    ax2.legend(wedges, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)

    plt.tight_layout()
    out = RES2_FIG / "q2_pretty_barline_donut.png"
    if out.exists():
        out.unlink()
    plt.savefig(out, dpi=200)
    plt.close()


def main():
    plot_q1_flow_ci()
    plot_q2_barline_donut()
    print("Saved pretty figures to res1/figures and res2/figures")


if __name__ == "__main__":
    main()
