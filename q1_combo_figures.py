from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
RES1 = ROOT / "res1"
FIG_DIR = RES1 / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "blue": "#4C78A8",
    "orange": "#F58518",
    "green": "#54A24B",
    "red": "#E45756",
    "gray": "#9D9D9D",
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


def add_panel_labels(fig, axes, labels, dy=0.08):
    if isinstance(dy, (list, tuple)):
        dy_list = list(dy)
    else:
        dy_list = [dy] * len(labels)
    for ax, lab, d in zip(axes, labels, dy_list):
        bbox = ax.get_position()
        x = 0.5 * (bbox.x0 + bbox.x1)
        y = bbox.y0 - d
        fig.text(
            x,
            y,
            lab,
            fontsize=11,
            fontweight="bold",
            ha="center",
            va="top",
        )


def add_panel_labels_row(fig, axes, labels, y):
    for ax, lab in zip(axes, labels):
        bbox = ax.get_position()
        x = 0.5 * (bbox.x0 + bbox.x1)
        fig.text(
            x,
            y,
            lab,
            fontsize=11,
            fontweight="bold",
            ha="center",
            va="top",
        )


def add_era_label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    def era_label(season: int) -> str:
        if season <= 2:
            return "S1-2 (Rank)"
        if season <= 27:
            return "S3-27 (Percent)"
        return "S28-34 (Rank+Save)"

    df["era"] = df["season"].apply(era_label)
    return df


def compute_elim_margins(fan_votes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (season, week), group in fan_votes.groupby(["season", "week"]):
        elim = group[group["eliminated_actual"]]
        keep = group[~group["eliminated_actual"]]
        if elim.empty or keep.empty:
            continue
        margin = keep["combined_score_mean"].min() - elim["combined_score_mean"].max()
        rows.append({"season": int(season), "week": int(week), "margin": float(margin)})
    return pd.DataFrame(rows)


def plot_combo_time_uncertainty(week_summary: pd.DataFrame, fan_votes: pd.DataFrame):
    apply_style()
    week_summary = add_era_label(week_summary)
    fan_votes = add_era_label(fan_votes)

    ent = (
        week_summary.groupby(["era", "week"])["relative_entropy"].mean().reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    sns.lineplot(data=ent, x="week", y="relative_entropy", hue="era", marker="o", linewidth=2, ax=axes[0])
    axes[0].set_title("Q1: Relative Entropy over Weeks")
    axes[0].set_ylabel("Mean KL Divergence")
    axes[0].set_xlabel("Week")

    sns.boxplot(
        data=fan_votes,
        x="era",
        y="fan_vote_std",
        hue="era",
        palette=[PALETTE["blue"], PALETTE["orange"], PALETTE["green"]],
        ax=axes[1],
        showfliers=False,
        legend=False,
    )
    axes[1].set_title("Q1: Uncertainty (Std) by Era")
    axes[1].set_ylabel("Posterior Std")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=15)

    # tidy legends
    axes[0].legend(title="Era", loc="upper left")

    plt.tight_layout()
    sns.despine()
    out = FIG_DIR / "q1_combo_time_uncertainty.png"
    if out.exists():
        out.unlink()
    plt.savefig(out, dpi=200)
    plt.close()


def plot_combo_alignment_margin(week_summary: pd.DataFrame, fan_votes: pd.DataFrame):
    apply_style()
    # build weekly mean eliminated ranks (judge vs fan)
    rows = []
    for (season, week), group in fan_votes.groupby(["season", "week"]):
        elim = group[group["eliminated_actual"]]
        if elim.empty:
            continue
        rows.append(
            {
                "week": int(week),
                "judge_rank": float(elim["judge_rank"].mean()),
                "fan_rank": float(elim["fan_rank"].mean()),
            }
        )
    line_df = pd.DataFrame(rows)
    if line_df.empty:
        return
    trend = line_df.groupby("week")[["judge_rank", "fan_rank"]].mean().reset_index()
    trend = trend.melt(id_vars="week", var_name="method", value_name="rank")
    method_map = {"judge_rank": "Judge rank", "fan_rank": "Fan rank"}
    trend["method"] = trend["method"].map(method_map)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # scatter
    sns.scatterplot(
        data=fan_votes,
        x="judge_pct",
        y="fan_vote_mean",
        hue="eliminated_actual",
        palette={False: PALETTE["blue"], True: PALETTE["red"]},
        alpha=0.65,
        edgecolor="none",
        s=30,
        ax=axes[0],
    )
    maxv = max(fan_votes["judge_pct"].max(), fan_votes["fan_vote_mean"].max())
    axes[0].plot([0, maxv], [0, maxv], linestyle="--", color=PALETTE["gray"], linewidth=1)
    axes[0].set_title("Q1: Judge vs Inferred Fan Share")
    axes[0].set_xlabel("Judge Score Share")
    axes[0].set_ylabel("Inferred Fan Vote Share")
    axes[0].legend(title="Eliminated")

    # judge vs fan rank over weeks (eliminated contestants)
    sns.lineplot(
        data=trend,
        x="week",
        y="rank",
        hue="method",
        marker="o",
        linewidth=2,
        ax=axes[1],
    )
    axes[1].set_title("Q1: Judge vs Fan Rank (Eliminated)")
    axes[1].set_xlabel("Week")
    axes[1].set_ylabel("Mean Rank (lower = better)")
    plt.tight_layout()
    fig.subplots_adjust(bottom=0.30)
    sns.despine()
    out = FIG_DIR / "q1_combo_alignment_margin.png"
    if out.exists():
        out.unlink()
    plt.savefig(out, dpi=200)
    plt.close()


def plot_combo_individual_uncertainty(fan_votes: pd.DataFrame, top_n: int = 8):
    apply_style()

    counts = fan_votes.groupby("contestant_id")["week"].count().sort_values(ascending=False)
    top_ids = counts.head(top_n).index.tolist()
    subset = fan_votes[fan_votes["contestant_id"].isin(top_ids)].copy()

    # pick contestant with most weeks for CI example
    pick = counts.head(1).index[0]
    sub_ci = fan_votes[fan_votes["contestant_id"] == pick].sort_values("week")
    mean = sub_ci["fan_vote_mean"].to_numpy()
    std = sub_ci["fan_vote_std"].to_numpy()
    lower = np.clip(mean - 1.96 * std, 0.0, 1.0)
    upper = np.clip(mean + 1.96 * std, 0.0, 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    sns.boxplot(data=subset, x="contestant_id", y="fan_vote_std", color=PALETTE["blue"], ax=axes[0])
    axes[0].set_title("Q1: Posterior Std by Contestant")
    axes[0].set_xlabel("Contestant ID (Top participation)")
    axes[0].set_ylabel("Posterior Std")
    axes[0].tick_params(axis="x", rotation=30)

    axes[1].plot(sub_ci["week"], mean, color=PALETTE["blue"], marker="o", linewidth=2)
    axes[1].fill_between(sub_ci["week"], lower, upper, color=PALETTE["blue"], alpha=0.2)
    title_name = sub_ci["celebrity_name"].iloc[0] if "celebrity_name" in sub_ci.columns else pick
    axes[1].set_title(f"Q1: CI Example ({title_name})")
    axes[1].set_xlabel("Week")
    axes[1].set_ylabel("Fan Vote Share")
    plt.tight_layout()
    fig.subplots_adjust(bottom=0.32)
    sns.despine()
    out = FIG_DIR / "q1_combo_individual_uncertainty.png"
    if out.exists():
        out.unlink()
    plt.savefig(out, dpi=200)
    plt.close()


def main():
    week_summary = pd.read_csv(RES1 / "q1_week_summary.csv")
    fan_votes = pd.read_csv(RES1 / "q1_fan_votes.csv")

    plot_combo_time_uncertainty(week_summary, fan_votes)
    plot_combo_alignment_margin(week_summary, fan_votes)
    plot_combo_individual_uncertainty(fan_votes)

    print("Saved Q1 combo figures to", FIG_DIR)


if __name__ == "__main__":
    main()
