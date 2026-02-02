import math
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import main as q1

ROOT = Path(__file__).resolve().parent
RES1 = ROOT / "res1"
FIG_DIR = RES1 / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def build_week_records():
    df = pd.read_csv(ROOT / "2026_MCM_Problem_C_Data.csv")
    df = q1.add_week_totals(df)
    withdraw_weeks = q1.find_withdraw_weeks(df)
    week_records = []
    for season in sorted(df["season"].unique()):
        for week in q1.WEEKS:
            if (int(season), int(week)) in withdraw_weeks:
                continue
            week_data = q1.get_week_records(df, int(season), int(week))
            if week_data is None:
                continue
            active, judge_pct, elim_idx = week_data
            if len(elim_idx) == 0:
                continue
            week_records.append((int(season), int(week), active, judge_pct, elim_idx))
    return week_records


def run_k_sensitivity(k_values, target_samples=300):
    week_records = build_week_records()
    out_rows = []

    for k in k_values:
        rel_ent_list = []
        for season in sorted(set(r[0] for r in week_records)):
            prev_posterior = {}
            for rec in [r for r in week_records if r[0] == season]:
                _, week, active, judge_pct, elim_idx = rec
                method = q1.season_method(int(season))

                if prev_posterior:
                    prev_vals = np.array(
                        [prev_posterior.get(f"S{int(season)}_{name}", 0.0) for name in active["celebrity_name"]],
                        dtype=float,
                    )
                    if prev_vals.sum() > 0:
                        q = prev_vals / prev_vals.sum()
                    else:
                        q = np.ones(len(active)) / len(active)
                else:
                    q = np.ones(len(active)) / len(active)

                alpha = 1.0 + k * q
                samples, _, _ = q1.sample_posterior(
                    judge_pct,
                    elim_idx,
                    method,
                    alpha,
                    rng=np.random.default_rng(42),
                    target_samples=target_samples,
                    max_draws=300_000,
                    batch=10_000,
                )
                if samples is None:
                    continue
                fan_mean = samples.mean(axis=0)
                rel_entropy = q1.compute_relative_entropy(fan_mean)
                rel_ent_list.append(rel_entropy)
                prev_posterior = {f"S{int(season)}_{name}": val for name, val in zip(active["celebrity_name"], fan_mean)}

        if rel_ent_list:
            out_rows.append(
                {
                    "K": float(k),
                    "mean_relative_entropy": float(np.mean(rel_ent_list)),
                    "std_relative_entropy": float(np.std(rel_ent_list, ddof=1)),
                    "n_weeks": int(len(rel_ent_list)),
                }
            )
        else:
            out_rows.append({"K": float(k), "mean_relative_entropy": 0.0, "std_relative_entropy": 0.0, "n_weeks": 0})

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(RES1 / "q1_k_sensitivity.csv", index=False)
    return out_df


def plot_k_sensitivity(df: pd.DataFrame):
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(7, 5))
    plt.plot(df["K"], df["mean_relative_entropy"], marker="o", color="#F58518")
    if "std_relative_entropy" in df.columns:
        lower = df["mean_relative_entropy"] - df["std_relative_entropy"]
        upper = df["mean_relative_entropy"] + df["std_relative_entropy"]
        plt.fill_between(df["K"], lower, upper, color="#F58518", alpha=0.2)
    plt.title("Q1 Sensitivity: Relative Entropy vs K")
    plt.xlabel("K (Dynamic Prior Weight)")
    plt.ylabel("Mean KL Divergence")
    plt.tight_layout()
    out = FIG_DIR / "q1_sensitivity_k_entropy.png"
    if out.exists():
        out.unlink()
    plt.savefig(out, dpi=200)
    plt.close()


def main():
    k_values = [0, 2, 4, 6, 8, 10]
    df = run_k_sensitivity(k_values, target_samples=300)
    plot_k_sensitivity(df)
    print("Saved", FIG_DIR / "q1_sensitivity_k_entropy.png")


if __name__ == "__main__":
    main()
