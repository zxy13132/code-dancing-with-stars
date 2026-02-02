import math
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
FAN_VOTES_PATH = ROOT / "res1" / "q1_fan_votes.csv"


def rank_desc(values: pd.Series) -> pd.Series:
    return values.rank(ascending=False, method="min")


def rank_asc(values: pd.Series) -> pd.Series:
    return values.rank(ascending=True, method="min")


def wilson_ci(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (center - half, center + half)


def normal_pvalue(t: float) -> float:
    # two-sided normal approximation for large n
    return 2 * (1 - 0.5 * (1 + math.erf(abs(t) / math.sqrt(2))))

def binom_test_p0_zero(k: int, n: int) -> float:
    # H0: p = 0. For k>0, p-value is 0 under the degenerate null.
    if n <= 0:
        return 1.0
    return 0.0 if k > 0 else 1.0


def classify_bias(method_set: set, judge_set: set, fan_set: set) -> str:
    if method_set == fan_set and method_set == judge_set:
        return "both"
    if method_set == fan_set:
        return "fan"
    if method_set == judge_set:
        return "judge"
    return "other"


def main():
    if not FAN_VOTES_PATH.exists():
        raise FileNotFoundError(f"Missing {FAN_VOTES_PATH}. Run Q1 first.")

    fan_votes = pd.read_csv(FAN_VOTES_PATH)

    week_records = []
    rank_diff_rows = []

    for (season, week), group in fan_votes.groupby(["season", "week"]):
        group = group.copy().reset_index(drop=True)
        n = len(group)
        if n <= 1:
            continue

        # recompute method ranks using points (as required)
        group["judge_rank"] = rank_desc(group["judge_pct"])
        group["fan_rank"] = rank_desc(group["fan_vote_mean"])
        group["judge_points"] = n - group["judge_rank"] + 1
        group["fan_points"] = n - group["fan_rank"] + 1
        group["rank_method_score"] = group["judge_points"] + group["fan_points"]
        group["rank_method_rank"] = rank_desc(group["rank_method_score"])

        group["combined_pct"] = group["judge_pct"] + group["fan_vote_mean"]
        group["percent_method_rank"] = rank_desc(group["combined_pct"])

        # standardized rank difference per contestant
        group["rank_diff"] = group["rank_method_rank"] - group["percent_method_rank"]
        group["std_rank_diff"] = group["rank_diff"] / (n - 1) if n > 1 else 0.0

        # elimination sets
        elim_count = int(group["eliminated_actual"].sum())
        if elim_count == 0:
            rank_elim = set()
            pct_elim = set()
        else:
            # tie-breakers to keep deterministic behavior
            rank_sorted = group.sort_values(
                by=["rank_method_score", "judge_rank", "fan_rank"],
                ascending=[True, False, False],
            )
            pct_sorted = group.sort_values(
                by=["combined_pct", "judge_pct", "fan_vote_mean"],
                ascending=[True, True, True],
            )

            rank_elim = set(rank_sorted.head(elim_count).index.tolist())
            pct_elim = set(pct_sorted.head(elim_count).index.tolist())

        for idx, row in group.iterrows():
            rank_diff_rows.append(
                {
                    "season": int(season),
                    "week": int(week),
                    "contestant_id": row.get("contestant_id", f"S{int(season)}_{row['celebrity_name']}"),
                    "celebrity_name": row["celebrity_name"],
                    "judge_rank": float(row["judge_rank"]),
                    "fan_rank": float(row["fan_rank"]),
                    "rank_method_rank": float(row["rank_method_rank"]),
                    "percent_method_rank": float(row["percent_method_rank"]),
                    "rank_diff": float(row["rank_diff"]),
                    "std_rank_diff": float(row["std_rank_diff"]),
                    "eliminated_rank_method": bool(idx in rank_elim),
                    "eliminated_percent_method": bool(idx in pct_elim),
                }
            )

        if elim_count == 0:
            continue

        judge_sorted = group.sort_values(by=["judge_pct", "fan_vote_mean"], ascending=[True, True])
        fan_sorted = group.sort_values(by=["fan_vote_mean", "judge_pct"], ascending=[True, True])
        judge_elim = set(judge_sorted.head(elim_count).index.tolist())
        fan_elim = set(fan_sorted.head(elim_count).index.tolist())

        week_records.append(
            {
                "season": int(season),
                "week": int(week),
                "n_contestants": int(n),
                "elim_count": int(elim_count),
                "rank_elim_names": "; ".join(group.loc[list(rank_elim), "celebrity_name"].tolist()),
                "pct_elim_names": "; ".join(group.loc[list(pct_elim), "celebrity_name"].tolist()),
                "judge_elim_names": "; ".join(group.loc[list(judge_elim), "celebrity_name"].tolist()),
                "fan_elim_names": "; ".join(group.loc[list(fan_elim), "celebrity_name"].tolist()),
                "divergent": rank_elim != pct_elim,
                "rank_bias": classify_bias(rank_elim, judge_elim, fan_elim),
                "pct_bias": classify_bias(pct_elim, judge_elim, fan_elim),
            }
        )

    week_df = pd.DataFrame(week_records)
    rank_df = pd.DataFrame(rank_diff_rows)

    # overall standardized rank diff stats
    diff_mean = rank_df["std_rank_diff"].mean()
    diff_std = rank_df["std_rank_diff"].std(ddof=1)
    diff_n = len(rank_df)
    t_stat = diff_mean / (diff_std / math.sqrt(diff_n)) if diff_n > 1 else 0.0
    p_value = normal_pvalue(t_stat)

    # elimination divergence stats
    div_n = len(week_df)
    div_k = int(week_df["divergent"].sum())
    div_ratio = div_k / div_n if div_n else 0.0
    div_ci = wilson_ci(div_ratio, div_n)
    div_p0 = binom_test_p0_zero(div_k, div_n)

    # bias counts
    bias_summary = (
        week_df[["rank_bias", "pct_bias"]]
        .apply(pd.Series.value_counts)
        .fillna(0)
        .astype(int)
    )

    # season summary
    season_rank = rank_df.groupby("season")["std_rank_diff"].mean().reset_index(name="avg_std_rank_diff")
    season_div = (
        week_df.groupby("season")["divergent"].mean().reset_index(name="divergence_ratio")
    )
    season_summary = pd.merge(season_rank, season_div, on="season", how="outer").sort_values("season")

    # era summary
    def era_label(s: int) -> str:
        if s <= 2:
            return "S1-2 (Rank)"
        if s <= 27:
            return "S3-27 (Percent)"
        return "S28-34 (Rank Return)"

    season_summary["era"] = season_summary["season"].apply(era_label)
    era_summary = (
        season_summary.groupby("era")[["avg_std_rank_diff", "divergence_ratio"]]
        .mean()
        .reset_index()
    )

    # era dispersion summary (for stability claims)
    rank_df["era"] = rank_df["season"].apply(era_label)
    era_dispersion = rank_df.groupby("era")["std_rank_diff"].agg(
        count="count",
        mean="mean",
        std="std",
        median="median",
        min="min",
        max="max",
    )
    q75 = rank_df.groupby("era")["std_rank_diff"].quantile(0.75)
    q25 = rank_df.groupby("era")["std_rank_diff"].quantile(0.25)
    era_dispersion["iqr"] = q75 - q25
    era_dispersion["abs_mean"] = rank_df.groupby("era")["std_rank_diff"].apply(lambda x: x.abs().mean())
    era_dispersion["var"] = era_dispersion["std"] ** 2
    era_dispersion = era_dispersion.reset_index()

    # controversy case lookup
    cases = ["Jerry Rice", "Billy Ray Cyrus", "Bristol Palin", "Bobby Bones"]
    case_rows = []
    for name in cases:
        sub = rank_df[rank_df["celebrity_name"].str.contains(name, case=False, na=False)]
        if sub.empty:
            continue
        season_week = sub[["season", "week"]].drop_duplicates()
        for _, sw in season_week.iterrows():
            wk = week_df[(week_df["season"] == sw["season"]) & (week_df["week"] == sw["week"])]
            if wk.empty:
                continue
            case_rows.append(
                {
                    "celebrity_name": name,
                    "season": int(sw["season"]),
                    "week": int(sw["week"]),
                    "rank_elim_names": wk["rank_elim_names"].iloc[0],
                    "pct_elim_names": wk["pct_elim_names"].iloc[0],
                    "divergent": bool(wk["divergent"].iloc[0]),
                }
            )

    case_df = pd.DataFrame(case_rows)

    # save outputs
    week_df.to_csv(BASE / "q2_week_comparison.csv", index=False)
    rank_df.to_csv(BASE / "q2_rank_diff.csv", index=False)
    season_summary.to_csv(BASE / "q2_season_summary.csv", index=False)
    era_summary.to_csv(BASE / "q2_era_summary.csv", index=False)
    era_dispersion.to_csv(BASE / "q2_era_dispersion.csv", index=False)
    case_df.to_csv(BASE / "q2_case_summary.csv", index=False)

    # detailed case table with method outcomes
    case_detail_rows = []
    for name in cases:
        sub = rank_df[rank_df["celebrity_name"].str.contains(name, case=False, na=False)]
        for _, row in sub.iterrows():
            case_detail_rows.append(
                {
                    "celebrity_name": row["celebrity_name"],
                    "season": int(row["season"]),
                    "week": int(row["week"]),
                    "actual_eliminated": bool(
                        fan_votes[
                            (fan_votes["season"] == row["season"])
                            & (fan_votes["week"] == row["week"])
                            & (fan_votes["celebrity_name"] == row["celebrity_name"])
                        ]["eliminated_actual"].iloc[0]
                    ),
                    "rank_method_eliminated": bool(row["eliminated_rank_method"]),
                    "percent_method_eliminated": bool(row["eliminated_percent_method"]),
                    "judge_rank": row["judge_rank"],
                    "fan_rank": row["fan_rank"],
                    "rank_method_rank": row["rank_method_rank"],
                    "percent_method_rank": row["percent_method_rank"],
                    "rank_diff": row["rank_diff"],
                }
            )

    pd.DataFrame(case_detail_rows).to_csv(BASE / "q2_case_detail.csv", index=False)

    # significance tests table (concise)
    tests_df = pd.DataFrame(
        [
            {
                "test": "std_rank_diff_mean_t",
                "statistic": t_stat,
                "p_value": p_value,
                "note": "Normal-approx t-test for mean(std_rank_diff)=0",
            },
            {
                "test": "divergence_rate_binom_p0",
                "statistic": f"{div_k}/{div_n}",
                "p_value": div_p0,
                "note": "Binomial test vs p0=0 (degenerate null)",
            },
        ]
    )
    tests_df.to_csv(BASE / "q2_significance_tests.csv", index=False)

    # concise text summary
    summary_lines = [
        "Q2 Summary",
        f"weeks_analyzed={div_n}",
        f"divergence_ratio={div_ratio:.4f}",
        f"divergence_ci95=({div_ci[0]:.4f}, {div_ci[1]:.4f})",
        f"divergence_p0_p~={div_p0:.3e}",
        f"std_rank_diff_mean={diff_mean:.6f}",
        f"std_rank_diff_t={t_stat:.3f}",
        f"std_rank_diff_p~={p_value:.3e}",
        "bias_counts:",
        bias_summary.to_string(),
    ]
    (BASE / "q2_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()
