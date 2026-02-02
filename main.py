import numpy as np
import pandas as pd
from pathlib import Path


WEEKS = range(1, 12)
DATA_PATH = Path(__file__).with_name("2026_MCM_Problem_C_Data.csv")
PRIOR_K = 5.0


def add_week_totals(df: pd.DataFrame) -> pd.DataFrame:
    for week in WEEKS:
        cols = [c for c in df.columns if c.startswith(f"week{week}_judge")]
        scores = df[cols]
        total = scores.sum(axis=1, skipna=True)
        all_nan = scores.isna().all(axis=1)
        total = total.mask(all_nan, np.nan)
        df[f"week{week}_total"] = total
    return df


def find_withdraw_weeks(df: pd.DataFrame) -> set[tuple[int, int]]:
    withdraw_rows = df[df["results"] == "Withdrew"]
    if withdraw_rows.empty:
        return set()

    total_cols = [f"week{w}_total" for w in WEEKS]
    withdraw_weeks: set[tuple[int, int]] = set()
    for _, row in withdraw_rows.iterrows():
        last_week = None
        for w, col in zip(WEEKS, total_cols):
            val = row[col]
            if pd.notna(val) and val > 0:
                last_week = w
        if last_week is not None:
            withdraw_weeks.add((int(row["season"]), int(last_week)))
    return withdraw_weeks


def get_week_records(df: pd.DataFrame, season: int, week: int):
    total_col = f"week{week}_total"
    season_df = df[df["season"] == season].copy()
    active = season_df[season_df[total_col] > 0].copy()
    if active.empty:
        return None

    judge_total = active[total_col].to_numpy()
    if judge_total.sum() <= 0:
        return None

    judge_pct = judge_total / judge_total.sum()
    elim_mask = active["results"].str.contains(f"Eliminated Week {week}", na=False)
    elim_idx = np.where(elim_mask.to_numpy())[0]
    return active.reset_index(drop=True), judge_pct, elim_idx


def sample_posterior(
    judge_pct: np.ndarray,
    elim_idx: np.ndarray,
    method: str,
    alpha: np.ndarray,
    rng: np.random.Generator,
    target_samples: int = 1000,
    max_draws: int = 1_000_000,
    batch: int = 20_000,
):
    if len(elim_idx) == 0:
        return None, 0, 0.0

    n = len(judge_pct)
    accepted = []
    draws = 0
    accepted_count = 0
    while draws < max_draws and sum(len(a) for a in accepted) < target_samples:
        size = min(batch, max_draws - draws)
        samples = rng.dirichlet(alpha, size=size)
        if method == "percent":
            cond = constraint_percent(samples, judge_pct, elim_idx)
        elif method == "rank":
            cond = constraint_rank(samples, judge_pct, elim_idx, allow_bottom_two=False)
        else:
            cond = constraint_rank(samples, judge_pct, elim_idx, allow_bottom_two=True)
        if cond.any():
            accepted.append(samples[cond])
            accepted_count += int(cond.sum())
        draws += size

    if not accepted:
        return None, draws, 0.0

    samples = np.vstack(accepted)
    if len(samples) > target_samples:
        samples = samples[:target_samples]
    acc_rate = accepted_count / draws if draws else 0.0
    return samples, draws, acc_rate


def rank_desc(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(ascending=False, method="min").to_numpy()


def season_method(season: int) -> str:
    if season <= 2:
        return "rank"
    if season <= 27:
        return "percent"
    return "rank_save"


def constraint_percent(samples: np.ndarray, judge_pct: np.ndarray, elim_idx: np.ndarray) -> np.ndarray:
    combined = samples + judge_pct
    mask = np.zeros(combined.shape[1], dtype=bool)
    mask[elim_idx] = True
    if mask.all():
        return np.ones(combined.shape[0], dtype=bool)
    return combined[:, mask].max(axis=1) <= combined[:, ~mask].min(axis=1)


def constraint_rank(
    samples: np.ndarray,
    judge_pct: np.ndarray,
    elim_idx: np.ndarray,
    allow_bottom_two: bool,
) -> np.ndarray:
    n = len(judge_pct)
    judge_rank = rank_desc(judge_pct)
    judge_points = n - judge_rank + 1

    order = np.argsort(-samples, axis=1)
    fan_rank = np.empty_like(order)
    fan_rank[np.arange(samples.shape[0])[:, None], order] = np.arange(1, n + 1)
    fan_points = n - fan_rank + 1
    score = fan_points + judge_points

    if allow_bottom_two and len(elim_idx) == 1:
        bottom_two = np.argpartition(score, 2, axis=1)[:, :2]
        elim = elim_idx[0]
        return (bottom_two == elim).any(axis=1)

    mask = np.zeros(n, dtype=bool)
    mask[elim_idx] = True
    if mask.all():
        return np.ones(score.shape[0], dtype=bool)
    return score[:, mask].max(axis=1) <= score[:, ~mask].min(axis=1)


def compute_relative_entropy(fan_mean: np.ndarray) -> float:
    n = len(fan_mean)
    if n == 0:
        return 0.0
    uniform = 1.0 / n
    eps = 1e-12
    return float(np.sum(fan_mean * np.log((fan_mean + eps) / uniform)))


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing data file: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df = add_week_totals(df)

    withdraw_weeks = find_withdraw_weeks(df)

    week_summaries = []
    fan_vote_rows = []

    rng = np.random.default_rng(42)
    total_weeks = 0
    correct_weeks = 0
    skipped_withdraw = 0
    skipped_no_elim = 0
    skipped_no_samples = 0

    for season in sorted(df["season"].unique()):
        prev_posterior: dict[str, float] = {}
        for week in WEEKS:
            if (int(season), int(week)) in withdraw_weeks:
                skipped_withdraw += 1
                continue

            week_data = get_week_records(df, int(season), int(week))
            if week_data is None:
                continue

            active, judge_pct, elim_idx = week_data
            if len(elim_idx) == 0:
                skipped_no_elim += 1
                continue

            method = season_method(int(season))
            # dynamic Dirichlet prior based on previous week posterior mean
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
            alpha = 1.0 + PRIOR_K * q

            samples, draws, acc_rate = sample_posterior(judge_pct, elim_idx, method, alpha, rng)
            if samples is None:
                skipped_no_samples += 1
                continue

            fan_mean = samples.mean(axis=0)
            fan_std = samples.std(axis=0)
            combined = judge_pct + fan_mean

            # ranking method (by rank points)
            n_active = len(active)
            judge_rank = rank_desc(judge_pct)
            fan_rank = rank_desc(fan_mean)
            judge_points = n_active - judge_rank + 1
            fan_points = n_active - fan_rank + 1
            rank_method_score = judge_points + fan_points
            rank_method_rank = rank_desc(rank_method_score)

            # percent method (by combined percentage)
            percent_method_rank = rank_desc(combined)

            # rank difference (rank method - percent method)
            rank_diff = rank_method_rank - percent_method_rank
            std_rank_diff = rank_diff / (n_active - 1) if n_active > 1 else 0.0

            elim_count = len(elim_idx)
            pred_idx = np.argsort(combined)[:elim_count]
            if method == "percent":
                pred_correct = set(pred_idx) == set(elim_idx)
            elif method == "rank":
                pred_rank = np.argsort(rank_method_score)[:elim_count]
                pred_correct = set(pred_rank) == set(elim_idx)
                pred_idx = pred_rank
            else:
                bottom_two = set(np.argsort(rank_method_score)[:2])
                pred_correct = set(elim_idx).issubset(bottom_two)
                pred_idx = np.array(list(bottom_two))

            rel_entropy = compute_relative_entropy(fan_mean)

            total_weeks += 1
            correct_weeks += int(pred_correct)

            elim_names = active.loc[elim_idx, "celebrity_name"].tolist()
            pred_names = active.loc[pred_idx, "celebrity_name"].tolist()

            week_summaries.append(
                {
                    "season": int(season),
                    "week": int(week),
                    "active_count": int(len(active)),
                    "elim_count": int(elim_count),
                    "eliminated_names": "; ".join(elim_names),
                    "predicted_names": "; ".join(pred_names),
                    "pred_correct": bool(pred_correct),
                    "relative_entropy": rel_entropy,
                    "acceptance_rate": acc_rate,
                    "draws": int(draws),
                    "samples": int(len(samples)),
                }
            )

            # elimination labels by method (bottom elim_count)
            rank_sorted = (
                pd.DataFrame(
                    {
                        "rank_method_score": rank_method_score,
                        "judge_rank": judge_rank,
                        "fan_rank": fan_rank,
                    }
                )
                .sort_values(
                    by=["rank_method_score", "judge_rank", "fan_rank"],
                    ascending=[True, False, False],
                )
                .index.tolist()
            )
            percent_sorted = (
                pd.DataFrame(
                    {
                        "combined": combined,
                        "judge_pct": judge_pct,
                        "fan_mean": fan_mean,
                    }
                )
                .sort_values(
                    by=["combined", "judge_pct", "fan_mean"],
                    ascending=[True, True, True],
                )
                .index.tolist()
            )
            rank_elim_set = set(rank_sorted[:elim_count])
            percent_elim_set = set(percent_sorted[:elim_count])

            for i, row in active.iterrows():
                contestant_id = f"S{int(season)}_{row['celebrity_name']}"
                fan_vote_rows.append(
                    {
                        "season": int(season),
                        "week": int(week),
                        "contestant_id": contestant_id,
                        "celebrity_name": row["celebrity_name"],
                        "judge_pct": float(judge_pct[i]),
                        "fan_vote_mean": float(fan_mean[i]),
                        "fan_vote_std": float(fan_std[i]),
                        "combined_score_mean": float(combined[i]),
                        "judge_rank": float(judge_rank[i]),
                        "fan_rank": float(fan_rank[i]),
                        "rank_method_rank": float(rank_method_rank[i]),
                        "percent_method_rank": float(percent_method_rank[i]),
                        "rank_diff": float(rank_diff[i]),
                        "std_rank_diff": float(std_rank_diff[i]),
                        "eliminated_actual": bool(i in elim_idx),
                        "eliminated_pred": bool(i in pred_idx),
                        "eliminated_rank_method": bool(i in rank_elim_set),
                        "eliminated_percent_method": bool(i in percent_elim_set),
                    }
                )

            # update prior for next week using posterior mean of current week
            prev_posterior = {
                f"S{int(season)}_{row['celebrity_name']}": float(fan_mean[i])
                for i, row in active.iterrows()
            }

    # Save outputs
    df.to_csv(DATA_PATH.with_name("preprocessed_wide.csv"), index=False)
    pd.DataFrame(week_summaries).to_csv(DATA_PATH.with_name("q1_week_summary.csv"), index=False)
    pd.DataFrame(fan_vote_rows).to_csv(DATA_PATH.with_name("q1_fan_votes.csv"), index=False)

    accuracy = correct_weeks / total_weeks if total_weeks else 0.0
    print("Q1 finished")
    print(f"weeks_modeled={total_weeks}")
    print(f"accuracy={accuracy:.4f}")
    print(f"skipped_withdraw_weeks={skipped_withdraw}")
    print(f"skipped_no_elimination={skipped_no_elim}")
    print(f"skipped_no_samples={skipped_no_samples}")


if __name__ == "__main__":
    main()
