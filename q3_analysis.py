import math
from pathlib import Path

import numpy as np
import pandas as pd

import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.duration.hazard_regression import PHReg

from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from scipy import stats


BASE = Path(__file__).resolve().parent
RES1 = BASE / "res1"
RES3 = BASE / "res3"
RES3.mkdir(exist_ok=True)
WEEKS = range(1, 12)


def map_region(state: str, country: str) -> str:
    if pd.isna(country) or country.strip() == "":
        country = "United States"
    if country.strip() != "United States":
        return "NonUS"
    return "US"


def build_judge_avg_long(base: pd.DataFrame) -> pd.DataFrame:
    records = []
    for week in WEEKS:
        cols = [c for c in base.columns if c.startswith(f"week{week}_judge")]
        if not cols:
            continue
        scores = base[cols]
        mean = scores.mean(axis=1, skipna=True)
        all_nan = scores.isna().all(axis=1)
        mean = mean.mask(all_nan, np.nan)
        tmp = base[["season", "celebrity_name"]].copy()
        tmp["week"] = week
        tmp["judge_avg"] = mean
        records.append(tmp)
    if not records:
        return pd.DataFrame(columns=["season", "celebrity_name", "week", "judge_avg"])
    return pd.concat(records, ignore_index=True)


def industry_group(ind: str) -> str:
    if pd.isna(ind):
        return "Arts"
    s = ind.lower()
    if "athlete" in s or "racing" in s or "sports" in s or "fitness" in s:
        return "Sports"
    non_arts = [
        "politician", "military", "astronaut", "journalist", "news", "entrepreneur",
        "conservationist", "motivational", "con artist"
    ]
    if any(x in s for x in non_arts):
        return "NonArts"
    return "Arts"


def add_stage(active_count: int) -> int:
    if active_count >= 8:
        return 1
    if active_count >= 5:
        return 2
    if active_count == 4:
        return 3
    return 4


def build_features():
    base = pd.read_csv(BASE / "2026_MCM_Problem_C_Data.csv")
    fan_votes = pd.read_csv(RES1 / "q1_fan_votes.csv")

    base = base.rename(columns={"celebrity_homecountry/region": "home_country"})
    base["region_group"] = base.apply(
        lambda r: map_region(r["celebrity_homestate"], r["home_country"]), axis=1
    )
    base["industry_group"] = base["celebrity_industry"].apply(industry_group)
    base["has_partner"] = base["ballroom_partner"].notna() & (base["ballroom_partner"].astype(str).str.strip() != "")

    # returning contestant
    name_counts = base["celebrity_name"].value_counts()
    base["is_returning"] = base["celebrity_name"].map(name_counts).fillna(0).astype(int) > 1
    base["is_allstar15"] = base["season"] == 15

    # season-level averages
    season_stats = (
        fan_votes.groupby(["season", "celebrity_name"])
        .agg(
            avg_judge_pct=("judge_pct", "mean"),
            avg_fan_vote=("fan_vote_mean", "mean"),
            weeks=("week", "count"),
        )
        .reset_index()
    )

    base = base.merge(season_stats, on=["season", "celebrity_name"], how="left")

    # professional dancer features (prior seasons)
    base_sorted = base.sort_values(["ballroom_partner", "season"])
    pro_features = []
    for partner, grp in base_sorted.groupby("ballroom_partner"):
        prev_rows = []
        for _, row in grp.iterrows():
            prev = [r for r in prev_rows if r["season"] < row["season"]]
            if prev:
                prev_df = pd.DataFrame(prev)
                pro_features.append(
                    {
                        "season": row["season"],
                        "ballroom_partner": partner,
                        "pro_prev_seasons": prev_df["season"].nunique(),
                        "pro_prev_wins": int((prev_df["placement"] == 1).sum()),
                        "pro_prev_avg_place": prev_df["placement"].mean(),
                        "pro_prev_avg_judge": prev_df["avg_judge_pct"].mean(),
                    }
                )
            else:
                pro_features.append(
                    {
                        "season": row["season"],
                        "ballroom_partner": partner,
                        "pro_prev_seasons": 0,
                        "pro_prev_wins": 0,
                        "pro_prev_avg_place": np.nan,
                        "pro_prev_avg_judge": np.nan,
                    }
                )
            prev_rows.append(row)

    pro_features = pd.DataFrame(pro_features)
    base = base.merge(pro_features, on=["season", "ballroom_partner"], how="left")

    # weekly panel
    judge_avg_long = build_judge_avg_long(base)
    panel = fan_votes.merge(
        base[
            [
                "season",
                "celebrity_name",
                "placement",
                "results",
                "celebrity_age_during_season",
                "industry_group",
                "region_group",
                "ballroom_partner",
                "has_partner",
                "is_returning",
                "is_allstar15",
                "avg_judge_pct",
                "avg_fan_vote",
                "weeks",
                "pro_prev_seasons",
                "pro_prev_wins",
                "pro_prev_avg_place",
                "pro_prev_avg_judge",
            ]
        ],
        on=["season", "celebrity_name"],
        how="left",
    )
    panel = panel.merge(judge_avg_long, on=["season", "celebrity_name", "week"], how="left")

    # stage by active count
    active_counts = (
        panel.groupby(["season", "week"])["celebrity_name"].count().reset_index(name="active_count")
    )
    active_counts["stage"] = active_counts["active_count"].apply(add_stage)
    panel = panel.merge(active_counts[["season", "week", "stage"]], on=["season", "week"], how="left")

    # divergence index
    panel["rank_divergence"] = panel["judge_rank"] - panel["fan_rank"]

    return base, panel


def standardize(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        mean = df[c].mean()
        std = df[c].std(ddof=0)
        if std == 0 or np.isnan(std):
            df[c] = 0.0
        else:
            df[c] = (df[c] - mean) / std
    return df


def run_univariate_tests(panel: pd.DataFrame, cont_cols: list[str], cat_cols: list[str]):
    rows = []
    for y in ["judge_pct", "fan_vote_mean"]:
        for c in cont_cols:
            series = panel[[y, c]].dropna()
            if series.empty:
                continue
            rho, p = stats.spearmanr(series[c], series[y])
            rows.append({"target": y, "feature": c, "test": "spearman", "stat": rho, "p_value": p})
        for c in cat_cols:
            series = panel[[y, c]].dropna()
            if series.empty:
                continue
            groups = [g[y].values for _, g in series.groupby(c)]
            if len(groups) < 2:
                continue
            stat, p = stats.kruskal(*groups)
            rows.append({"target": y, "feature": c, "test": "kruskal", "stat": stat, "p_value": p})
    out = pd.DataFrame(rows)
    out.to_csv(RES3 / "q3_univariate_tests.csv", index=False)


def compute_vif(df: pd.DataFrame, cols: list[str]):
    x = df[cols].dropna()
    if x.empty:
        return pd.DataFrame(columns=["feature", "vif"])
    x = sm.add_constant(x)
    vifs = []
    for i, col in enumerate(x.columns):
        if col == "const":
            continue
        vifs.append({"feature": col, "vif": variance_inflation_factor(x.values, i)})
    vifs = pd.DataFrame(vifs)
    vifs.to_csv(RES3 / "q3_vif.csv", index=False)
    return vifs


def run_lasso(df: pd.DataFrame, target: str, feature_cols: list[str], suffix: str):
    data = df[[target] + feature_cols].dropna()
    if data.empty:
        return
    X = data[feature_cols].values
    y = data[target].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = LassoCV(cv=5, random_state=42).fit(Xs, y)
    coef = pd.Series(model.coef_, index=feature_cols)
    selected = coef[coef.abs() > 1e-6].sort_values(key=lambda x: x.abs(), ascending=False)
    selected.to_csv(RES3 / f"q3_lasso_selected_{suffix}.csv", header=["coef"])


def build_feature_matrix(panel: pd.DataFrame):
    cont_cols = [
        "celebrity_age_during_season",
        "avg_judge_pct",
        "avg_fan_vote",
        "pro_prev_seasons",
        "pro_prev_wins",
        "pro_prev_avg_place",
        "pro_prev_avg_judge",
        "season",
        "stage",
    ]
    panel["age_sq"] = panel["celebrity_age_during_season"] ** 2
    cont_cols.append("age_sq")

    # keep raw values for plotting
    panel["season_raw"] = panel["season"]
    panel["stage_raw"] = panel["stage"]

    cat_cols = ["industry_group", "region_group", "is_allstar15", "is_returning", "has_partner"]

    panel = standardize(panel, cont_cols)
    return panel, cont_cols, cat_cols


def encode_features(df: pd.DataFrame, cont_cols: list[str], cat_cols: list[str]):
    cat_df = pd.get_dummies(df[cat_cols].astype(str), drop_first=True)
    missing = [c for c in cont_cols if c not in df.columns]
    if missing:
        for c in missing:
            df[c] = 0.0
    X = pd.concat([df[cont_cols], cat_df], axis=1)
    return X.astype(float)


def model_a_ordered_logit(season_level: pd.DataFrame, X: pd.DataFrame):
    data = season_level.drop(columns=X.columns, errors="ignore").join(X, how="inner")
    data = data[["placement"] + list(X.columns)]
    data = data.dropna()
    y = data["placement"]
    X_mat = data[X.columns]
    try:
        model = OrderedModel(y, X_mat, distr="logit")
        res = model.fit(method="bfgs", disp=False)
        (RES3 / "q3_modelA_ordered_logit.txt").write_text(res.summary().as_text(), encoding="utf-8")
    except Exception as e:
        (RES3 / "q3_modelA_ordered_logit.txt").write_text(f"Model failed: {e}", encoding="utf-8")


def model_b_cox(season_level: pd.DataFrame, X: pd.DataFrame):
    data = season_level.drop(columns=X.columns, errors="ignore").join(X, how="inner")
    data = data[["placement", "weeks"] + list(X.columns)]
    data = data.dropna()
    # Cox PH: time-to-elimination (top-3 are right-censored)
    results_col = season_level["results"] if "results" in season_level.columns else None
    if results_col is not None:
        data = data.join(results_col, how="left")
        data["event"] = data["results"].astype(str).str.contains("Eliminated", na=False).astype(int)
    else:
        data["event"] = (data["placement"] > 3).astype(int)
    # reduce features for Cox to avoid singularity
    cox_keep = [
        "celebrity_age_during_season",
        "avg_judge_pct",
        "avg_fan_vote",
        "pro_prev_seasons",
        "industry_group_Sports",
        "industry_group_NonArts",
        "region_group_NonUS",
        "is_returning_True",
        "is_allstar15_True",
        "has_partner_True",
    ]
    cox_cols = [c for c in X.columns if c in cox_keep]
    try:
        ph = PHReg(data["weeks"], data[cox_cols], status=data["event"])
        res = ph.fit()
        (RES3 / "q3_modelB_cox.txt").write_text(res.summary().as_text(), encoding="utf-8")
    except Exception as e:
        (RES3 / "q3_modelB_cox.txt").write_text(f"Model failed: {e}", encoding="utf-8")


def model_c_judge_mixed(panel: pd.DataFrame, X: pd.DataFrame):
    data = panel.drop(columns=X.columns, errors="ignore").join(X, how="inner")
    mixed_keep = [
        "celebrity_age_during_season",
        "industry_group_NonArts",
        "industry_group_Sports",
        "region_group_US",
        "is_returning_True",
        "has_partner_True",
        "pro_prev_seasons",
        "pro_prev_avg_place",
        "stage",
    ]
    mixed_cols = [c for c in X.columns if c in mixed_keep]
    if not mixed_cols:
        mixed_cols = X.columns.tolist()
    needed = ["judge_avg", "contestant_id", "week"] + mixed_cols
    data = data.dropna(subset=needed)
    data = data.reset_index(drop=True)
    # scale judge average (1-10) into (0,1) and use logit transform
    eps = 1e-6
    data["judge_scaled"] = np.clip(data["judge_avg"] / 10.0, eps, 1 - eps)
    data["judge_logit"] = np.log(data["judge_scaled"] / (1 - data["judge_scaled"]))
    fixed_cols = mixed_cols
    formula = "judge_logit ~ " + " + ".join(fixed_cols)
    model = smf.mixedlm(formula, data=data, groups=data["contestant_id"])
    last_err = None
    for method in ["lbfgs", "powell", "cg"]:
        try:
            res = model.fit(reml=False, method=method, maxiter=200, disp=False)
            (RES3 / "q3_modelC_judge_mixed.txt").write_text(res.summary().as_text(), encoding="utf-8")
            return
        except Exception as e:
            last_err = e
            continue
    (RES3 / "q3_modelC_judge_mixed.txt").write_text(f"Model failed: {last_err}", encoding="utf-8")


def model_d_fan_mixed(panel: pd.DataFrame, X: pd.DataFrame):
    data = panel.drop(columns=X.columns, errors="ignore").join(X, how="inner")
    mixed_keep = [
        "celebrity_age_during_season",
        "industry_group_NonArts",
        "industry_group_Sports",
        "region_group_US",
        "is_returning_True",
        "has_partner_True",
        "pro_prev_seasons",
        "pro_prev_avg_place",
        "stage",
    ]
    mixed_cols = [c for c in X.columns if c in mixed_keep]
    if not mixed_cols:
        mixed_cols = X.columns.tolist()
    needed = ["fan_vote_mean", "contestant_id", "week"] + mixed_cols
    data = data.dropna(subset=needed)
    data = data.reset_index(drop=True)
    # logit transform for bounded vote share
    eps = 1e-6
    clipped = np.clip(data["fan_vote_mean"], eps, 1 - eps)
    data["fan_logit"] = np.log(clipped / (1 - clipped))
    fixed_cols = mixed_cols
    formula = "fan_logit ~ " + " + ".join(fixed_cols)
    model = smf.mixedlm(formula, data=data, groups=data["contestant_id"])
    last_err = None
    for method in ["lbfgs", "powell", "cg"]:
        try:
            res = model.fit(reml=False, method=method, maxiter=200, disp=False)
            (RES3 / "q3_modelD_fan_mixed.txt").write_text(res.summary().as_text(), encoding="utf-8")
            return
        except Exception as e:
            last_err = e
            continue
    (RES3 / "q3_modelD_fan_mixed.txt").write_text(f"Model failed: {last_err}", encoding="utf-8")


def model_e_divergence(panel: pd.DataFrame, X: pd.DataFrame):
    data = panel.drop(columns=X.columns, errors="ignore").join(X, how="inner")
    data = data.dropna(subset=["rank_divergence", "contestant_id", "week"])
    data = data.reset_index(drop=True)
    fixed_cols = X.columns.tolist()
    formula = "rank_divergence ~ " + " + ".join(fixed_cols) + " + C(contestant_id) + C(week)"
    try:
        model = smf.ols(formula, data=data)
        res = model.fit()
        (RES3 / "q3_modelE_divergence_panel.txt").write_text(res.summary().as_text(), encoding="utf-8")
    except Exception as e:
        (RES3 / "q3_modelE_divergence_panel.txt").write_text(f"Model failed: {e}", encoding="utf-8")


def main():
    base, panel = build_features()

    panel, cont_cols, cat_cols = build_feature_matrix(panel)
    run_univariate_tests(panel, cont_cols, cat_cols)

    X_panel = encode_features(panel, cont_cols, cat_cols)
    # VIF on continuous + main dummies (avoid huge dummies)
    compute_vif(panel, cont_cols)

    run_lasso(panel, "judge_pct", cont_cols, "judge")
    run_lasso(panel, "fan_vote_mean", cont_cols, "fan")

    # Build contestant-level X for ordered models
    season_level = (
        panel.groupby(["season", "celebrity_name"])
        .first()
        .reset_index()
        .set_index(["season", "celebrity_name"])
    )
    # season-level features exclude stage (week-specific)
    cont_cols_season = [c for c in cont_cols if c != "stage"]
    X_season = encode_features(season_level, cont_cols_season, cat_cols)

    model_a_ordered_logit(season_level, X_season)
    model_b_cox(season_level, X_season)
    model_c_judge_mixed(panel, X_panel)
    model_d_fan_mixed(panel, X_panel)
    model_e_divergence(panel, X_panel)

    # Save processed datasets
    panel.to_csv(RES3 / "q3_week_panel.csv", index=False)
    base.to_csv(RES3 / "q3_contestant_base.csv", index=False)


if __name__ == "__main__":
    main()
