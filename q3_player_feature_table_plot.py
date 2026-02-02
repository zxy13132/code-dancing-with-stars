import math
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RES3 = ROOT / "res3"
FIG_DIR = RES3 / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def draw_bar_table(
    df: pd.DataFrame,
    out_path: Path,
    headers: list[str],
    text_cols: list[str],
    star_map: dict[tuple[int, str], str] | None = None,
):
    cols = [c for c in df.columns if c != "feature_label"]
    coef_cols = [c for c in cols if c.endswith("_coef")]
    p_cols = [c for c in cols if c.endswith("_p")]
    imp_cols = [c for c in cols if c == "importance"]

    # column widths (feature wider)
    col_widths = [3.2]
    for c in cols:
        if c in text_cols:
            col_widths.append(1.6)
        else:
            col_widths.append(1.4)

    n_rows = len(df)
    n_cols = len(cols) + 1
    total_w = sum(col_widths)
    total_h = n_rows + 1

    fig_w = max(10, total_w * 0.9)
    fig_h = max(2.8, total_h * 0.35)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_axis_off()

    # ranges for bars
    coef_max = {c: (df[c].abs().max() if df[c].abs().max() > 0 else 1.0) for c in coef_cols}
    imp_max = {c: (df[c].max() if df[c].max() > 0 else 1.0) for c in imp_cols}

    # x positions
    x_edges = [0]
    for w in col_widths:
        x_edges.append(x_edges[-1] + w)

    # header row
    headers = headers
    for j, h in enumerate(headers):
        x0 = x_edges[j]
        w = col_widths[j]
        ax.add_patch(
            plt.Rectangle((x0, n_rows), w, 1, fill=True, color="#f2f2f2", lw=1.0, ec="#bdbdbd")
        )
        ax.text(x0 + 0.05, n_rows + 0.5, h, va="center", ha="left", fontsize=9, weight="bold")

    # rows
    for i in range(n_rows):
        y = n_rows - 1 - i
        # row stripe
        if i % 2 == 1:
            ax.add_patch(plt.Rectangle((0, y), total_w, 1, color="#fafafa", lw=0))

        # feature column
        ax.add_patch(plt.Rectangle((x_edges[0], y), col_widths[0], 1, fill=False, lw=0.8, ec="#d0d0d0"))
        ax.text(x_edges[0] + 0.05, y + 0.5, str(df.loc[i, "feature_label"]), va="center", ha="left", fontsize=8)

        # numeric columns
        for j, c in enumerate(cols, start=1):
            x0 = x_edges[j]
            w = col_widths[j]
            ax.add_patch(plt.Rectangle((x0, y), w, 1, fill=False, lw=0.8, ec="#d0d0d0"))
            val = df.loc[i, c]
            if c in text_cols:
                text = "" if pd.isna(val) else str(val)
            else:
                text = "" if pd.isna(val) else f"{val:.3f}"
                if star_map is not None:
                    key = (i, c)
                    if key in star_map:
                        text = f"{text}{star_map[key]}"

            # bars
            if c in text_cols:
                pass
            elif c in coef_cols:
                vmax = coef_max[c]
                frac = abs(val) / vmax if vmax else 0.0
                frac = min(frac, 1.0)
                center = x0 + w * 0.5
                bar_w = (w * 0.45) * frac
                if val >= 0:
                    bar_x = center
                    color = "#4C78A8"
                else:
                    bar_x = center - bar_w
                    color = "#E45756"
                # center line
                ax.add_line(plt.Line2D([center, center], [y + 0.15, y + 0.85], color="#bdbdbd", lw=0.8))
                ax.add_patch(plt.Rectangle((bar_x, y + 0.18), bar_w, 0.64, color=color, alpha=0.4, lw=0))
            elif c in p_cols:
                frac = 1.0 - float(val) if pd.notna(val) else 0.0
                frac = max(0.0, min(frac, 1.0))
                bar_w = (w * 0.9) * frac
                ax.add_patch(plt.Rectangle((x0 + 0.05, y + 0.18), bar_w, 0.64, color="#54A24B", alpha=0.25, lw=0))
            elif c in imp_cols:
                vmax = imp_max[c]
                frac = float(val) / vmax if vmax else 0.0
                frac = max(0.0, min(frac, 1.0))
                bar_w = (w * 0.9) * frac
                ax.add_patch(plt.Rectangle((x0 + 0.05, y + 0.18), bar_w, 0.64, color="#F58518", alpha=0.25, lw=0))

            ax.text(x0 + 0.05, y + 0.5, text, va="center", ha="left", fontsize=8)

    ax.set_xlim(0, total_w)
    if star_map:
        ax.set_ylim(-0.4, n_rows + 1)
        ax.text(
            0,
            -0.25,
            "* p<0.05, ** p<0.01, *** p<0.001",
            fontsize=8,
            color="#666",
            ha="left",
            va="center",
        )
    else:
        ax.set_ylim(0, n_rows + 1)
    plt.tight_layout()
    if out_path.exists():
        out_path.unlink()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    df = pd.read_csv(RES3 / "q3_player_feature_effects.csv")
    feature_map = {
        "celebrity_age_during_season": "Age (years)",
        "industry_group_NonArts": "Industry: Non-arts",
        "industry_group_Sports": "Industry: Sports",
        "region_group_US": "Region: US",
        "is_returning_True": "Returning celebrity",
        "has_partner_True": "Has partner",
        "pro_prev_seasons": "Pro partner seasons",
        "pro_prev_wins": "Pro partner wins",
        "pro_prev_avg_place": "Pro partner avg place",
        "pro_prev_avg_judge": "Pro partner avg judge",
    }
    df["feature_label"] = df["feature"].map(feature_map).fillna(df["feature"])

    def dominant(row):
        vals = {
            "Judge": abs(row.get("judge_coef", 0.0)),
            "Fan": abs(row.get("fan_coef", 0.0)),
            "Div": abs(row.get("div_coef", 0.0)),
        }
        return max(vals, key=vals.get)

    df["dominant"] = df.apply(dominant, axis=1)

    # significance stars by p-value
    def p_to_star(p: float) -> str:
        if pd.isna(p):
            return ""
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return ""

    star_map: dict[tuple[int, str], str] = {}
    for i, row in df.iterrows():
        star_map[(i, "judge_coef")] = p_to_star(row.get("judge_p", np.nan))
        star_map[(i, "fan_coef")] = p_to_star(row.get("fan_p", np.nan))
        star_map[(i, "div_coef")] = p_to_star(row.get("div_p", np.nan))

    display_cols = [
        "feature_label",
        "judge_coef",
        "fan_coef",
        "div_coef",
        "importance",
        "dominant",
    ]
    df = df[display_cols]

    headers = [
        "Feature",
        "Judge coef",
        "Fan coef",
        "Div coef",
        "Importance",
        "Dominant",
    ]

    out = FIG_DIR / "q3_player_feature_effects_bartable.png"
    draw_bar_table(df, out, headers=headers, text_cols=["dominant"], star_map=star_map)
    print("Saved", out)


if __name__ == "__main__":
    main()
