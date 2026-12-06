"""
What were good teams best at?

Pipeline
  1. Define "good" teams (top quartile of point differential per game, within each season)
  2. Build rate metrics (per attempt / carry / game) so 16- and 17-game seasons compare fairly
  3. Z-score every metric within its season, sign-flipped so higher = better
  4. Compare good vs. rest, correlate with point diff, and fit a standardized regression
  5. Print the results (nothing is written to disk)

Usage:
    python good_team_analysis.py team_season_merged.csv
"""
import sys

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
GOOD_QUANTILE = 0.75      # top 25% by point diff/game within each season = "good"

# metric name -> (category, higher_is_better)
METRIC_META = {
    # Passing offense
    "pass_epa_per_att":    ("Passing offense", True),
    "pass_ypa":            ("Passing offense", True),
    "cpoe":                ("Passing offense", True),
    "air_yards_per_att":   ("Passing offense", True),
    "sack_rate_allowed":   ("Pass protection", False),
    "int_rate":            ("Ball security",   False),
    # Rushing offense
    "rush_epa_per_carry":  ("Rushing offense", True),
    "rush_ypc":            ("Rushing offense", True),
    "rush_fd_rate":        ("Rushing offense", True),
    # Ball security / takeaways
    "turnovers_pg":        ("Ball security",   False),
    "takeaways_pg":        ("Takeaways",       True),
    # Defense (counting-stat based; no opponent EPA in this file)
    "sacks_pg":            ("Pass rush",       True),
    "qb_hits_pg":          ("Pass rush",       True),
    "pass_defended_pg":    ("Pass defense",    True),
    "tfl_pg":              ("Run defense",     True),
    # Special teams
    "fg_pct":              ("Special teams",   True),
    "punt_net_avg":        ("Special teams",   True),
    "punt_ret_avg":        ("Special teams",   True),
    "kick_ret_avg":        ("Special teams",   True),
    # Discipline
    "penalties_pg":        ("Discipline",      False),
    "penalty_yds_pg":      ("Discipline",      False),
}

# Compact set for the regression (avoids stuffing in highly overlapping metrics)
REGRESSION_METRICS = [
    "pass_epa_per_att", "rush_epa_per_carry", "sack_rate_allowed", "turnovers_pg",
    "takeaways_pg", "sacks_pg", "pass_defended_pg", "tfl_pg",
    "fg_pct", "punt_net_avg", "penalties_pg",
]


# ----------------------------------------------------------------------------
# 1. BUILD METRICS
# ----------------------------------------------------------------------------
def safe_div(a, b):
    return a / b.replace(0, np.nan)


def build_metrics(df: pd.DataFrame) -> pd.DataFrame:
    g = df["games"]
    m = pd.DataFrame({"season": df["season"], "team": df["team"]})

    m["pass_epa_per_att"] = safe_div(df["passing_epa"], df["attempts"])
    m["pass_ypa"] = safe_div(df["passing_yards"], df["attempts"])
    m["cpoe"] = df["passing_cpoe"]
    m["air_yards_per_att"] = safe_div(df["passing_air_yards"], df["attempts"])
    m["sack_rate_allowed"] = safe_div(df["sacks_suffered"], df["attempts"] + df["sacks_suffered"])
    m["int_rate"] = safe_div(df["passing_interceptions"], df["attempts"])

    m["rush_epa_per_carry"] = safe_div(df["rushing_epa"], df["carries"])
    m["rush_ypc"] = safe_div(df["rushing_yards"], df["carries"])
    m["rush_fd_rate"] = safe_div(df["rushing_first_downs"], df["carries"])

    m["turnovers_pg"] = (df["passing_interceptions"] + df["fumbles_lost_total"]) / g
    m["takeaways_pg"] = (df["def_interceptions"] + df["fumble_recovery_opp"]) / g

    m["sacks_pg"] = df["def_sacks"] / g
    m["qb_hits_pg"] = df["def_qb_hits"] / g
    m["pass_defended_pg"] = df["def_pass_defended"] / g
    m["tfl_pg"] = df["def_tackles_for_loss"] / g

    m["fg_pct"] = df["fg_pct"]
    m["punt_net_avg"] = safe_div(df["pt_net_yards"], df["pt_att"])
    m["punt_ret_avg"] = safe_div(df["punt_return_yards"], df["punt_returns"])
    m["kick_ret_avg"] = safe_div(df["kickoff_return_yards"], df["kickoff_returns"])

    m["penalties_pg"] = df["penalties"] / g
    m["penalty_yds_pg"] = df["penalty_yards"] / g

    # Outcome columns (kept out of the metric set so we don't "explain" success with itself)
    m["point_diff_pg"] = df["point_diff"] / g
    m["points_for_pg"] = df["points_for"] / g
    m["points_against_pg"] = df["points_against"] / g
    m["win_pct"] = df["win_pct"]
    return m


# ----------------------------------------------------------------------------
# 2. STANDARDIZE WITHIN SEASON
# ----------------------------------------------------------------------------
def within_season_z(m: pd.DataFrame, cols) -> pd.DataFrame:
    """Z-score each column within its season; flip sign where lower is better."""
    z = m[["season", "team"]].copy()
    for c in cols:
        grp = m.groupby("season")[c]
        zc = (m[c] - grp.transform("mean")) / grp.transform("std")
        z[c] = zc if METRIC_META[c][1] else -zc
    return z


# ----------------------------------------------------------------------------
# 3. ANALYSIS
# ----------------------------------------------------------------------------
def flag_good(m: pd.DataFrame, q: float) -> pd.Series:
    cutoff = m.groupby("season")["point_diff_pg"].transform(lambda s: s.quantile(q))
    return m["point_diff_pg"] >= cutoff


def compare_groups(z: pd.DataFrame, good: pd.Series, cols) -> pd.DataFrame:
    rows = []
    for c in cols:
        a, b = z.loc[good, c].dropna(), z.loc[~good, c].dropna()
        pooled_sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        rows.append({
            "metric": c,
            "category": METRIC_META[c][0],
            "good_mean_z": a.mean(),
            "rest_mean_z": b.mean(),
            "gap": a.mean() - b.mean(),
            "cohens_d": (a.mean() - b.mean()) / pooled_sd if pooled_sd else np.nan,
        })
    return pd.DataFrame(rows).sort_values("gap", ascending=False).reset_index(drop=True)


def correlations(z: pd.DataFrame, m: pd.DataFrame, cols) -> pd.Series:
    # outcome z-scored within season too
    grp = m.groupby("season")["point_diff_pg"]
    y = (m["point_diff_pg"] - grp.transform("mean")) / grp.transform("std")
    return z[cols].apply(lambda s: s.corr(y)).sort_values(ascending=False)


def standardized_regression(z: pd.DataFrame, m: pd.DataFrame, cols) -> pd.DataFrame:
    """OLS of within-season z(point diff) on within-season z(metrics). Returns betas + R^2."""
    grp = m.groupby("season")["point_diff_pg"]
    y = ((m["point_diff_pg"] - grp.transform("mean")) / grp.transform("std")).to_numpy()
    X = z[cols].to_numpy()
    ok = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    X, y = X[ok], y[ok]
    Xd = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)

    resid = y - Xd @ beta
    n, k = Xd.shape
    sigma2 = resid @ resid / (n - k)
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(Xd.T @ Xd)))
    r2 = 1 - resid.var() / y.var()

    out = pd.DataFrame({"metric": cols, "beta": beta[1:], "se": se[1:]})
    out["t"] = out["beta"] / out["se"]
    out = out.sort_values("beta", ascending=False).reset_index(drop=True)
    out.attrs["r2"] = r2
    return out


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main(csv_path: str):
    df = pd.read_csv(csv_path)
    m = build_metrics(df)
    cols = list(METRIC_META)

    z = within_season_z(m, cols)
    good = flag_good(m, GOOD_QUANTILE)
    print(f"{good.sum()} 'good' team-seasons out of {len(m)} "
          f"(top {int((1 - GOOD_QUANTILE) * 100)}% by point diff/game within season)\n")

    comp = compare_groups(z, good, cols)
    corr = correlations(z, m, cols)
    comp["corr_with_point_diff"] = comp["metric"].map(corr)
    reg = standardized_regression(z, m, REGRESSION_METRICS)

    pd.set_option("display.width", 200)
    print("=== Good vs. rest (sorted by gap) ===")
    print(comp.round(2).to_string(index=False))
    print(f"\n=== Standardized regression (R^2 = {reg.attrs['r2']:.2f}) ===")
    print(reg.round(3).to_string(index=False))

    print("\n=== Category summary (avg gap) ===")
    print(comp.groupby("category")["gap"].mean().sort_values(ascending=False).round(2).to_string())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python good_team_analysis.py team_season_merged.csv")
    main(sys.argv[1])
