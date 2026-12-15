"""Check the merged team-season data and run a simple win % baseline.

Run after build_dataset.py. Prints a report and saves it to validation_report.txt.

    python validate_data.py
    python validate_data.py --data-dir data
    python validate_data.py --pfr pfr_team_offense_2025.csv --pfr-season 2025
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# league salary cap per team, in $M
SALARY_CAP_M = {
    2015: 143.28,
    2016: 155.27,
    2017: 167.0,
    2018: 177.2,
    2019: 188.2,
    2020: 198.2,
    2021: 182.5,
    2022: 208.2,
    2023: 224.8,
    2024: 255.4,
    2025: 279.2,
}

POSITIONS = ["QB", "RB", "WR", "TE", "OL", "EDGE", "IDL", "LB", "CB", "S", "K", "P", "LS"]

# PFR team name -> the team code we use (old names map to current teams)
PFR_TEAM = {
    "Arizona Cardinals": "ARI",
    "Atlanta Falcons": "ATL",
    "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR",
    "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN",
    "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN",
    "Detroit Lions": "DET",
    "Green Bay Packers": "GB",
    "Houston Texans": "HOU",
    "Indianapolis Colts": "IND",
    "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC",
    "Las Vegas Raiders": "LV",
    "Oakland Raiders": "LV",
    "Los Angeles Chargers": "LAC",
    "San Diego Chargers": "LAC",
    "Los Angeles Rams": "LA",
    "St. Louis Rams": "LA",
    "Miami Dolphins": "MIA",
    "Minnesota Vikings": "MIN",
    "New England Patriots": "NE",
    "New Orleans Saints": "NO",
    "New York Giants": "NYG",
    "New York Jets": "NYJ",
    "Philadelphia Eagles": "PHI",
    "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF",
    "Seattle Seahawks": "SEA",
    "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN",
    "Washington Commanders": "WAS",
    "Washington Football Team": "WAS",
    "Washington Redskins": "WAS",
}

# column positions in the PFR Team Offense export
PFR_NAME_COL = 1
PFR_PASS_YDS_COL = 12
PFR_RUSH_YDS_COL = 18

# everything gets saved here too so it ends up in the txt file
report = []


def log(text=""):
    print(text)
    report.append(text)


def status(ok):
    return "PASS" if ok else "CHECK"


def find_file(data_dir, name):
    for path in (Path(data_dir) / name, Path("data") / name, Path(name)):
        if path.exists():
            return path
    raise SystemExit(f"Could not find {name}. Run build_dataset.py first or pass --data-dir.")


def check_structure(merged):
    log("1. STRUCTURE")
    seasons = sorted(merged["season"].unique())
    expected = 32 * len(seasons)  # should be 32 teams every year
    log(f"  rows: {len(merged)} (expected {expected} = 32 teams x {len(seasons)} seasons) "
        f"[{status(len(merged) == expected)}]")

    teams_per_season = merged.groupby("season")["team"].nunique()
    all_32 = (teams_per_season == 32).all()
    log(f"  teams per season: min {teams_per_season.min()}, max {teams_per_season.max()} [{status(all_32)}]")

    dups = int(merged.duplicated(["season", "team"]).sum())
    log(f"  duplicate (season, team) keys: {dups} [{status(dups == 0)}]")
    log(f"  seasons covered: {seasons[0]}-{seasons[-1]}")
    log()


def check_match(merged, players, wide):
    log("2. MATCH RATE")
    mapped = players["team"].notna().mean()
    log(f"  OTC player rows with a team code: {mapped:.1%} of {len(players):,} [{status(mapped == 1)}]")

    # compare which team-seasons show up in each source
    stats_keys = set(zip(merged["season"], merged["team"]))
    cap_keys = set(zip(wide["season"], wide["team"]))
    both = stats_keys & cap_keys
    log(f"  team-seasons in stats: {len(stats_keys)}, in cap data: {len(cap_keys)}, in both: {len(both)}")

    rate = len(both) / len(stats_keys | cap_keys)
    log(f"  match rate across sources: {rate:.1%} [{status(rate == 1)}]")

    only_stats = sorted(stats_keys - cap_keys)
    only_cap = sorted(cap_keys - stats_keys)
    if only_stats:
        log(f"  in stats but not cap: {only_stats[:10]}")
    if only_cap:
        log(f"  in cap but not stats: {only_cap[:10]}")

    missing = int(merged["cap_QB"].isna().sum())
    log(f"  merged rows missing cap data: {missing} [{status(missing == 0)}]")
    log()


def check_consistency(merged):
    log("3. CONSISTENCY")
    record_ok = (merged["wins"] + merged["losses"] + merged["ties"] == merged["games"]).mean()
    log(f"  wins + losses + ties == games: {record_ok:.1%} of rows [{status(record_ok == 1)}]")

    # position columns should add up to the total
    cap_cols = [f"cap_{p}" for p in POSITIONS if f"cap_{p}" in merged.columns]
    sums_ok = np.isclose(merged[cap_cols].sum(axis=1), merged["cap_total_tracked"], rtol=1e-6).mean()
    log(f"  position caps sum to cap_total_tracked: {sums_ok:.1%} of rows [{status(sums_ok == 1)}]")

    season_totals = merged.groupby("season")[["wins", "losses"]].sum()
    balanced = (season_totals["wins"] == season_totals["losses"]).mean()
    log(f"  league wins == league losses each season: {balanced:.1%} of seasons [{status(balanced == 1)}]")
    log()


def check_coverage(merged):
    log("4. CAP COVERAGE (tracked cap dollars / league salary cap)")
    # rough check, not every cap dollar is in the position data
    share = merged["cap_total_tracked"] / 1e6 / merged["season"].map(SALARY_CAP_M)

    by_season = share.groupby(merged["season"]).agg(["min", "median", "max"])
    for season, row in by_season.iterrows():
        log(f"  {season}: min {row['min']:.2f}  median {row['median']:.2f}  max {row['max']:.2f}")
    log(f"  overall median: {share.median():.2f}")

    low = share[share < 0.60]
    log(f"  team-seasons under 60% coverage: {len(low)}")
    for i, value in low.items():
        log(f"    {merged.loc[i, 'season']} {merged.loc[i, 'team']}: {value:.2f}")

    log("  The gap is probably dead money and players not listed on the OTC position pages,")
    log("  so use shares of the tracked total instead of raw dollars.")
    log()


def check_pfr(merged, pfr_path, season):
    log(f"5. PRO FOOTBALL REFERENCE CROSS-CHECK ({season} Team Offense)")
    raw = pd.read_csv(pfr_path, header=None, skiprows=2)  # skip the group row and header row
    raw = raw[raw[0].notna()]  # drops the Avg Team / League Total rows

    pfr = pd.DataFrame({
        "team_name": raw[PFR_NAME_COL],
        "pfr_pass": raw[PFR_PASS_YDS_COL].astype(float),
        "pfr_rush": raw[PFR_RUSH_YDS_COL].astype(float),
    })
    pfr["team"] = pfr["team_name"].map(PFR_TEAM)
    mapped = pfr["team"].notna().mean()
    log(f"  PFR team names mapped: {mapped:.1%} of {len(pfr)} [{status(mapped == 1)}]")

    ours = merged.loc[merged["season"] == season,
                      ["team", "passing_yards", "sack_yards_lost", "rushing_yards"]].copy()
    # PFR uses net passing yards, nflverse keeps sack yards separate
    ours["net_pass"] = ours["passing_yards"] - ours["sack_yards_lost"].abs()

    joined = pfr.merge(ours, on="team", how="inner")
    rush_match = joined["pfr_rush"] == joined["rushing_yards"]
    pass_match = joined["pfr_pass"] == joined["net_pass"]
    log(f"  rushing yards match: {int(rush_match.sum())} of {len(joined)} teams")
    log(f"  net passing yards match: {int(pass_match.sum())} of {len(joined)} teams")

    for _, row in joined[~(rush_match & pass_match)].iterrows():
        log(f"    {row['team']}: pass PFR {row['pfr_pass']:.0f} vs ours {row['net_pass']:.0f}, "
            f"rush PFR {row['pfr_rush']:.0f} vs ours {row['rushing_yards']:.0f}")
    log()


def cv_r2(X, y, groups):
    """R^2 from cross-validation, holding out one group of seasons at a time."""
    model = make_pipeline(StandardScaler(), LinearRegression())
    preds = np.zeros(len(y))
    splitter = GroupKFold(n_splits=min(5, groups.nunique()))
    for train, test in splitter.split(X, y, groups):
        model.fit(X.iloc[train], y.iloc[train])
        preds[test] = model.predict(X.iloc[test])
    ss_res = ((y - preds) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot


def run_baseline(merged):
    log("6. BASELINE: SINGLE SOURCE VS BOTH (predicting regular-season win %)")
    games = merged["games"]

    # per game / per play so teams are comparable
    stats = pd.DataFrame({
        "pass_epa_per_att": merged["passing_epa"] / merged["attempts"],
        "rush_epa_per_carry": merged["rushing_epa"] / merged["carries"],
        "sack_rate_allowed": merged["sacks_suffered"] / (merged["attempts"] + merged["sacks_suffered"]),
        "turnovers_pg": (merged["passing_interceptions"] + merged["fumbles_lost_total"]) / games,
        "takeaways_pg": (merged["def_interceptions"] + merged["fumble_recovery_opp"]) / games,
        "sacks_pg": merged["def_sacks"] / games,
        "pass_defended_pg": merged["def_pass_defended"] / games,
        "tfl_pg": merged["def_tackles_for_loss"] / games,
    })

    # cap share by position; leave out LS so the shares aren't perfectly collinear
    spend = pd.DataFrame({
        f"share_{p}": merged[f"cap_{p}"] / merged["cap_total_tracked"]
        for p in POSITIONS if p != "LS"
    })

    # target is win pct
    y = merged["win_pct"]
    groups = merged["season"]
    feature_sets = [
        ("Spending only (Over The Cap)", spend),
        ("On-field stats only (nflverse)", stats),
        ("Both sources", pd.concat([stats, spend], axis=1)),
    ]

    log(f"  {'features':<34}{'n features':>12}{'CV R^2':>10}")
    for name, X in feature_sets:
        log(f"  {name:<34}{X.shape[1]:>12}{cv_r2(X, y, groups):>10.3f}")
    log("  Whole seasons are held out in cross-validation. A negative R^2 is worse than just guessing the mean.")
    log("  Spending vs. wins can only be tested after the sources are joined.")
    log()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=".", help="folder with the CSVs from build_dataset.py")
    parser.add_argument("--pfr", help="optional PFR Team Offense CSV export")
    parser.add_argument("--pfr-season", type=int, default=2025)
    args = parser.parse_args()

    merged = pd.read_csv(find_file(args.data_dir, "team_season_merged.csv"))
    players = pd.read_csv(find_file(args.data_dir, "otc_player_cap.csv"))
    wide = pd.read_csv(find_file(args.data_dir, "otc_position_cap_team.csv"))

    log("DATA VALIDATION REPORT")
    log("=" * 70)
    check_structure(merged)
    check_match(merged, players, wide)
    check_consistency(merged)
    check_coverage(merged)
    if args.pfr:
        check_pfr(merged, args.pfr, args.pfr_season)
    else:
        log("5. PRO FOOTBALL REFERENCE CROSS-CHECK: skipped (pass --pfr <file> to run)")
        log()
    run_baseline(merged)

    Path("validation_report.txt").write_text("\n".join(report) + "\n")
    print("saved validation_report.txt")


if __name__ == "__main__":
    main()
