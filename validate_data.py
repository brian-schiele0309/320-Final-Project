"""Checks the merged data and runs a win % baseline. Run after build_dataset.py.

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

CAP = {2015: 143.28, 2016: 155.27, 2017: 167.0, 2018: 177.2, 2019: 188.2, 2020: 198.2,
       2021: 182.5, 2022: 208.2, 2023: 224.8, 2024: 255.4, 2025: 279.2}  # $M
POS = ["QB", "RB", "WR", "TE", "OL", "EDGE", "IDL", "LB", "CB", "S", "K", "P", "LS"]
PFR_TEAM = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Oakland Raiders": "LV",
    "Los Angeles Chargers": "LAC", "San Diego Chargers": "LAC", "Los Angeles Rams": "LA",
    "St. Louis Rams": "LA", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
    "Washington Football Team": "WAS", "Washington Redskins": "WAS",
}

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=".")
ap.add_argument("--pfr")
ap.add_argument("--pfr-season", type=int, default=2025)
args = ap.parse_args()

lines = []


def log(text=""):
    print(text)
    lines.append(text)


def tag(ok):
    return "PASS" if ok else "CHECK"


def load(name):
    for p in (Path(args.data_dir) / name, Path("data") / name, Path(name)):
        if p.exists():
            return pd.read_csv(p)
    raise SystemExit(f"Could not find {name}. Run build_dataset.py first or pass --data-dir.")


m = load("team_season_merged.csv")
players = load("otc_player_cap.csv")
wide = load("otc_position_cap_team.csv")

log("DATA VALIDATION REPORT")
log("=" * 70)

# 1. structure
log("1. STRUCTURE")
seasons = sorted(m["season"].unique())
expected = 32 * len(seasons)
log(f"  rows: {len(m)} (expected {expected}) [{tag(len(m) == expected)}]")
per = m.groupby("season")["team"].nunique()
log(f"  teams per season: min {per.min()}, max {per.max()} [{tag((per == 32).all())}]")
dups = int(m.duplicated(["season", "team"]).sum())
log(f"  duplicate (season, team) keys: {dups} [{tag(dups == 0)}]")
log(f"  seasons covered: {seasons[0]}-{seasons[-1]}")
log()

# 2. match rate
log("2. MATCH RATE")
mapped = players["team"].notna().mean()
log(f"  OTC player rows with a team code: {mapped:.1%} of {len(players):,} [{tag(mapped == 1)}]")
stats_keys = set(zip(m["season"], m["team"]))
cap_keys = set(zip(wide["season"], wide["team"]))
rate = len(stats_keys & cap_keys) / len(stats_keys | cap_keys)
log(f"  match rate across sources: {rate:.1%} [{tag(rate == 1)}]")
if stats_keys - cap_keys:
    log(f"  in stats but not cap: {sorted(stats_keys - cap_keys)[:10]}")
if cap_keys - stats_keys:
    log(f"  in cap but not stats: {sorted(cap_keys - stats_keys)[:10]}")
missing = int(m["cap_QB"].isna().sum())
log(f"  merged rows missing cap data: {missing} [{tag(missing == 0)}]")
log()

# 3. consistency
log("3. CONSISTENCY")
rec = (m["wins"] + m["losses"] + m["ties"] == m["games"]).mean()
log(f"  wins + losses + ties == games: {rec:.1%} of rows [{tag(rec == 1)}]")
cap_cols = [f"cap_{p}" for p in POS if f"cap_{p}" in m.columns]
tot = np.isclose(m[cap_cols].sum(axis=1), m["cap_total_tracked"], rtol=1e-6).mean()
log(f"  position caps sum to cap_total_tracked: {tot:.1%} of rows [{tag(tot == 1)}]")
t = m.groupby("season")[["wins", "losses"]].sum()
bal = (t["wins"] == t["losses"]).mean()
log(f"  league wins == league losses each season: {bal:.1%} of seasons [{tag(bal == 1)}]")
log()

# 4. cap coverage
log("4. CAP COVERAGE (tracked cap dollars / league salary cap)")
share = m["cap_total_tracked"] / 1e6 / m["season"].map(CAP)
for season, r in share.groupby(m["season"]).agg(["min", "median", "max"]).iterrows():
    log(f"  {season}: min {r['min']:.2f}  median {r['median']:.2f}  max {r['max']:.2f}")
log(f"  overall median: {share.median():.2f}")
low = share[share < 0.60]
log(f"  team-seasons under 60% coverage: {len(low)}")
for i, v in low.items():
    log(f"    {m.loc[i, 'season']} {m.loc[i, 'team']}: {v:.2f}")
log("  The gap is probably dead money and players not listed on the OTC position pages,")
log("  so use shares of the tracked total instead of raw dollars.")
log()

# 5. PFR cross-check
if args.pfr:
    log(f"5. PRO FOOTBALL REFERENCE CROSS-CHECK ({args.pfr_season} Team Offense)")
    raw = pd.read_csv(args.pfr, header=None, skiprows=2)
    raw = raw[raw[0].notna()]
    pfr = pd.DataFrame({"team": raw[1].map(PFR_TEAM), "pfr_pass": raw[12].astype(float),
                        "pfr_rush": raw[18].astype(float)})
    log(f"  PFR team names mapped: {pfr['team'].notna().mean():.1%} of {len(pfr)}")
    ours = m[m["season"] == args.pfr_season].copy()
    ours["net_pass"] = ours["passing_yards"] - ours["sack_yards_lost"].abs()  # net passing
    j = pfr.merge(ours, on="team")
    rush_ok = j["pfr_rush"] == j["rushing_yards"]
    pass_ok = j["pfr_pass"] == j["net_pass"]
    log(f"  rushing yards match: {int(rush_ok.sum())} of {len(j)} teams")
    log(f"  net passing yards match: {int(pass_ok.sum())} of {len(j)} teams")
    for _, r in j[~(rush_ok & pass_ok)].iterrows():
        log(f"    {r['team']}: pass PFR {r['pfr_pass']:.0f} vs ours {r['net_pass']:.0f}, "
            f"rush PFR {r['pfr_rush']:.0f} vs ours {r['rushing_yards']:.0f}")
else:
    log("5. PRO FOOTBALL REFERENCE CROSS-CHECK: skipped (pass --pfr <file> to run)")
log()

# 6. baseline
log("6. BASELINE: SINGLE SOURCE VS BOTH (predicting regular-season win %)")
g = m["games"]
stats = pd.DataFrame({
    "pass_epa_per_att": m["passing_epa"] / m["attempts"],
    "rush_epa_per_carry": m["rushing_epa"] / m["carries"],
    "sack_rate_allowed": m["sacks_suffered"] / (m["attempts"] + m["sacks_suffered"]),
    "turnovers_pg": (m["passing_interceptions"] + m["fumbles_lost_total"]) / g,
    "takeaways_pg": (m["def_interceptions"] + m["fumble_recovery_opp"]) / g,
    "sacks_pg": m["def_sacks"] / g,
    "pass_defended_pg": m["def_pass_defended"] / g,
    "tfl_pg": m["def_tackles_for_loss"] / g,
})
spend = pd.DataFrame({f"share_{p}": m[f"cap_{p}"] / m["cap_total_tracked"] for p in POS if p != "LS"})
y = m["win_pct"]


def cv_r2(X):
    model = make_pipeline(StandardScaler(), LinearRegression())
    preds = np.zeros(len(y))
    for train, test in GroupKFold(n_splits=min(5, m["season"].nunique())).split(X, y, m["season"]):
        preds[test] = model.fit(X.iloc[train], y.iloc[train]).predict(X.iloc[test])
    return 1 - ((y - preds) ** 2).sum() / ((y - y.mean()) ** 2).sum()


log(f"  {'features':<34}{'n features':>12}{'CV R^2':>10}")
for name, X in [("Spending only (Over The Cap)", spend), ("On-field stats only (nflverse)", stats),
                ("Both sources", pd.concat([stats, spend], axis=1))]:
    log(f"  {name:<34}{X.shape[1]:>12}{cv_r2(X):>10.3f}")
log("  Whole seasons are held out in cross-validation. A negative R^2 is worse than just guessing the mean.")
log("  Spending vs. wins can only be tested after the sources are joined.")
log()

Path("validation_report.txt").write_text("\n".join(lines) + "\n")
print("saved validation_report.txt")
