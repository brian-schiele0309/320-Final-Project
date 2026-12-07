# Run after build_dataset.py. The latest output is saved in validation_report.txt.
"""
Validate the integrated team-season dataset and compare single-source baselines
against the integrated data.

Reads the files build_dataset.py produces. Changes nothing; prints a report and
saves the same text to validation_report.txt.

Checks
  1. Structure      32 teams x every season, no duplicate or missing keys
  2. Match rate     OTC team names -> team codes, and cap rows <-> stats rows
  3. Consistency    wins + losses + ties == games; cap columns sum to the tracked total
  4. Cap coverage   tracked cap dollars as a share of that season's league salary cap
  5. Cross-check    (optional) nflverse yards vs a Pro Football Reference Team Offense export
  6. Baseline       predict win % from one source alone vs both sources together

Usage:
    python validate_data.py
    python validate_data.py --data-dir data
    python validate_data.py --pfr pfr_team_offense_2025.csv --pfr-season 2025
"""
import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# League base salary cap per club, in $M
SALARY_CAP_M = {2015: 143.28, 2016: 155.27, 2017: 167.0, 2018: 177.2, 2019: 188.2, 2020: 198.2,
                2021: 182.5, 2022: 208.2, 2023: 224.8, 2024: 255.4, 2025: 279.2}

POS = ["QB", "RB", "WR", "TE", "OL", "EDGE", "IDL", "LB", "CB", "S", "K", "P", "LS"]

# Pro Football Reference full name -> team code used in this project
PFR_TEAM = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Oakland Raiders": "LV",
    "Los Angeles Chargers": "LAC", "San Diego Chargers": "LAC", "Los Angeles Rams": "LA",
    "St. Louis Rams": "LA", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS", "Washington Football Team": "WAS",
    "Washington Redskins": "WAS",
}

LINES = []


def say(text=""):
    print(text)
    LINES.append(str(text))


def flag(ok):
    return "PASS" if ok else "CHECK"


def find(data_dir, name):
    for p in (Path(data_dir) / name, Path("data") / name, Path(name)):
        if p.exists():
            return p
    raise SystemExit(f"Could not find {name}. Run build_dataset.py first or pass --data-dir.")


# ---------------------------------------------------------------------------
def check_structure(m):
    say("1. STRUCTURE")
    seasons = sorted(m["season"].unique())
    expect = 32 * len(seasons)
    say(f"   rows: {len(m)} (expect {expect} = 32 teams x {len(seasons)} seasons)  [{flag(len(m) == expect)}]")
    per = m.groupby("season")["team"].nunique()
    say(f"   teams per season: min {per.min()}, max {per.max()}  [{flag(per.min() == 32 and per.max() == 32)}]")
    dups = int(m.duplicated(["season", "team"]).sum())
    say(f"   duplicate (season, team) keys: {dups}  [{flag(dups == 0)}]")
    say(f"   seasons covered: {seasons[0]}-{seasons[-1]}")
    say()


def check_match(m, players, wide):
    say("2. MATCH RATE")
    mapped = players["team"].notna().mean()
    say(f"   OTC player rows with a mapped team code: {mapped:.1%} of {len(players):,}  [{flag(mapped == 1)}]")
    stats_keys = set(map(tuple, m[["season", "team"]].values))
    cap_keys = set(map(tuple, wide[["season", "team"]].values))
    both = stats_keys & cap_keys
    say(f"   team-seasons in stats source: {len(stats_keys)}, in cap source: {len(cap_keys)}, in both: {len(both)}")
    rate = len(both) / len(stats_keys | cap_keys)
    say(f"   match rate across sources: {rate:.1%}  [{flag(rate == 1)}]")
    only_stats, only_cap = sorted(stats_keys - cap_keys), sorted(cap_keys - stats_keys)
    if only_stats:
        say(f"   in stats but not cap: {only_stats[:10]}")
    if only_cap:
        say(f"   in cap but not stats: {only_cap[:10]}")
    missing = int(m["cap_QB"].isna().sum())
    say(f"   merged rows missing cap data: {missing}  [{flag(missing == 0)}]")
    say()


def check_consistency(m):
    say("3. INTERNAL CONSISTENCY")
    rec = (m["wins"] + m["losses"] + m["ties"] == m["games"]).mean()
    say(f"   wins + losses + ties == games: {rec:.1%} of rows  [{flag(rec == 1)}]")
    cols = [f"cap_{p}" for p in POS if f"cap_{p}" in m.columns]
    tot = np.isclose(m[cols].sum(axis=1), m["cap_total_tracked"], rtol=1e-6).mean()
    say(f"   position cap columns sum to cap_total_tracked: {tot:.1%} of rows  [{flag(tot == 1)}]")
    wl = m.groupby("season").apply(lambda d: d["wins"].sum() == d["losses"].sum(), include_groups=False).mean()
    say(f"   league wins == league losses within each season: {wl:.1%} of seasons  [{flag(wl == 1)}]")
    say()


def check_coverage(m):
    say("4. CAP COVERAGE (tracked cap dollars / league salary cap)")
    share = m["cap_total_tracked"] / 1e6 / m["season"].map(SALARY_CAP_M)
    t = share.groupby(m["season"]).agg(["min", "median", "max"]).round(2)
    for season, r in t.iterrows():
        say(f"   {season}: min {r['min']:.2f}   median {r['median']:.2f}   max {r['max']:.2f}")
    say(f"   overall median: {share.median():.2f}")
    low = m.loc[share < 0.60, ["season", "team"]].assign(share=share[share < 0.60].round(2))
    say(f"   team-seasons under 60% coverage: {len(low)}")
    for _, r in low.iterrows():
        say(f"      {r['season']} {r['team']}: {r['share']:.2f}")
    say("   Note: the remainder is likely dead money and players not listed on the OTC position pages,")
    say("   so position totals understate true cap spending. Shares of the tracked total are safer than raw dollars.")
    say()


def check_pfr(m, pfr_path, season):
    say(f"5. CROSS-CHECK AGAINST PRO FOOTBALL REFERENCE ({season} Team Offense export)")
    raw = pd.read_csv(pfr_path, header=None, skiprows=2)   # skip the group row and the header row
    pfr = raw[raw[0].notna()].copy()                       # drop Avg Team / League Total / Avg Tm/G
    pfr = pd.DataFrame({"team_name": pfr[1], "pfr_pass": pfr[12].astype(float), "pfr_rush": pfr[18].astype(float)})
    pfr["team"] = pfr["team_name"].map(PFR_TEAM)
    mapped = pfr["team"].notna().mean()
    say(f"   PFR team names mapped to team codes: {mapped:.1%} of {len(pfr)}  [{flag(mapped == 1)}]")
    ours = m[m["season"] == season][["team", "passing_yards", "sack_yards_lost", "rushing_yards"]].copy()
    # PFR lists net passing yards (sack yardage removed); nflverse stores sack yards separately
    ours["net_pass"] = ours["passing_yards"] - ours["sack_yards_lost"].abs()
    j = pfr.merge(ours, on="team", how="inner")
    rush_ok, pass_ok = (j["pfr_rush"] == j["rushing_yards"]), (j["pfr_pass"] == j["net_pass"])
    say(f"   rushing yards identical: {int(rush_ok.sum())} of {len(j)} teams")
    say(f"   net passing yards identical: {int(pass_ok.sum())} of {len(j)} teams")
    for _, r in j[~(rush_ok & pass_ok)].iterrows():
        say(f"      {r['team']}: pass PFR {r['pfr_pass']:.0f} vs ours {r['net_pass']:.0f}, "
            f"rush PFR {r['pfr_rush']:.0f} vs ours {r['rushing_yards']:.0f}")
    say()


def cv_r2(X, y, groups):
    """Out-of-sample R^2, holding out whole seasons at a time."""
    model = make_pipeline(StandardScaler(), LinearRegression())
    preds = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(5, len(set(groups)))).split(X, y, groups):
        preds[te] = model.fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
    return 1 - ((y - preds) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def baseline(m):
    say("6. SINGLE-SOURCE BASELINE VS INTEGRATED DATA (predicting regular-season win %)")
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
    # cap share by position group; drop LS so the shares are not perfectly collinear
    spend = pd.DataFrame({f"share_{p}": m[f"cap_{p}"] / m["cap_total_tracked"] for p in POS if p != "LS"})
    y, groups = m["win_pct"], m["season"]
    rows = [
        ("Spending only (Over The Cap)", spend),
        ("On-field stats only (nflverse)", stats),
        ("Integrated (both sources)", pd.concat([stats, spend], axis=1)),
    ]
    say(f"   {'features':<34}{'n features':>12}{'cross-validated R^2':>22}")
    for name, X in rows:
        say(f"   {name:<34}{X.shape[1]:>12}{cv_r2(X, y, groups):>22.3f}")
    say("   Cross-validation holds out whole seasons. A negative R^2 means worse than guessing the average.")
    say("   Note: the spending-vs-wins question can only be asked at all once the sources are joined,")
    say("   because spending and results live in different sources.")
    say()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".", help="folder holding the CSVs from build_dataset.py")
    ap.add_argument("--pfr", default=None, help="optional Pro Football Reference Team Offense CSV export")
    ap.add_argument("--pfr-season", type=int, default=2025)
    a = ap.parse_args()

    m = pd.read_csv(find(a.data_dir, "team_season_merged.csv"))
    players = pd.read_csv(find(a.data_dir, "otc_player_cap.csv"))
    wide = pd.read_csv(find(a.data_dir, "otc_position_cap_team.csv"))

    say("DATA VALIDATION REPORT")
    say("=" * 70)
    check_structure(m)
    check_match(m, players, wide)
    check_consistency(m)
    check_coverage(m)
    if a.pfr:
        check_pfr(m, a.pfr, a.pfr_season)
    else:
        say("5. CROSS-CHECK AGAINST PRO FOOTBALL REFERENCE: skipped (pass --pfr <file> to run)")
        say()
    baseline(m)

    Path("validation_report.txt").write_text("\n".join(LINES) + "\n")
    print("saved validation_report.txt")


if __name__ == "__main__":
    main()
