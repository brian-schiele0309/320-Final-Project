"""Checks the merged data. Run after build_dataset.py.  python validate_data.py"""
import pandas as pd

DIR = "."
CAP = {2015: 143.28, 2016: 155.27, 2017: 167.0, 2018: 177.2, 2019: 188.2, 2020: 198.2,
       2021: 182.5, 2022: 208.2, 2023: 224.8, 2024: 255.4, 2025: 279.2}  # $M
POS = ["QB", "RB", "WR", "TE", "OL", "EDGE", "IDL", "LB", "CB", "S", "K", "P", "LS"]

lines = []

def log(text=""):
    print(text)
    lines.append(text)

def tag(ok):
    return "PASS" if ok else "CHECK"

m = pd.read_csv(f"{DIR}/team_season_merged.csv")
players = pd.read_csv(f"{DIR}/otc_player_cap.csv")
wide = pd.read_csv(f"{DIR}/otc_position_cap_team.csv")

log("DATA VALIDATION REPORT")
log("=" * 70)

# 1. structure
log("1. STRUCTURE")
seasons = sorted(m["season"].unique())
expected = 32 * len(seasons)
log(f" rows: {len(m)} (expected {expected}) [{tag(len(m) == expected)}]")
per = m.groupby("season")["team"].nunique()
log(f" teams per season: min {per.min()}, max {per.max()} [{tag((per == 32).all())}]")
dups = int(m.duplicated(["season", "team"]).sum())
log(f" duplicate (season, team) keys: {dups} [{tag(dups == 0)}]")
log(f" seasons covered: {seasons[0]}-{seasons[-1]}")
log()

# 2. match rate
log("2. MATCH RATE")
mapped = players["team"].notna().mean()
log(f" OTC player rows with a team code: {mapped:.1%} of {len(players):,} [{tag(mapped == 1)}]")
stats_keys = set(zip(m["season"], m["team"]))
cap_keys = set(zip(wide["season"], wide["team"]))
rate = len(stats_keys & cap_keys) / len(stats_keys | cap_keys)
log(f" match rate across sources: {rate:.1%} [{tag(rate == 1)}]")
missing = int(m["cap_QB"].isna().sum())
log(f" merged rows missing cap data: {missing} [{tag(missing == 0)}]")
log()

# 3. consistency
log("3. CONSISTENCY")
rec = (m["wins"] + m["losses"] + m["ties"] == m["games"]).mean()
log(f" wins + losses + ties == games: {rec:.1%} of rows [{tag(rec == 1)}]")
cap_cols = [f"cap_{p}" for p in POS if f"cap_{p}" in m.columns]
diff = (m[cap_cols].sum(axis=1) - m["cap_total_tracked"]).abs()
tot = (diff <= 1e-6 * m["cap_total_tracked"].abs()).mean()
log(f" position caps sum to cap_total_tracked: {tot:.1%} of rows [{tag(tot == 1)}]")
t = m.groupby("season")[["wins", "losses"]].sum()
bal = (t["wins"] == t["losses"]).mean()
log(f" league wins == league losses each season: {bal:.1%} of seasons [{tag(bal == 1)}]")
log()

# 4. cap coverage
log("4. CAP COVERAGE (tracked cap dollars / league salary cap)")
share = m["cap_total_tracked"] / 1e6 / m["season"].map(CAP)
for season, r in share.groupby(m["season"]).agg(["min", "median", "max"]).iterrows():
    log(f" {season}: min {r['min']:.2f} median {r['median']:.2f} max {r['max']:.2f}")
log(f" overall median: {share.median():.2f}")
low = share[share < 0.60]
log(f" team-seasons under 60% coverage: {len(low)}")
log()

# 5. baseline: how strongly each feature relates to win %
log("5. BASELINE: CORRELATION WITH WIN %")
g = m["games"]
stats = pd.DataFrame({
    "pass_epa_per_att": m["passing_epa"] / m["attempts"],
    "rush_epa_per_carry": m["rushing_epa"] / m["carries"],
    "sack_rate_allowed": m["sacks_suffered"] / (m["attempts"] + m["sacks_suffered"]),
    "turnovers_pg": (m["passing_interceptions"] + m["fumbles_lost_total"]) / g,
    "takeaways_pg": (m["def_interceptions"] + m["fumble_recovery_opp"]) / g,
    "sacks_pg": m["def_sacks"] / g,
})
spend = pd.DataFrame({f"share_{p}": m[f"cap_{p}"] / m["cap_total_tracked"] for p in POS if p != "LS"})

for name, X in [("On-field stats (nflverse)", stats), ("Spending shares (Over The Cap)", spend)]:
    c = X.corrwith(m["win_pct"]).sort_values()
    log(f" {name}")
    for feat, val in c.items():
        log(f"   {feat:<22}{val:>7.2f}")
log()

with open("validation_report.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("saved validation_report.txt")
