import argparse
import io
import re
import time
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).parent / "data"
CACHE = DATA / "html_cache"
HEADERS = {"User-Agent": "Mozilla/5.0 (class project; polite scraper)"}

POSITION_GROUP_MAP = {
    "quarterback": "QB",
    "running-back": "RB",
    "fullback": "RB",
    "wide-receiver": "WR",
    "tight-end": "TE",
    "left-tackle": "OL",
    "left-guard": "OL",
    "center": "OL",
    "right-guard": "OL",
    "right-tackle": "OL",
    "interior-defensive-line": "IDL",
    "edge-rusher": "EDGE",
    "linebacker": "LB",
    "safety": "S",
    "cornerback": "CB",
    "kicker": "K",
    "punter": "P",
    "long-snapper": "LS",
}
TEAM_MAP = {
    "Cardinals": "ARI", "Falcons": "ATL", "Ravens": "BAL", "Bills": "BUF",
    "Panthers": "CAR", "Bears": "CHI", "Bengals": "CIN", "Browns": "CLE",
    "Cowboys": "DAL", "Broncos": "DEN", "Lions": "DET", "Packers": "GB",
    "Texans": "HOU", "Colts": "IND", "Jaguars": "JAX", "Chiefs": "KC",
    "Raiders": "LV", "Chargers": "LAC", "Rams": "LA", "Dolphins": "MIA",
    "Vikings": "MIN", "Patriots": "NE", "Saints": "NO", "Giants": "NYG",
    "Jets": "NYJ", "Eagles": "PHI", "Steelers": "PIT", "49ers": "SF",
    "Seahawks": "SEA", "Buccaneers": "TB", "Titans": "TEN",
    "Commanders": "WAS", "Redskins": "WAS", "Football Team": "WAS",
}

NFLVERSE_HISTORICAL_TEAMS = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}


def fetch(url: str, cache_name: str) -> str:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / cache_name
    if f.exists() == True:
        return f.read_text(errors="ignore")
    for attempt in range(4):
        r = requests.get(url, headers=HEADERS, timeout=30)
        if r.status_code == 200:
            f.write_text(r.text)
            time.sleep(1.5)
            return r.text
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url} ({r.status_code})")


def money(cap_number) -> float:
    if pd.isna(cap_number):
        return 0.0
    s = str(cap_number).strip()
    neg = s.startswith("(") or s.startswith("-")
    num = re.sub(r"[^\d.]", "", s)
    numerical_value = float(num) if num else 0.0
    return -numerical_value if neg else numerical_value


def scrape_otc(years) -> pd.DataFrame:
    rows = []
    for y in years:
        for position, group in POSITION_GROUP_MAP.items():
            html = fetch(f"https://overthecap.com/position/{position}/{y}", f"{position}_{y}.html")
            try:
                tables = pd.read_html(io.StringIO(html))
            except ValueError:
                print(f"  no table: {position} {y}")
                continue
            t = tables[0]
            if "Cap Number" not in t.columns:
                print(f"  missing columns for {position} {y}: {list(t.columns)}")
                continue
            t = t[["Player", "Team", "Cap Number"]].copy()
            t["cap_number"] = t["Cap Number"].map(money)
            t["season"], t["position"], t["pos_group"] = y, position, group
            rows.append(t.drop(columns="Cap Number"))
        print(f"OTC {y} done")
    df = pd.concat(rows, ignore_index=True)
    df["team"] = df["Team"].map(TEAM_MAP)
    bad = df[df["team"].isna()]["Team"].unique()
    if len(bad):
        print("WARNING unmapped OTC team names (dropped):", bad)
    return df.dropna(subset=["team"])


def pivot_positions(players: pd.DataFrame) -> pd.DataFrame:
    wide = (players.groupby(["season", "team", "pos_group"])["cap_number"].sum()
            .unstack("pos_group", fill_value=0.0))
    wide.columns = [f"cap_{c}" for c in wide.columns]
    wide["cap_total_tracked"] = wide.sum(axis=1)
    return wide.reset_index()


def load_nflverse(years) -> pd.DataFrame:
    stats = []
    for y in years:
        url = f"https://github.com/nflverse/nflverse-data/releases/download/stats_team/stats_team_reg_{y}.csv"
        stats.append(pd.read_csv(io.StringIO(fetch(url, f"stats_team_reg_{y}.csv"))))
    stats = pd.concat(stats, ignore_index=True)
    stats["team"] = stats["team"].replace(NFLVERSE_HISTORICAL_TEAMS)

    g = pd.read_csv(io.StringIO(fetch(
        "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv", "games.csv")))
    g = g[(g["game_type"] == "REG") & g["season"].isin(years) & g["home_score"].notna()]
    home = g[["season", "home_team", "home_score", "away_score"]].set_axis(
        ["season", "team", "pf", "pa"], axis=1)
    away = g[["season", "away_team", "away_score", "home_score"]].set_axis(
        ["season", "team", "pf", "pa"], axis=1)
    tg = pd.concat([home, away])
    tg["team"] = tg["team"].replace(NFLVERSE_HISTORICAL_TEAMS)
    tg["win"] = (tg.pf > tg.pa).astype(int)
    tg["loss"] = (tg.pf < tg.pa).astype(int)
    tg["tie"] = (tg.pf == tg.pa).astype(int)
    rec = tg.groupby(["season", "team"]).agg(
        wins=("win", "sum"), losses=("loss", "sum"), ties=("tie", "sum"),
        points_for=("pf", "sum"), points_against=("pa", "sum")).reset_index()
    rec["win_pct"] = (rec.wins + 0.5 * rec.ties) / (rec.wins + rec.losses + rec.ties)
    rec["point_diff"] = rec.points_for - rec.points_against
    return stats, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2015)
    ap.add_argument("--end", type=int, default=2025)
    a = ap.parse_args()
    years = list(range(a.start, a.end + 1))
    DATA.mkdir(exist_ok=True)

    players = scrape_otc(years)
    players.to_csv(DATA / "otc_player_cap.csv", index=False)
    wide = pivot_positions(players)
    wide.to_csv(DATA / "otc_position_cap_team.csv", index=False)

    stats, rec = load_nflverse(years)
    merged = (stats.merge(rec, on=["season", "team"], how="left")
                   .merge(wide, on=["season", "team"], how="left"))
    merged.to_csv(DATA / "team_season_merged.csv", index=False)

if __name__ == "__main__":
    main()