import time
import pandas as pd

START = 2015
END = 2025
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


def get_otc_table(position, year):
    cache = f"cache_{position}_{year}.csv"  # saved so reruns skip the website
    try:
        return pd.read_csv(cache)
    except FileNotFoundError:
        pass
    url = f"https://overthecap.com/position/{position}/{year}"
    for attempt in range(4):
        try:
            table = pd.read_html(url, storage_options=HEADERS)[0]
            table.to_csv(cache, index=False)
            time.sleep(1.5)
            return table
        except ValueError:  # page has no table
            return None
        except Exception:
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}")


def money(cap_number):
    if pd.isna(cap_number):
        return 0.0
    s = str(cap_number).strip()
    neg = s.startswith("(") or s.startswith("-")
    num = "".join(c for c in s if c.isdigit() or c == ".")  # keep digits and dot
    value = float(num) if num else 0.0
    return -value if neg else value


def scrape_otc(years):
    rows = []
    for y in years:
        for position, group in POSITION_GROUP_MAP.items():
            t = get_otc_table(position, y)
            if t is None:
                print(f"  no table: {position} {y}")
                continue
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


def pivot_positions(players):
    wide = (players.groupby(["season", "team", "pos_group"])["cap_number"].sum()
            .unstack("pos_group", fill_value=0.0))
    wide.columns = [f"cap_{c}" for c in wide.columns]
    wide["cap_total_tracked"] = wide.sum(axis=1)
    return wide.reset_index()


def load_nflverse(years):
    stats = []
    for y in years:
        url = f"https://github.com/nflverse/nflverse-data/releases/download/stats_team/stats_team_reg_{y}.csv"
        stats.append(pd.read_csv(url))
    stats = pd.concat(stats, ignore_index=True)
    stats["team"] = stats["team"].replace(NFLVERSE_HISTORICAL_TEAMS)

    g = pd.read_csv("https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv")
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


years = list(range(START, END + 1))

players = scrape_otc(years)
players.to_csv("otc_player_cap.csv", index=False)
wide = pivot_positions(players)
wide.to_csv("otc_position_cap_team.csv", index=False)

stats, rec = load_nflverse(years)
merged = (stats.merge(rec, on=["season", "team"], how="left")
               .merge(wide, on=["season", "team"], how="left"))
merged.to_csv("team_season_merged.csv", index=False)
