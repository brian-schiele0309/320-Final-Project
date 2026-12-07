# Output merges onto team_season_merged.csv on (season, team).
"""
Build playoff and Super Bowl outcomes for each team-season.

Source: nflverse schedules (same games.csv that build_dataset.py already uses).
Output: team_season_outcomes.csv, one row per team-season, keyed on (season, team)
        so it can be merged straight onto team_season_merged.csv.

Usage:
    python build_outcomes.py                    # 2015-2025
    python build_outcomes.py --start 2015 --end 2025 --games path/to/games.csv
"""
import argparse

import pandas as pd

GAMES_URL = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"
# same historical-code fix as build_dataset.py, so team codes line up
NFLVERSE_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}
ROUND_ORDER = {"WC": 1, "DIV": 2, "CON": 3, "SB": 4}
ROUND_NAME = {0: "No playoffs", 1: "Wild Card", 2: "Divisional", 3: "Conference", 4: "Super Bowl"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2015)
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--games", default=GAMES_URL, help="path or URL to nflverse games.csv")
    ap.add_argument("--out", default="team_season_outcomes.csv")
    a = ap.parse_args()

    g = pd.read_csv(a.games)
    g = g[g["season"].between(a.start, a.end) & g["home_score"].notna()].copy()
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(NFLVERSE_FIX)

    # one row per team per game
    home = g[["season", "game_type", "home_team", "home_score", "away_score"]].set_axis(
        ["season", "game_type", "team", "pf", "pa"], axis=1)
    away = g[["season", "game_type", "away_team", "away_score", "home_score"]].set_axis(
        ["season", "game_type", "team", "pf", "pa"], axis=1)
    tg = pd.concat([home, away], ignore_index=True)
    tg["win"] = (tg["pf"] > tg["pa"]).astype(int)

    teams = tg[tg["game_type"] == "REG"][["season", "team"]].drop_duplicates()
    po = tg[tg["game_type"] != "REG"].copy()
    po["round_num"] = po["game_type"].map(ROUND_ORDER)

    agg = po.groupby(["season", "team"]).agg(
        playoff_games=("win", "size"),
        playoff_wins=("win", "sum"),
        furthest_round_num=("round_num", "max"),
    ).reset_index()
    sb = po[po["game_type"] == "SB"]
    agg = agg.merge(sb[["season", "team", "win"]].rename(columns={"win": "won_super_bowl"}),
                    on=["season", "team"], how="left")

    out = teams.merge(agg, on=["season", "team"], how="left")
    for c in ("playoff_games", "playoff_wins", "furthest_round_num", "won_super_bowl"):
        out[c] = out[c].fillna(0).astype(int)
    out["made_playoffs"] = (out["playoff_games"] > 0).astype(int)
    out["made_super_bowl"] = (out["furthest_round_num"] == 4).astype(int)
    out["furthest_round"] = out["furthest_round_num"].map(ROUND_NAME)
    out = out[["season", "team", "made_playoffs", "playoff_games", "playoff_wins",
               "furthest_round", "furthest_round_num", "made_super_bowl", "won_super_bowl"]]
    out = out.sort_values(["season", "team"]).reset_index(drop=True)
    out.to_csv(a.out, index=False)

    n_seasons = out["season"].nunique()
    print(f"wrote {a.out}: {len(out)} rows (expect {32 * n_seasons})")
    print("playoff teams per season:", out.groupby("season")["made_playoffs"].sum().to_dict())
    print("Super Bowl winners:", out[out["won_super_bowl"] == 1].set_index("season")["team"].to_dict())


if __name__ == "__main__":
    main()
