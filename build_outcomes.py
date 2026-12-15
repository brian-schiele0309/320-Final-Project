"""Build playoff and Super Bowl outcomes for each team-season.

Uses the nflverse games.csv (same one build_dataset.py reads) and writes
team_season_outcomes.csv, which merges onto team_season_merged.csv on (season, team).

    python build_outcomes.py
    python build_outcomes.py --start 2015 --end 2025 --games path/to/games.csv
"""
import argparse

import pandas as pd

GAMES_URL = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"

# old team codes -> current ones (same fix as build_dataset.py)
TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}

ROUND_NUM = {"WC": 1, "DIV": 2, "CON": 3, "SB": 4}
ROUND_NAME = {0: "No playoffs", 1: "Wild Card", 2: "Divisional", 3: "Conference", 4: "Super Bowl"}

OUTPUT_COLS = [
    "season", "team", "made_playoffs", "playoff_games", "playoff_wins",
    "furthest_round", "furthest_round_num", "made_super_bowl", "won_super_bowl",
]


def load_team_games(path, start, end):
    """Return one row per team per game, with points for and against."""
    games = pd.read_csv(path)
    games = games[games["season"].between(start, end) & games["home_score"].notna()].copy()
    for col in ["home_team", "away_team"]:
        games[col] = games[col].replace(TEAM_FIX)

    cols = ["season", "game_type", "team", "pf", "pa"]
    home = games[["season", "game_type", "home_team", "home_score", "away_score"]].set_axis(cols, axis=1)
    away = games[["season", "game_type", "away_team", "away_score", "home_score"]].set_axis(cols, axis=1)

    # stack home and away so every game counts for both teams
    team_games = pd.concat([home, away], ignore_index=True)
    team_games["win"] = (team_games["pf"] > team_games["pa"]).astype(int)
    return team_games


def build_outcomes(team_games):
    teams = team_games.loc[team_games["game_type"] == "REG", ["season", "team"]].drop_duplicates()

    # anything that is not a regular season game
    playoffs = team_games[team_games["game_type"] != "REG"].copy()
    playoffs["round_num"] = playoffs["game_type"].map(ROUND_NUM)
    playoffs["won_sb"] = ((playoffs["game_type"] == "SB") & (playoffs["win"] == 1)).astype(int)

    summary = playoffs.groupby(["season", "team"]).agg(
        playoff_games=("win", "size"),
        playoff_wins=("win", "sum"),
        furthest_round_num=("round_num", "max"),
        won_super_bowl=("won_sb", "max"),
    ).reset_index()

    # teams that missed the playoffs get zeros
    out = teams.merge(summary, on=["season", "team"], how="left")
    int_cols = ["playoff_games", "playoff_wins", "furthest_round_num", "won_super_bowl"]
    out[int_cols] = out[int_cols].fillna(0).astype(int)

    # flags
    out["made_playoffs"] = (out["playoff_games"] > 0).astype(int)
    out["made_super_bowl"] = (out["furthest_round_num"] == 4).astype(int)
    out["furthest_round"] = out["furthest_round_num"].map(ROUND_NAME)

    return out[OUTPUT_COLS].sort_values(["season", "team"]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=2015)
    parser.add_argument("--end", type=int, default=2025)
    parser.add_argument("--games", default=GAMES_URL, help="path or URL to nflverse games.csv")
    parser.add_argument("--out", default="team_season_outcomes.csv")
    args = parser.parse_args()

    team_games = load_team_games(args.games, args.start, args.end)
    outcomes = build_outcomes(team_games)
    outcomes.to_csv(args.out, index=False)

    n_seasons = outcomes["season"].nunique()
    print(f"wrote {args.out}: {len(outcomes)} rows (expected {32 * n_seasons})")
    print("playoff teams per season:", outcomes.groupby("season")["made_playoffs"].sum().to_dict())
    print("Super Bowl winners:", outcomes[outcomes["won_super_bowl"] == 1].set_index("season")["team"].to_dict())


if __name__ == "__main__":
    main()
