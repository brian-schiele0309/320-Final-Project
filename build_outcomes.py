"""Playoff and Super Bowl results for each team-season -> team_season_outcomes.csv"""
import pandas as pd

START = 2015
END = 2025
GAMES = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"
FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}  # team codes
ROUNDS = {"WC": 1, "DIV": 2, "CON": 3, "SB": 4}
NAMES = {0: "No playoffs", 1: "Wild Card", 2: "Divisional", 3: "Conference", 4: "Super Bowl"}

g = pd.read_csv(GAMES)
g = g[g["season"].between(START, END) & g["home_score"].notna()]
g = g.replace({"home_team": FIX, "away_team": FIX})

# one row per team per game
cols = ["season", "game_type", "team", "pf", "pa"]
home = g[["season", "game_type", "home_team", "home_score", "away_score"]].set_axis(cols, axis=1)
away = g[["season", "game_type", "away_team", "away_score", "home_score"]].set_axis(cols, axis=1)
games = pd.concat([home, away])
games["win"] = (games["pf"] > games["pa"]).astype(int)

teams = games[games["game_type"] == "REG"][["season", "team"]].drop_duplicates()

po = games[games["game_type"] != "REG"].copy()
po["round"] = po["game_type"].map(ROUNDS)
po["sb_win"] = ((po["game_type"] == "SB") & (po["win"] == 1)).astype(int)
po = po.groupby(["season", "team"]).agg(
    playoff_games=("win", "size"),
    playoff_wins=("win", "sum"),
    furthest_round_num=("round", "max"),
    won_super_bowl=("sb_win", "max"),
).reset_index()

out = teams.merge(po, on=["season", "team"], how="left").fillna(0)
for c in ["playoff_games", "playoff_wins", "furthest_round_num", "won_super_bowl"]:
    out[c] = out[c].astype(int)
out["made_playoffs"] = (out["playoff_games"] > 0).astype(int)
out["made_super_bowl"] = (out["furthest_round_num"] == 4).astype(int)
out["furthest_round"] = out["furthest_round_num"].map(NAMES)

out = out[["season", "team", "made_playoffs", "playoff_games", "playoff_wins", "furthest_round",
           "furthest_round_num", "made_super_bowl", "won_super_bowl"]]
out = out.sort_values(["season", "team"])
out.to_csv("team_season_outcomes.csv", index=False)

print(f"wrote team_season_outcomes.csv: {len(out)} rows")
print("Super Bowl winners:", out[out["won_super_bowl"] == 1].set_index("season")["team"].to_dict())
