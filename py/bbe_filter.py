"""
Shared BBE qualification helper.

Per-season filter: a batter qualifies in season S iff their BBE count in
season S meets `BBE_PER_TEAM_GAME * max(team-games played that season)`,
restricted to regular-season games (game_type == 'R').

BBE definition: any pitch row with launch_speed, bb_type, or type == 'X'.

The output is deterministic given statcast_raw.parquet, so training scripts
recompute it at train time and save the resulting per-season qualified set
into the model bundle for inference.

Usage:
    from bbe_filter import compute_bbe_qualified
    qualified_seasons, games_per_season = compute_bbe_qualified(STATCAST_PATH)
    # qualified_seasons: {season_int: set[batter_id_int]}
    # games_per_season: {season_int: max_team_games_int}
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

BBE_PER_TEAM_GAME = 2.1


def compute_bbe_qualified(statcast_path: Path) -> tuple[dict[int, set[int]], dict[int, int]]:
    sc = pd.read_parquet(
        statcast_path,
        columns=[
            "game_pk", "game_date", "game_type", "batter",
            "home_team", "away_team", "launch_speed", "bb_type", "type",
        ],
    )
    sc["game_date"] = pd.to_datetime(sc["game_date"])
    sc = sc[sc["game_type"] == "R"].copy()
    sc["season"] = sc["game_date"].dt.year
    sc["is_bbe"] = (
        sc["launch_speed"].notna() | sc["bb_type"].notna() | (sc["type"] == "X")
    )

    home = sc[["game_pk", "season", "home_team"]].drop_duplicates().rename(
        columns={"home_team": "team"}
    )
    away = sc[["game_pk", "season", "away_team"]].drop_duplicates().rename(
        columns={"away_team": "team"}
    )
    team_games = (
        pd.concat([home, away], ignore_index=True)
        .groupby(["season", "team"])["game_pk"]
        .nunique()
    )
    games_per_season = {int(s): int(g) for s, g in team_games.groupby("season").max().items()}

    bbe = sc[sc["is_bbe"]].groupby(["batter", "season"]).size().rename("bbe").reset_index()
    bbe["threshold"] = bbe["season"].map(
        lambda s: BBE_PER_TEAM_GAME * games_per_season[int(s)]
    )
    bbe["qualified"] = bbe["bbe"] >= bbe["threshold"]

    qualified: dict[int, set[int]] = {}
    for season, group in bbe[bbe["qualified"]].groupby("season"):
        qualified[int(season)] = set(int(b) for b in group["batter"].unique())
    return qualified, games_per_season
