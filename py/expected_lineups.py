#!/usr/bin/env python3
"""
expected_lineups.py — Synthesize today's "expected" batter lineups from
recent platoon-matched history, for early-morning predictions before
official lineups post.

Approach
--------
The MLB schedule API exposes probable pitchers + handedness several
hours before official lineups appear. For each game, this module:

  1. Looks up each probable pitcher's throwing hand (`R` / `L`) from the
     historical training frame `data/mlb_ts.parquet`. New pitchers fall
     back to a live MLB API player lookup.

  2. For each batting team, queries `mlb_ts.parquet` for the team's most
     recent prior game where they faced a same-handed starter, takes the
     1–9 lineup from that game, and assumes the manager will repeat it.

  3. Builds (pa_records, meta_records) in the same shape that
     `src.scrapers.fetch_game_today()` returns from real boxscores, so
     downstream merges in `run_pipeline.run_predict_step()` can run
     unchanged against the synthesized data.

Caveats
-------
- Same-handed-pitcher matching is a proxy for actual platoon usage; it
  won't capture day-to-day rest, injuries, or matchups. Expected to be
  ~85-90% accurate vs final lineups (manager reuse rate).
- Cold-start pitchers with zero history default to RHP for the platoon
  lookup. The fallback MLB API call resolves their actual hand.
- For new batters with no `mlb_ts` history, `bat_side` falls back to the
  MLB API roster endpoint.

This module is imported by `predict_hits.py --expected` and the new
`run_pipeline.build_expected_predict_frame()` helper. Not run directly.
"""

from __future__ import annotations

import datetime as _dt
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import pandas as pd
import statsapi

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ── MLB schedule API ─────────────────────────────────────────────────


def fetch_today_probables(date_str: str | None = None) -> list[dict]:
    """Return one dict per game with probable starters + game context.

    Each dict contains: game_id, game_date, home_team_id, away_team_id,
    home_starter_id, away_starter_id, venue, day_night,
    series_game_number, games_in_series, status.
    """
    if date_str is None:
        date_str = _dt.date.today().strftime("%Y-%m-%d")

    r = statsapi.get("schedule", {
        "sportId": 1, "date": date_str,
        "hydrate": "probablePitcher,team,venue",
    })
    games = []
    for d in r.get("dates", []):
        for g in d.get("games", []):
            home_pp = g["teams"]["home"].get("probablePitcher") or {}
            away_pp = g["teams"]["away"].get("probablePitcher") or {}
            games.append({
                "game_id": g["gamePk"],
                "game_date": date_str,
                "home_team_id": g["teams"]["home"]["team"]["id"],
                "away_team_id": g["teams"]["away"]["team"]["id"],
                "home_starter_id": home_pp.get("id"),
                "away_starter_id": away_pp.get("id"),
                "home_starter_name": home_pp.get("fullName", ""),
                "away_starter_name": away_pp.get("fullName", ""),
                "venue": (g.get("venue") or {}).get("name"),
                "day_night": g.get("dayNight"),
                "series_game_number": g.get("seriesGameNumber"),
                "games_in_series": g.get("gamesInSeries"),
                "status": g["status"]["detailedState"],
            })
    return games


# ── Hand / side lookups ──────────────────────────────────────────────


@lru_cache(maxsize=2048)
def _player_hand_via_api(player_id: int, kind: str) -> str | None:
    """Fallback to MLB API for players not in mlb_ts history.
    `kind` is 'pitchHand' for pitchers or 'batSide' for batters."""
    try:
        r = statsapi.get("person", {"personId": player_id})
        people = r.get("people", [])
        if not people:
            return None
        return people[0].get(kind, {}).get("code")
    except Exception:
        return None


def lookup_pitcher_hand(pitcher_id: int, mlb_ts: pd.DataFrame) -> str:
    """Derive pitcher hand from mlb_ts; fall back to MLB API. Default 'R'."""
    rows = mlb_ts[mlb_ts.pitcher_id == pitcher_id]
    if not rows.empty:
        # bat_vs_hand format: "R_R" — second char is pitcher hand
        bvh = rows.iloc[0].get("bat_vs_hand")
        if isinstance(bvh, str) and len(bvh) >= 3:
            return bvh[2]
    api_hand = _player_hand_via_api(int(pitcher_id), "pitchHand")
    return api_hand or "R"


def lookup_bat_side(batter_id: int, mlb_ts: pd.DataFrame) -> str:
    """Derive bat side from mlb_ts; fall back to MLB API. Default 'R'."""
    rows = mlb_ts[mlb_ts.batter_id == batter_id]
    if not rows.empty:
        bvh = rows.iloc[0].get("bat_vs_hand")
        if isinstance(bvh, str) and len(bvh) >= 1:
            return bvh[0]
    api_side = _player_hand_via_api(int(batter_id), "batSide")
    return api_side or "R"


# ── Lineup retrieval ─────────────────────────────────────────────────


def _team_position_players(team_id: int, roster: dict) -> set[int]:
    """All non-pitcher player IDs currently assigned to `team_id`."""
    tid_str = str(team_id)
    return {
        int(pid) for pid, info in roster.items()
        if str(info.get("team_id", "")) == tid_str
        and info.get("position") != "P"
    }


def expected_lineup_for_team(
    team_id: int,
    opposing_pitcher_hand: str,
    mlb_ts: pd.DataFrame,
    roster: dict,
) -> list[dict] | None:
    """Return the team's most recent lineup vs a same-handed starter.

    Result is a list of 9 dicts with `batter_id`, `lineup`, `bat_side`.
    Returns None if no history matches the team + hand combination — caller
    can decide to skip this team or fall back further.

    Implementation note: identifies a specific (game_date, pitcher_id) pair
    matching the hand filter, then pulls all 9 lineup rows from THAT game.
    Filtering on `bat_vs_hand` directly would lose slots 6-9 in
    doubleheaders where the team faced opposite-handed pitchers in the
    two games — `bat_vs_hand` is per-batter and reflects the matchup that
    aggregated into the row, not the team's lineup composition.
    """
    team_batters = _team_position_players(team_id, roster)
    if not team_batters:
        return None

    same_hand_match = mlb_ts["bat_vs_hand"].astype(str).str.endswith(
        f"_{opposing_pitcher_hand}"
    )
    in_team = mlb_ts["batter_id"].isin(team_batters)
    has_lineup = mlb_ts["lineup"].between(1, 9)
    same_hand_games = mlb_ts[same_hand_match & in_team & has_lineup]

    # Find the most recent (game_date, pitcher_id) the team played against.
    # Sorting (date, pitcher_id) keeps doubleheader pairings distinct.
    if same_hand_games.empty:
        # Cold-start fallback — use most recent game regardless of hand.
        same_hand_games = mlb_ts[in_team & has_lineup]
        if same_hand_games.empty:
            return None

    # Walk back through (date, pitcher_id) pairings, most-recent-first, until
    # we find one with all 9 lineup slots filled. Skips short-outing starts
    # (where the starter was pulled before facing all 9 batters) and games
    # with data gaps.
    pairings = (
        same_hand_games[["game_date", "pitcher_id"]]
        .drop_duplicates()
        .sort_values(["game_date", "pitcher_id"], ascending=False)
    )
    for _, p in pairings.iterrows():
        last_game = mlb_ts[
            in_team
            & (mlb_ts["game_date"] == p["game_date"])
            & (mlb_ts["pitcher_id"] == p["pitcher_id"])
            & has_lineup
        ].sort_values("lineup").drop_duplicates(subset=["lineup"], keep="last")
        if len(last_game) == 9:
            return [
                {
                    "batter_id": int(r["batter_id"]),
                    "lineup": int(r["lineup"]),
                    "bat_side": str(r["bat_vs_hand"])[0],
                }
                for _, r in last_game.iterrows()
            ]
    return None


# ── Synthesize fetch_game_today-shaped records ───────────────────────


# League-average batter / pitcher strike-zone defaults match the values
# shipped in `src.scrapers.shift_batter_stats()` (3.4 / 1.6).
_DEFAULT_SZ_TOP = 3.4
_DEFAULT_SZ_BOT = 1.6


def _pitcher_sz(pitcher_id: int, mlb_ts: pd.DataFrame) -> tuple[float, float]:
    rows = mlb_ts[mlb_ts.pitcher_id == pitcher_id]
    if rows.empty:
        return _DEFAULT_SZ_TOP, _DEFAULT_SZ_BOT
    # mlb_ts has only pitcher_strikeZoneBottom (Top was dropped at parquet build);
    # rebuild Top from the bottom + ~1.7 average gap, or just default.
    szb = rows.iloc[0].get("pitcher_strikeZoneBottom", _DEFAULT_SZ_BOT)
    return _DEFAULT_SZ_TOP, float(szb) if pd.notna(szb) else _DEFAULT_SZ_BOT


def _batter_sz(batter_id: int, mlb_ts: pd.DataFrame) -> tuple[float, float]:
    rows = mlb_ts[mlb_ts.batter_id == batter_id]
    if rows.empty:
        return _DEFAULT_SZ_TOP, _DEFAULT_SZ_BOT
    szb = rows.iloc[0].get("batter_strikeZoneBottom", _DEFAULT_SZ_BOT)
    return _DEFAULT_SZ_TOP, float(szb) if pd.notna(szb) else _DEFAULT_SZ_BOT


def synthesize_today_records(
    probables: Iterable[dict],
    mlb_ts: pd.DataFrame,
    roster: dict,
) -> tuple[list[dict], list[dict]]:
    """Build (pa_records, meta_records) in the schema returned by
    `src.scrapers.fetch_game_today()`. Uses expected lineups derived from
    same-handed-pitcher history rather than live boxscores."""

    pa_records: list[dict] = []
    meta_records: list[dict] = []
    skipped: list[tuple[int, str]] = []

    for g in probables:
        game_id = g["game_id"]
        game_date = g["game_date"]
        home_id = g["home_team_id"]
        away_id = g["away_team_id"]
        home_sp = g["home_starter_id"]
        away_sp = g["away_starter_id"]

        if not (home_sp and away_sp):
            skipped.append((game_id, "missing probable pitcher"))
            continue

        home_sp_hand = lookup_pitcher_hand(home_sp, mlb_ts)
        away_sp_hand = lookup_pitcher_hand(away_sp, mlb_ts)

        # Home batters face the away starter → match home batters vs away_sp_hand
        home_lineup = expected_lineup_for_team(
            home_id, away_sp_hand, mlb_ts, roster,
        )
        away_lineup = expected_lineup_for_team(
            away_id, home_sp_hand, mlb_ts, roster,
        )

        if home_lineup is None or away_lineup is None:
            skipped.append((
                game_id,
                f"no lineup history (home={'ok' if home_lineup else 'miss'} "
                f"away={'ok' if away_lineup else 'miss'})"
            ))
            continue

        # Meta records — one per batter slot.
        # Lineup values use the boxscore convention (100/200/.../900); the
        # downstream `today_mlb_data` divider in run_pipeline normalizes them
        # back to 1-9. Multiply by 100 here so the integer-1-9 values from
        # `expected_lineup_for_team` survive that divide.
        for entry in home_lineup:
            top, bot = _batter_sz(entry["batter_id"], mlb_ts)
            meta_records.append({
                "game_id": game_id,
                "game_date": game_date,
                "batter_id": entry["batter_id"],
                "lineup": entry["lineup"] * 100,
                "is_home": 1,
                "plate_umpire_id": None,
                "venue": g["venue"],
                "weather_condition": "Unknown",
                "weather_temp": None,
                "weather_wind_mph": "0",
                "day_night": g["day_night"] or "day",
                "series_game_number": g["series_game_number"],
                "games_in_series": g["games_in_series"],
                "bat_side": entry["bat_side"],
                "batter_strikeZoneTop": top,
                "batter_strikeZoneBottom": bot,
            })
        for entry in away_lineup:
            top, bot = _batter_sz(entry["batter_id"], mlb_ts)
            meta_records.append({
                "game_id": game_id,
                "game_date": game_date,
                "batter_id": entry["batter_id"],
                "lineup": entry["lineup"] * 100,
                "is_home": 0,
                "plate_umpire_id": None,
                "venue": g["venue"],
                "weather_condition": "Unknown",
                "weather_temp": None,
                "weather_wind_mph": "0",
                "day_night": g["day_night"] or "day",
                "series_game_number": g["series_game_number"],
                "games_in_series": g["games_in_series"],
                "bat_side": entry["bat_side"],
                "batter_strikeZoneTop": top,
                "batter_strikeZoneBottom": bot,
            })

        # PA records — one per probable starter. is_home semantics match
        # fetch_game_today: the pitcher's `is_home` is the SIDE THEY FACE,
        # not the side they're on. Home starter faces away batters → is_home=0.
        h_top, h_bot = _pitcher_sz(home_sp, mlb_ts)
        a_top, a_bot = _pitcher_sz(away_sp, mlb_ts)
        pa_records.append({
            "game_id": game_id, "game_date": game_date,
            "pitcher_id": home_sp, "is_home": 0,
            "pitcher_hand": home_sp_hand,
            "home_starter_id": home_sp, "away_starter_id": away_sp,
            "pitcher_strikeZoneTop": h_top,
            "pitcher_strikeZoneBottom": h_bot,
        })
        pa_records.append({
            "game_id": game_id, "game_date": game_date,
            "pitcher_id": away_sp, "is_home": 1,
            "pitcher_hand": away_sp_hand,
            "home_starter_id": home_sp, "away_starter_id": away_sp,
            "pitcher_strikeZoneTop": a_top,
            "pitcher_strikeZoneBottom": a_bot,
        })

    if skipped:
        print(f"  Skipped {len(skipped)} game(s):")
        for gid, reason in skipped:
            print(f"    {gid}: {reason}")

    return pa_records, meta_records


# ── Mirror today_mlb_data's post-fetch merge ─────────────────────────


def merge_synthesized_records(
    pa_records: list[dict],
    meta_records: list[dict],
    output_path: Path,
) -> pd.DataFrame:
    """Replicate the post-fetch merge in `src.scrapers.today_mlb_data` for
    synthesized records: lineup normalize, dedupe meta, merge on
    (game_id, game_date, is_home), resolve switch-hitters, write parquet.
    Kept here (rather than importing from scrapers) so the expected-mode
    plumbing stays self-contained."""

    df_pa = pd.DataFrame(pa_records)
    df_meta = pd.DataFrame(meta_records)

    for _df in (df_pa, df_meta):
        if "lineup" in _df.columns:
            _df["lineup"] = (
                pd.to_numeric(_df["lineup"], errors="coerce") // 100
            ).astype("Int8")

    meta_unique = df_meta.drop_duplicates(
        subset=["game_id", "game_date", "batter_id", "lineup", "is_home"],
        keep="last",
    )
    if meta_unique.empty:
        raise ValueError(
            "No synthesized meta records — every game was skipped. "
            "Run with --predict-only later when lineups post."
        )

    df_new = meta_unique.merge(
        df_pa, on=["game_id", "game_date", "is_home"],
        how="left", validate="many_to_one",
    )
    df_new["game_date"] = pd.to_datetime(df_new["game_date"])
    df_new["plate_umpire_id"] = (
        pd.to_numeric(df_new["plate_umpire_id"], errors="coerce").astype("Int32")
    )

    # Switch-hitter resolution mirrors today_mlb_data: roster API returns
    # `S` pre-game; assume platoon advantage. We don't have many `S` rows
    # since lookup_bat_side reads from mlb_ts history (where stance is
    # always resolved L/R), but be defensive.
    if "bat_side" in df_new.columns and "pitcher_hand" in df_new.columns:
        sw_mask = df_new["bat_side"].astype(str).str.upper() == "S"
        if sw_mask.any():
            df_new.loc[sw_mask, "bat_side"] = (
                df_new.loc[sw_mask, "pitcher_hand"].map({"R": "L", "L": "R"})
            )

    df_new.sort_values(["game_date", "game_id", "lineup"], inplace=True)
    df_new.reset_index(drop=True, inplace=True)
    df_new.to_parquet(output_path, index=False)
    print(f"Saved {len(df_new):,} synthesized rows to {output_path}")
    return df_new
