
# ==== Explicit Imports ====
import json
import time
import random
import pickle
from datetime import datetime, timedelta, date
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Tuple, Optional, Union

import numpy as np
import pandas as pd
from numba import njit

import statsapi

from statsapi import get
from pathlib import Path


import logging
logger = logging.getLogger(__name__)

_schedule_cache = {}


#### PATCHED SCHEDULE ####

def patched_schedule(
    date=None,
    start_date=None,
    end_date=None,
    team=None,
    opponent=None,
    sportId=1,
    game_id=None,
    game_ids=None,
    leagueId=None,
    venueIds=None,
    game_type=None,
    eventTypes=None,
    scheduleType=None,
    season=None,
    fields=None,
    include_series_status=True,
):
    """Get list of games for a given date/range and/or team/opponent with expanded endpoint coverage."""

    if end_date and not start_date:
        date = end_date
        end_date = None
    elif start_date and not end_date:
        date = start_date
        start_date = None

    params = {}

    if date:
        params["date"] = date
    elif start_date and end_date:
        params["startDate"] = start_date
        params["endDate"] = end_date

    if team:
        params["teamId"] = str(team)
    if opponent:
        params["opponentId"] = str(opponent)
    if leagueId:
        params["leagueId"] = leagueId
    if sportId:
        params["sportId"] = str(sportId)
    if game_id:
        params["gamePk"] = game_id
    if game_ids:
        params["gamePks"] = ",".join(map(str, game_ids))
    if venueIds:
        params["venueIds"] = ",".join(map(str, venueIds))
    if game_type:
        params["gameTypes"] = game_type
    if eventTypes:
        params["eventTypes"] = eventTypes
    if scheduleType:
        params["scheduleType"] = scheduleType
    if fields:
        params["fields"] = fields
    if season:
        params["season"] = season

    hydrate = "decisions,probablePitcher(note),linescore,broadcasts,game(content(media(epg)))"
    if include_series_status:
        if date == "2014-03-11" or (str(start_date) <= "2014-03-11" <= str(end_date)):
            logger.warning("Excluding seriesStatus hydration due to known 2014-03-11 bug.")
        else:
            hydrate += ",seriesStatus"
    params["hydrate"] = hydrate

    r = get("schedule", params)

    games = []
    if r.get("totalItems") == 0:
        return games

    for date_entry in r.get("dates", []):
        for game in date_entry.get("games", []):
            game_info = {
                "game_id": game["gamePk"],
                "game_datetime": game["gameDate"],
                "game_date": date_entry["date"],
                "game_type": game["gameType"],
                "status": game["status"]["detailedState"],
                "away_name": game["teams"]["away"]["team"].get("name", "???"),
                "home_name": game["teams"]["home"]["team"].get("name", "???"),
                "away_id": game["teams"]["away"]["team"]["id"],
                "home_id": game["teams"]["home"]["team"]["id"],
                "doubleheader": game["doubleHeader"],
                "game_num": game["gameNumber"],
                "home_probable_pitcher": game["teams"]["home"].get("probablePitcher", {}).get("fullName", ""),
                "away_probable_pitcher": game["teams"]["away"].get("probablePitcher", {}).get("fullName", ""),
                "home_pitcher_note": game["teams"]["home"].get("probablePitcher", {}).get("note", ""),
                "away_pitcher_note": game["teams"]["away"].get("probablePitcher", {}).get("note", ""),
                "away_score": game["teams"]["away"].get("score", "0"),
                "home_score": game["teams"]["home"].get("score", "0"),
                "current_inning": game.get("linescore", {}).get("currentInning", ""),
                "inning_state": game.get("linescore", {}).get("inningState", ""),
                "venue_id": game.get("venue", {}).get("id"),
                "venue_name": game.get("venue", {}).get("name"),
                "national_broadcasts": list({
                    broadcast["name"]
                    for broadcast in game.get("broadcasts", [])
                    if broadcast.get("isNational", False)
                }),
                "series_status": game.get("seriesStatus", {}).get("result"),
            }

            if game["content"].get("media", {}).get("freeGame", False):
                game_info["national_broadcasts"].append("MLB.tv Free Game")

            if game_info["status"] in ["Final", "Game Over"]:
                if game.get("isTie"):
                    game_info.update({"winning_team": "Tie", "losing_team": "Tie"})
                else:
                    winner = "away" if game["teams"]["away"].get("isWinner") else "home"
                    loser = "home" if winner == "away" else "away"
                    game_info.update({
                        "winning_team": game["teams"][winner]["team"].get("name", "???"),
                        "losing_team": game["teams"][loser]["team"].get("name", "???"),
                        "winning_pitcher": game.get("decisions", {}).get("winner", {}).get("fullName", ""),
                        "losing_pitcher": game.get("decisions", {}).get("loser", {}).get("fullName", ""),
                        "save_pitcher": game.get("decisions", {}).get("save", {}).get("fullName", ""),
                    })

                game_info["summary"] = f"{date_entry['date']} - {game_info['away_name']} ({game_info['away_score']}) @ {game_info['home_name']} ({game_info['home_score']}) ({game_info['status']})"

            elif game_info["status"] == "In Progress":
                game_info["summary"] = (
                    f"{date_entry['date']} - {game_info['away_name']} ({game_info['away_score']}) @ "
                    f"{game_info['home_name']} ({game_info['home_score']}) "
                    f"({game_info['inning_state']} of the {game['linescore']['currentInningOrdinal']})"
                )

            else:
                game_info["summary"] = (
                    f"{date_entry['date']} - {game_info['away_name']} @ {game_info['home_name']} ({game_info['status']})"
                )

            games.append(game_info)

    return games


#### boxscore_data ####

def boxscore_data(gamePk, timecode=None, fields=None):
    """Returns raw boxscore data using the game_boxscore endpoint."""

    params = {}
    if timecode:
        params["timecode"] = timecode
    if fields:
        params["fields"] = fields

    r = get("game_boxscore", {"gamePk": gamePk, **params})

    return r


# ----------------------------------------------------------------------
# helper: one season, March-15 → Oct-15 (or today for current season)
# ----------------------------------------------------------------------
def get_season_schedule(year: int, end_date_tod: str, today_date: date, sport_id: int) -> list[dict]:
    start = f"{year}-03-15"
    end   = end_date_tod if year == today_date.year else f"{year}-10-15"
    games = patched_schedule(
        start_date=start,
        end_date=end,
        sportId=sport_id,
        game_type="R",
    )
    return [g for g in games if g["status"] == "Final"]


#### build_master_schedule ####

def build_master_schedule(
    file_path: Path,
    sport_id: int,
    startYear: int,
    todayDate,         # a datetime.date
    max_workers: int,
    end_date_tod: str
) -> list[dict]:
    today = todayDate.date() if hasattr(todayDate, "date") else todayDate
    end = pd.to_datetime(end_date_tod).date()

    effective_end_date = min(today - timedelta(days=1), end)
    if file_path.exists():
        with file_path.open("rb") as f:
            cached = pickle.load(f)
        if cached:
            max_cached = max(pd.to_datetime(g["game_date"]) for g in cached)
            gap_start = (max_cached + pd.Timedelta(days=1)).date()
            gap_end = effective_end_date

            if gap_start > gap_end:
                print(f"no new games to fetch (cached through {max_cached.date()})")
                return [
                    {"game_id": g["game_id"], "game_date": g["game_date"]}
                    for g in cached
                ]

            gap_games = patched_schedule(
                start_date=gap_start.strftime("%Y-%m-%d"),
                end_date=gap_end.strftime("%Y-%m-%d"),
                sportId=sport_id,
                game_type="R",
            )

            new_finals = [g for g in gap_games if g["status"] == "Final"]
            if not new_finals:
                print(f"pickle fresh through {max_cached.date()}")
                return [
                    {"game_id": g["game_id"], "game_date": g["game_date"]}
                    for g in cached
                ]

            print(f"{len(new_finals)} new final game(s) … appending to cache…")
            all_games = cached + new_finals
            for g in all_games:
                g["game_date"] = pd.to_datetime(g["game_date"]).date()
            all_games.sort(key=lambda g: g["game_date"])

            seen = set()
            deduped = []
            for g in all_games:
                key = (g["game_date"], g.get("game_id"))
                if key not in seen:
                    seen.add(key)
                    deduped.append(g)
            # Only keep game_id and game_date in the pickle file
            final_deduped = [{"game_id": g["game_id"], "game_date": g["game_date"]} for g in deduped]
            with file_path.open("wb") as f:
                pickle.dump(final_deduped, f)
            print(f"saved {len(final_deduped)} games to {file_path}")
            new_games = [
                {"game_id": g["game_id"], "game_date": g["game_date"]}
                for g in final_deduped
            ]
            return new_games

        print("cache exists but empty; performing full scrape")

    else:
        print("no existing pickle; performing full scrape")

    years = list(range(startYear, todayDate.year + 1))
    all_games: list[dict] = []

    print(f"reading cached schedule for {len(years)} seasons with up to {max_workers} workers...")

    estimated_total = len(years) * 2430
    scraped_games = 0
    next_report_pct = 10

    def get_minimal_schedule(year: int, retries: int = 4) -> list[dict]:
        # Retry with exponential backoff — MLB StatsAPI occasionally returns
        # transient 502/503 for a full-season query. Without retry, a failure
        # here silently drops an entire season from the schedule cache.
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                games = patched_schedule(
                    start_date=f"{year}-03-15",
                    end_date=effective_end_date.strftime("%Y-%m-%d") if year == todayDate.year else f"{year}-10-15",
                    sportId=sport_id,
                    game_type="R",
                )
                return [
                    {"game_id": g["game_id"], "game_date": g["game_date"]}
                    for g in games
                    if g["status"] == "Final"
                ]
            except Exception as e:
                last_err = e
                if attempt == retries:
                    raise
                delay = (2 ** attempt) + random.random()
                print(f"  season {year} attempt {attempt}/{retries} failed: {e} — retrying in {delay:.1f}s")
                time.sleep(delay)
        raise last_err  # unreachable, but makes intent explicit

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(get_minimal_schedule, yr): yr for yr in years}
        for fut in as_completed(futures):
            yr = futures[fut]
            try:
                games = fut.result()
                all_games.extend(games)
                scraped_games += len(games)

                pct = (scraped_games * 100) // estimated_total
                if pct >= next_report_pct:
                    print(f"scraped {pct}% ({scraped_games} games)")
                    next_report_pct += 10

            except Exception as exc:
                print(f"error scraping season {yr}: {exc}")

    print(f"final scraped total: {scraped_games} games")
    print(f"latest game date: {max(g['game_date'] for g in all_games)}")

    for g in all_games:
        g["game_date"] = pd.to_datetime(g["game_date"]).date()
    all_games.sort(key=lambda g: g["game_date"])

    # Only keep game_id and game_date in the pickle file
    final_deduped = [{"game_id": g["game_id"], "game_date": g["game_date"]} for g in all_games]
    with file_path.open("wb") as f:
        pickle.dump(final_deduped, f)
    print(f"saved {len(final_deduped)} games to {file_path}")

    return final_deduped


#### fetch_game_data ####
def fetch_game_data(cached_schedule: dict, retries: int = 3) -> tuple[list, list]:
    """
    Fetch plate-appearance and metadata records for one game with per-date schedule caching.
    Only expects cached_schedule["game_id"] and ["game_date"].
    """
    for attempt in range(1, retries + 1):
        try:
            game_id = cached_schedule["game_id"]
            game_date = cached_schedule["game_date"]

            # fetch the full game feed once.
            game_json = statsapi.get("game", {"gamePk": game_id})
            gd = game_json["gameData"]
            ld = game_json["liveData"]
            bs = ld["boxscore"]

            # pull out static info
            dt = gd["datetime"]
            orig_date = dt["officialDate"]
            day_night = dt["dayNight"]

            w = gd["weather"]
            condition = w.get("condition")
            temp = w.get("temp")
            wind = w.get("wind", "")
            if isinstance(wind, str):
                wind = wind.replace("mph, ", "").strip()

            venue = gd["venue"]["name"]

            # fetch schedule once per date with caching
            series_map = _schedule_cache.get(orig_date)
            if series_map is None:
                sched = statsapi.get("schedule", {
                    "sportId": 1,
                    "startDate": orig_date,
                    "endDate": orig_date
                })
                dates = sched.get("dates", [])
                games = dates[0].get("games", []) if dates else []
                series_map = {
                    g["gamePk"]: (g.get("seriesGameNumber"), g.get("gamesInSeries"))
                    for g in games
                }
                _schedule_cache[orig_date] = series_map

            series_game_number, games_in_series = series_map.get(game_id, (None, None))

            # build meta_records and batting_map in one pass
            plate_umpire = bs["officials"][0]["official"]["id"]
            meta_records = []
            batting_map = {}

            for side in ("home", "away"):
                is_home = 1 if side == "home" else 0
                team_block = bs["teams"][side]
                for pid_str, pdata in team_block["players"].items():
                    order = pdata.get("battingOrder")
                    if not order:
                        continue
                    pid = int(pid_str[2:])
                    lineup = int(order)
                    batting_map[pid] = lineup
                    
                    meta_records.append({
                        "game_id": game_id,
                        "game_date": game_date,
                        "batter_id": pid,
                        "lineup": lineup,
                        "is_home": is_home,
                        "plate_umpire_id": plate_umpire,
                        "venue": venue,
                        "weather_condition": condition,
                        "weather_temp": temp,
                        "weather_wind_mph": wind,
                        "day_night": day_night,
                        "series_game_number": series_game_number,
                        "games_in_series": games_in_series
                    })

            # 5) Cache starters once
            hs = bs["teams"]["home"]["pitchers"][0]
            as_ = bs["teams"]["away"]["pitchers"][0]

            # 6) Build plate-appearance records
            plays = ld["plays"]["allPlays"]
            pa_records = []
            for play in plays:
                ab = play["about"]
                mu = play["matchup"]
                result = play["result"]
                batter = mu["batter"]["id"]
                is_home_inning = 1 if ab["halfInning"] == "bottom" else 0
                half = 0 if ab["halfInning"] == "top" else 1
                pa_records.append({
                    "game_id": game_id,
                    "game_date": game_date,
                    "inning": ab["inning"],
                    "half": half,
                    "is_home": is_home_inning,
                    "event": result["event"],
                    "batter_id": batter,
                    "bat_side": mu["batSide"]["code"],
                    "pitcher_id": mu["pitcher"]["id"],
                    "pitcher_hand": mu["pitchHand"]["code"],
                    "home_starter_id": hs,
                    "away_starter_id": as_,
                    "series_game_number": series_game_number,
                    "games_in_series": games_in_series,
                    "lineup": batting_map.get(batter)
                })

            return pa_records, meta_records
        except Exception as e:
            logger.warning(f"Attempt {attempt}/{retries} failed for game {game_id}: {e}")
            if attempt == retries:
                raise
            time.sleep(2 ** attempt + random.random())



#### master_mlb_data ####

def master_mlb_data(master_schedule: list[dict], file_path: Path, MAX_WORKERS: int) -> None:
    
    if file_path.exists():
        df_existing = pd.read_parquet(file_path)
        last_date = df_existing["game_date"].max()
        games_to_fetch = [
            g for g in master_schedule
            if pd.to_datetime(g["game_date"]) > last_date
        ]
        print(f"parquet covers through {last_date.date()}")
    else:
        df_existing = pd.DataFrame()
        games_to_fetch = master_schedule.copy()
        print("no parquet found → scraping full schedule")

    if not games_to_fetch:
        print("no new games to scrape.")
        return df_existing

    print(f"{len(games_to_fetch)} game(s) to scrape …")
    pa_all, meta_all = [], []
    future_to_game = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for g in games_to_fetch:
            fut = pool.submit(fetch_game_data, g)
            future_to_game[fut] = g

        for idx, fut in enumerate(as_completed(future_to_game), start=1):
            g = future_to_game[fut]
            try:
                pa, meta = fut.result()
                pa_all.extend(pa)
                meta_all.extend(meta)
            except Exception as exc:
                print(f"[red]Error scraping game_id {g['game_id']}: {exc}")

            if idx % 1000 == 0 or idx == len(games_to_fetch):
                print(f"\n--- Progress: {idx}/{len(games_to_fetch)} games scraped ---")

    df_pa = pd.DataFrame(pa_all)
    df_meta = pd.DataFrame(meta_all)

    # Normalize the batting-order code to its 1-9 slot (100 -> 1 … 900 -> 9) on the
    # freshly-fetched frames BEFORE concat with df_existing. df_existing already
    # stores 1-9 values; re-applying // 100 to it would collapse all of them to 0.
    # The merge below also joins on `lineup`, so both sides must be on the same scale.
    for _df in (df_pa, df_meta):
        _df["lineup"] = (pd.to_numeric(_df["lineup"], errors="coerce") // 100).astype("Int8")

    # ---- after you build df_meta -------------------------------------------

    # keep the *last* meta row in case you ever fetch the same date twice
    meta_unique = (
        df_meta.drop_duplicates(
            subset=["game_id", "game_date", "batter_id", "lineup", "is_home"],
            keep="last"
        )
    )
    # identify common columns for merging
    common_cols = df_pa.columns.intersection(meta_unique.columns).tolist()
    print(f"Common columns for merging: {common_cols}")

    df_new = df_pa.merge(
        meta_unique[
            [
                "game_id", "game_date",
                "batter_id", "lineup", "is_home",
                "plate_umpire_id", "venue",
                "weather_condition", "weather_temp", "weather_wind_mph",
                "series_game_number", "games_in_series", "day_night"
            ]
        ],
        on=["game_id", "game_date", "batter_id", "lineup", "is_home",
        "series_game_number", "games_in_series"],
        how="left",
        validate="many_to_one",
    )


    mlb_stats = pd.concat([df_existing, df_new], ignore_index=True)
    mlb_stats["game_date"] = pd.to_datetime(mlb_stats["game_date"])
    # plate umpire_id is an int, so convert it
    mlb_stats["plate_umpire_id"] = pd.to_numeric(mlb_stats["plate_umpire_id"], errors="coerce").astype("Int32")
    mlb_stats.sort_values(["game_date", "game_id", "inning", "half", "lineup"], inplace=True)
    mlb_stats.reset_index(drop=True, inplace=True)

    mlb_stats.to_parquet(file_path, index=False)

    print(f"Saved {len(mlb_stats):,} rows to {file_path}")
    print(
        f"Data range: {mlb_stats['game_date'].min().date()}"
        f"{mlb_stats['game_date'].max().date()}"
    )
    return mlb_stats


def apply_pipelines(df: pd.DataFrame, funcs: list) -> pd.DataFrame:
    for fn in funcs:
        df = fn(df)
    return df


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    idx_in = df.index.copy()
    

    df["game_date"] = pd.to_datetime(df["game_date"])

    df = df.assign(
        season     = df["game_date"].dt.year.astype("int16"),
        game_month = df["game_date"].dt.month.astype("int8"),
        weekday    = df["game_date"].dt.weekday.astype("int8"),
        is_weekend = (df["game_date"].dt.weekday >= 5).astype("int8")
    )
    
    df.index = idx_in
    return df


def is_hit_hr(df:pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    idx_in = df.index.copy()
    df = df.assign(
        is_hr     = df["event"].isin(["Home Run"]).astype("int8"),
        is_hit     = df["event"].isin(["Single", "Double", "Triple", "Home Run"]).astype("int8")
    )
    # Broadcast game-level totals across every PA of a (game_id, batter_id,
    # is_home) batter-game so the BTS label survives `filter_starting_pitchers`
    # downstream. Without these, `aggregate_batter_level` would only see PAs
    # against the starter and produce a starter-only label that misses pure
    # bullpen-rescue hits — about 24% of true BTS wins. Adopted as the
    # production label on 2026-05-01 after the any-hit Model B beat the
    # starter-only Model A on every tier in the pre-2026 OOS replay.
    g = df.groupby(["game_id", "batter_id", "is_home"])
    df["game_is_hit"] = g["is_hit"].transform("sum").astype("int16")
    df["game_is_hr"]  = g["is_hr"].transform("sum").astype("int16")

    df = df.drop(columns=["event"], errors="ignore")

    df.index = idx_in
    return df

def calculate_hits(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # 1) summarize each game for got_hit and got_hr
    game_stats = (
        df
        .groupby(
            ["season", "batter_id", "game_date", "game_id"],
            sort=False,
            as_index=False
        )
        .agg(
            got_hit=("is_hit", "max"),
            got_hr =("is_hr",  "max")
        )
    )

    # 2) sort chronologically for cumsum
    game_stats = game_stats.sort_values(
        ["batter_id", "season", "game_date", "game_id"],
        ignore_index=True
    )

    # capture raw per‐game metrics before shifts
    raw_hits_metrics = game_stats.assign(
        season_hits = game_stats.groupby(["batter_id", "season"])["got_hit"].cumsum(),
        total_hits  = game_stats.groupby("batter_id")["got_hit"].cumsum(),
        season_hr   = game_stats.groupby(["batter_id", "season"])["got_hr"].cumsum(),
        total_hr    = game_stats.groupby("batter_id")["got_hr"].cumsum()
    )[
        ["season", "batter_id", "game_date", "game_id",
         "season_hits", "total_hits",
         "season_hr", "total_hr"]
    ]

    # 3) compute pre‐game cumulative counts using shifted raw fields
    game_stats["season_hits"] = raw_hits_metrics["season_hits"].shift(fill_value=0)
    game_stats["total_hits"]  = raw_hits_metrics["total_hits"].shift(fill_value=0)
    game_stats["season_hr"]   = raw_hits_metrics["season_hr"].shift(fill_value=0)
    game_stats["total_hr"]    = raw_hits_metrics["total_hr"].shift(fill_value=0)

    # 4) merge all four back in one go, preserving original order
    out = df.merge(
        game_stats[[
            "season", "batter_id", "game_date", "game_id",
            "season_hits", "total_hits", "season_hr", "total_hr"
        ]],
        on=["season", "batter_id", "game_date", "game_id"],
        how="left",
        sort=False
    )

    return out, raw_hits_metrics


@njit
def pregame_streak(values):
    streak = 0
    out = np.empty(len(values), dtype=np.int32)
    for i in range(len(values)):
        out[i] = streak
        streak = streak + 1 if values[i] else 0
    return out

def calculate_hit_streaks(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    idx_in = df.index.copy()
    
    game_hits = (
        df.groupby(["season", "batter_id", "game_date", "game_id"], as_index=False)["is_hit"]
          .max()
          .rename(columns={"is_hit": "got_hit"})
          .sort_values(["season", "batter_id", "game_date", "game_id"])
    )

    game_hits["hit_streak"] = (
        game_hits
        .groupby(["season", "batter_id"])["got_hit"]
        .transform(lambda x: pregame_streak(x.to_numpy()))
    )

    # capture raw per‐game streak
    raw_streak_metrics = game_hits[
        ["season", "batter_id", "game_date", "game_id", "hit_streak"]
    ].copy()

    df = df.merge(
        game_hits[["season", "batter_id", "game_date", "game_id", "hit_streak"]],
        on=["season", "batter_id", "game_date", "game_id"],
        how="left",
        validate="many_to_one"
    )

    df.index = idx_in
    return df, raw_streak_metrics


def filter_starting_pitchers(df: pd.DataFrame) -> pd.DataFrame:
    mask_home = (df["is_home"] == 1) & (df["pitcher_id"] == df["away_starter_id"])
    mask_away = (df["is_home"] == 0) & (df["pitcher_id"] == df["home_starter_id"])
    return (
        df[mask_home | mask_away]
        .sort_values(["game_date", "game_id"], ignore_index=True)
    )


def add_lineup_and_hand_matchups(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    idx_in = df.index.copy()
    

    df["bat_vs_hand"] = df["bat_side"] + "_" + df["pitcher_hand"]
    df["same_hand"] = (df["bat_side"] == df["pitcher_hand"]).astype("int8")

    df.index = idx_in
    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    idx_in = df.index.copy()
    
    df["temp_F"] = (
        pd.to_numeric(df["weather_temp"].str.replace("°F", "", regex=False), errors="coerce")
          .fillna(72).astype(int)
    )
    df["is_indoor"] = df["weather_condition"].str.lower().eq("roof closed").astype("boolean")
    df["wind_speed_mph"] = pd.Series(0, index=df.index, dtype="Int32")

    outdoor_mask = ~df["is_indoor"]
    wind_raw = df.loc[outdoor_mask, "weather_wind_mph"]
    wind_num = wind_raw.str.extract(r"^(\d+)")[0]
    wind_dir = wind_raw.str.replace(r"^\d+\s*", "", regex=True)

    df.loc[outdoor_mask, "wind_speed_mph"] = pd.to_numeric(wind_num, errors="coerce").fillna(0).astype(int)
    df["wind_speed_mph"] = df["wind_speed_mph"].astype("Int32")
    df["wind_dir"] = "indoors"
    df.loc[outdoor_mask, "wind_dir"] = wind_dir.replace({"None": "calm", "N/A": "unknown"}).fillna("unknown")
    df["wind_dir"] = df["wind_dir"].astype("string")

    df = df.drop(columns=["weather_temp", "weather_wind_mph"], errors="ignore")
    
    df.index = idx_in
    return df


def tag_opening_day_and_game_number(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    idx_in = df.index.copy()

    df["batter_game_num"] = (
        df.groupby(["season", "batter_id", "game_id"], sort=False).ngroup()
    )
    df["batter_game_num"] = (
        df.groupby(["season", "batter_id"])["batter_game_num"]
          .rank(method="dense").astype(int) - 1
    )

    df.index = idx_in
    return df

def aggregate_batter_level(df: pd.DataFrame) -> pd.DataFrame:
    group_keys = ["game_date", "game_id", "is_home", "batter_id"]
    # `lineup` is constant per batter-game, so it survives the "first" aggregator
    # and flows through to the training set as the 1-9 batting slot.
    drop_cols = {"half", "inning", "bat_side", "pitcher_hand", "home_starter_id", "away_starter_id"}
    label_cols = {"is_hit", "is_hr", "game_is_hit", "game_is_hr"}

    # Determine which columns to aggregate (excluding raw hit columns)
    cols_to_keep = [col for col in df.columns if col not in drop_cols | set(group_keys) | label_cols]

    # Aggregate non-hit columns using "first"
    agg_dict = {col: "first" for col in cols_to_keep}
    df_main = (
        df.drop(columns=list(drop_cols | label_cols), errors="ignore")
          .groupby(group_keys, as_index=False)
          .agg(agg_dict)
    )

    # Per-batter-game label = total hits across ALL pitchers (the BTS outcome).
    # game_is_hit / game_is_hr were broadcast across all PAs in is_hit_hr (i.e.
    # before filter_starting_pitchers ran), so "first" returns the full game
    # total rather than the starter-only sum we'd get from the raw is_hit /
    # is_hr columns post-filter. Falls back to summing the per-PA columns if
    # the broadcast cols are absent (older callers / tests).
    if "game_is_hit" in df.columns and "game_is_hr" in df.columns:
        df_hits = (
            df[group_keys + ["game_is_hit", "game_is_hr"]]
              .groupby(group_keys, as_index=False)
              .agg(is_hit=("game_is_hit", "first"),
                   is_hr =("game_is_hr",  "first"))
        )
    else:
        df_hits = (
            df[group_keys + ["is_hit", "is_hr"]]
              .groupby(group_keys, as_index=False)
              .sum()
        )

    # Merge label columns back
    df_out = df_main.merge(df_hits, on=group_keys, how="left")
    df_out = df_out.sort_values(group_keys)
    return df_out


def add_home_flags_and_matchup(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Create derived features
    df["is_batter_home"] = df["is_home"].astype("int8")
    df["is_pitcher_home"] = (1 - df["is_batter_home"]).astype("int8")
    df["batter_pitcher_matchup"] = (
        df["batter_id"].astype(str) + df["pitcher_id"].astype(str)
    )

    # Batting-slot derived flag — "top of order" = slots 1-4 (the bats most
    # likely to face the starter four times). Missing/zero lineup -> 0.
    if "lineup" in df.columns:
        lu = pd.to_numeric(df["lineup"], errors="coerce")
        df["is_top_of_order"] = lu.between(1, 4).fillna(False).astype("int8")

    # Drop original is_home column
    df.drop(columns="is_home", inplace=True)

    return df


def calculate_matchup_cumulative_hits(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each batter–pitcher matchup, compute four pre–event counts:
      • vs_hits_season: cumulative hits in that season, excluding current PA  
      • vs_hits_total: cumulative hits across all seasons, excluding current PA  
      • vs_hr_season:  cumulative HRs in that season, excluding current PA  
      • vs_hr_total:  cumulative HRs across all seasons, excluding current PA  
    """
    df = df.copy()
    idx_in = df.index.copy()

    # Sort for proper cumulative calculation
    df = df.sort_values(["batter_pitcher_matchup", "season", "game_date", "game_id"]).copy()

    # Precompute group cumsums and shift for pre-event
    df["vs_hits_season"] = (
        df.groupby(["season", "batter_pitcher_matchup"], sort=False)["is_hit"]
        .cumsum()
        .shift(fill_value=0)
    )
    df["vs_hits_total"] = (
        df.groupby("batter_pitcher_matchup", sort=False)["is_hit"]
        .cumsum()
        .shift(fill_value=0)
    )
    df["vs_hr_season"] = (
        df.groupby(["season", "batter_pitcher_matchup"], sort=False)["is_hr"]
        .cumsum()
        .shift(fill_value=0)
    )
    df["vs_hr_total"] = (
        df.groupby("batter_pitcher_matchup", sort=False)["is_hr"]
        .cumsum()
        .shift(fill_value=0)
    )

    # Restore original index
    df.index = idx_in

    raw_matchup_metrics = df[[
        "season", "batter_pitcher_matchup", "game_date", "game_id",
        "vs_hits_season", "vs_hits_total", "vs_hr_season", "vs_hr_total"
    ]].copy()

    return df, raw_matchup_metrics


def add_familiarity(
    df: pd.DataFrame,
    group_cols: list,
    matchup_col: str,
    new_col: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df = df.sort_values(["batter_id", "game_date", "game_id"], ignore_index=True)

    # Generate a unique row identifier
    df["_row_idx"] = np.arange(len(df))

    # Get a binary match indicator for each batter's matchup
    df["_seen_before"] = (
        df.groupby(group_cols + [matchup_col], observed=True)
          ["_row_idx"].transform("min")
          < df["_row_idx"]
    ).astype("int8")

    # Cumulative sum per group
    df[new_col] = (
        df.groupby(group_cols, observed=True)["_seen_before"]
          .cumsum()
          .fillna(0)
          .astype("int32")
    )

    # Get the last familiarity value per matchup
    last_game = (
        df.sort_values(["game_date", "game_id"])
          .groupby("batter_pitcher_matchup", as_index=False)
          .last()[[
              "game_date",
              "game_id",
              "season",
              "batter_id",
              "pitcher_id",
              "batter_pitcher_matchup",
              new_col
          ]]
    )

    df.drop(columns=["_seen_before", "_row_idx"], inplace=True)
    return df, last_game


def fetch_game_today(cached_schedule: dict, retries: int = 3) -> tuple[list, list]:
    """
    Fetch metadata records for each game with today's date schedule caching.
    Only expects cached_schedule["game_id"] and ["game_date"].
    """
    for attempt in range(1, retries + 1):
        try:
            game_id = cached_schedule["game_id"]
            game_date = cached_schedule["game_date"]

            game_json = statsapi.get("game", {"gamePk": game_id})
            gd = game_json["gameData"]
            ld = game_json["liveData"]
            bs = ld["boxscore"]

            # pull out static info
            dt = gd["datetime"]
            orig_date = dt["officialDate"]
            day_night = dt["dayNight"]

            w = gd.get("weather", {})
            condition = w.get("condition")
            temp = w.get("temp")
            wind = w.get("wind", "")
            if isinstance(wind, str):
                wind = wind.replace("mph, ", "").strip()

            venue = gd.get("venue", {}).get("name")

            # get starting probables
            pp = gd.get('probablePitchers', {})
            _as = pp.get("away", {}).get("id")
            _hs = pp.get("home", {}).get("id")

            # fetch schedule once per date with caching
            series_map = _schedule_cache.get(orig_date)
            if series_map is None:
                sched = statsapi.get("schedule", {
                    "sportId": 1,
                    "startDate": orig_date,
                    "endDate": orig_date
                })
                dates = sched.get("dates", [])
                games = dates[0].get("games", []) if dates else []
                series_map = {
                    g["gamePk"]: (g.get("seriesGameNumber"), g.get("gamesInSeries"))
                    for g in games
                }
                _schedule_cache[orig_date] = series_map

            series_game_number, games_in_series = series_map.get(game_id, (None, None))

            # get plate umpire
            plate_umpire = next(
                (o["official"]["id"] for o in bs.get("officials", []) if o.get("officialType") == "Home Plate"),
                None
            )

            meta_records = []
            batting_map = {}

            for side in ("home", "away"):
                is_home = 1 if side == "home" else 0
                team_block = bs["teams"][side]
                for pid_str, pdata in team_block["players"].items():
                    order = pdata.get("battingOrder")
                    if not order:
                        continue
                    pid = int(pid_str[2:])
                    lineup = int(order)
                    batting_map[pid] = lineup

                    # extract batter-level attributes
                    batter = gd["players"].get(f"ID{pid}", {})
                    bat_side = batter.get("batSide", {}).get("code")
                    szt = batter.get("strikeZoneTop")
                    szb = batter.get("strikeZoneBottom")

                    meta_records.append({
                        "game_id": game_id,
                        "game_date": game_date,
                        "batter_id": pid,
                        "lineup": lineup,
                        "is_home": is_home,
                        "plate_umpire_id": plate_umpire,
                        "venue": venue,
                        "weather_condition": condition,
                        "weather_temp": temp,
                        "weather_wind_mph": wind,
                        "day_night": day_night,
                        "series_game_number": series_game_number,
                        "games_in_series": games_in_series,
                        "bat_side": bat_side,
                        "batter_strikeZoneTop": szt,
                        "batter_strikeZoneBottom": szb
                    })

            pa_records = []

            if _hs is not None:
                pitcher = gd["players"].get(f"ID{_hs}", {})
                pitcher_hand = pitcher.get("pitchHand", {}).get("code")
                szt = pitcher.get("strikeZoneTop")
                szb = pitcher.get("strikeZoneBottom")
                pa_records.append({
                    "game_id": game_id,
                    "game_date": game_date,
                    "pitcher_id": _hs,
                    "is_home": 0,  # faces away batters
                    "pitcher_hand": pitcher_hand,
                    "home_starter_id": _hs,
                    "away_starter_id": _as,
                    "pitcher_strikeZoneTop": szt,
                    "pitcher_strikeZoneBottom": szb
                })

            if _as is not None:
                pitcher = gd["players"].get(f"ID{_as}", {})
                pitcher_hand = pitcher.get("pitchHand", {}).get("code")
                szt = pitcher.get("strikeZoneTop")
                szb = pitcher.get("strikeZoneBottom")
                pa_records.append({
                    "game_id": game_id,
                    "game_date": game_date,
                    "pitcher_id": _as,
                    "is_home": 1,  # faces home batters
                    "pitcher_hand": pitcher_hand,
                    "home_starter_id": _hs,
                    "away_starter_id": _as,
                    "pitcher_strikeZoneTop": szt,
                    "pitcher_strikeZoneBottom": szb
                })

            return pa_records, meta_records

        except Exception as e:
            logger.warning(f"Attempt {attempt}/{retries} failed for game {cached_schedule.get('game_id')}: {e}")
            if attempt == retries:
                raise
            time.sleep(2 ** attempt + random.random())



def build_today_schedule(
    sport_id: int,
    as_of: Optional[date] = None,
) -> List[Dict[str, str]]:
    """
    Fetch ALL games (any status) on the given date and return
    a list of dicts with only `game_id` and `game_date`.
    """

    # YYYY-MM-DD for the StatsAPI
    target_date = (as_of or date.today()).strftime("%Y-%m-%d")

    games = patched_schedule(
        date=target_date,           # use the single-day `date` param
        sportId=sport_id,
        scheduleType="games",       # forces full game slate, all statuses
        game_type=None              # no filtering
    )

    # keep just the two requested fields
    return [
        {
            "game_id": g["game_id"],
            "game_date": pd.to_datetime(g["game_date"]).strftime("%Y-%m-%d"),
        }
        for g in games
    ]


def today_mlb_data(schedule_today: list[dict], file_path: Path, MAX_WORKERS: int):
    """
    Fetch PA-level and meta data for games in `schedule_today` (today’s slate)
    and append to the existing Parquet, if any.
    """
    games_to_fetch = schedule_today.copy()

    print(f"{len(games_to_fetch)} game(s) to scrape …")
    pa_all, meta_all = [], []
    future_to_game = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for g in games_to_fetch:
            fut = pool.submit(fetch_game_today, g)
            future_to_game[fut] = g

        for idx, fut in enumerate(as_completed(future_to_game), start=1):
            g = future_to_game[fut]
            try:
                pa, meta = fut.result()
                pa_all.extend(pa)
                meta_all.extend(meta)
            except Exception as exc:
                print(f"[red]Error scraping game_id {g['game_id']}: {exc}")

            if idx % 100 == 0 or idx == len(games_to_fetch):
                print(f"Progress: {idx}/{len(games_to_fetch)} games scraped")

    df_pa = pd.DataFrame(pa_all)
    print(df_pa.head())
    df_meta = pd.DataFrame(meta_all)
    print(df_meta.head())

    # Normalize the batting-order code to its 1-9 slot on the freshly-fetched frames.
    # Kept outside the later mlb_stats assignment so it stays idempotent even if this
    # function is ever called against a partially-prebuilt frame.
    for _df in (df_pa, df_meta):
        if "lineup" in _df.columns:
            _df["lineup"] = (pd.to_numeric(_df["lineup"], errors="coerce") // 100).astype("Int8")

    # ---- after you build df_meta -------------------------------------------

    # keep the *last* meta row in case you ever fetch the same date twice
    meta_unique = (
        df_meta.drop_duplicates(
            subset=["game_id", "game_date", "batter_id", "lineup", "is_home"],
            keep="last"
        )
    )
    # identify common columns for merging
    common_cols = df_pa.columns.intersection(meta_unique.columns).tolist()
    print(f"Common columns for merging: {common_cols}")

    # Check for empty meta_unique before merging
    if meta_unique.empty:
        raise ValueError("No meta data available — likely due to missing lineup info in all games.")

    df_new = meta_unique.merge(
        df_pa,
        on=["game_id", "game_date", "is_home"],
        how="left",
        validate="many_to_one"
    )


    mlb_stats =  df_new
    mlb_stats["game_date"] = pd.to_datetime(mlb_stats["game_date"])
    # plate umpire_id is an int, so convert it
    mlb_stats["plate_umpire_id"] = pd.to_numeric(mlb_stats["plate_umpire_id"], errors="coerce").astype("Int32")

    # Switch-hitter resolution — today-path only.
    # Pre-game, the MLB StatsAPI roster returns `bat_side="S"` for switch hitters
    # because the actual stance isn't known until the PA starts. Historical data
    # (master_mlb_data) reads stance from live PA events, so it's always L or R.
    # Here we proactively assume switch hitters take the platoon advantage —
    # Ozzie Albies did this on ~98.2% of PAs over 2022-2026; the rare forced
    # same-hand exceptions (post-2022 "must-stay" rule) are negligible for
    # prediction. Without this, `same_hand` / `bat_vs_hand` downstream are nonsense
    # ("S_R" string matchups).
    if "bat_side" in mlb_stats.columns and "pitcher_hand" in mlb_stats.columns:
        sw_mask = mlb_stats["bat_side"].astype(str).str.upper() == "S"
        n_switch = int(sw_mask.sum())
        if n_switch:
            mlb_stats.loc[sw_mask, "bat_side"] = (
                mlb_stats.loc[sw_mask, "pitcher_hand"].map({"R": "L", "L": "R"})
            )
            print(f"resolved bat_side='S' for {n_switch} switch-hitter PA(s) → opposite of pitcher_hand")

    mlb_stats.sort_values(["game_date", "game_id", "lineup"], inplace=True)
    mlb_stats.reset_index(drop=True, inplace=True)

    mlb_stats.to_parquet(file_path, index=False)

    print(f"Saved {len(mlb_stats):,} rows to {file_path}")
    print(
        f"Data range: {mlb_stats['game_date'].min().date()} - "
        f"{mlb_stats['game_date'].max().date()}"
    )
    return mlb_stats


def fetch_missing_game_data(mlb_stats, master_schedule, missing, max_workers=16, output_path=None):
    df = mlb_stats.copy()
    pa_all, meta_all = [], []

    games_to_fetch = [missing] if isinstance(missing, dict) else missing

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(fetch_game_data, g) for g in games_to_fetch]
        for idx, fut in enumerate(as_completed(futures), 1):
            try:
                pa, meta = fut.result()
                pa_all.extend(pa)
                meta_all.extend(meta)

                # Output inspection every 1000 games or at the end
                if idx % 1000 == 0 or idx == len(games_to_fetch):
                    print(f"\n--- Progress: {idx}/{len(games_to_fetch)} games scraped ---")
                    
                    # Show pa data inspection
                    if pa:
                        print(f"PA data - Total rows: {len(pa_all)}, Current batch: {len(pa)}")
                        print("First few PA rows from current batch:")
                        for i, row in enumerate(pa[:5]):  # Show first 5 rows
                            print(f"  Row {i+1}: {row}")
                    else:
                        print("No PA data in current batch")
                    
                    # Show meta data inspection
                    if meta:
                        print(f"Meta data - Total rows: {len(meta_all)}, Current batch: {len(meta)}")
                        print("First few Meta rows from current batch:")
                        for i, row in enumerate(meta[:3]):  # Show first 3 rows
                            print(f"  Row {i+1}: {row}")
                    else:
                        print("No meta data in current batch")
                    print("-" * 50)
                        
            except Exception as exc:
                print(f"Error scraping game_id {g['game_id']}: {exc}")

    df_pa = pd.DataFrame(pa_all)
    df_meta = pd.DataFrame(meta_all)
    
    # ---- after you build df_meta -------------------------------------------
    # normalise the batting‑order code to its 1‑9 slot (100 -> 1 … 900 -> 9)
    for _df in (df_pa, df_meta):
        _df["lineup"] = (pd.to_numeric(_df["lineup"], errors="coerce") // 100).astype("Int8")
    print(f"Lineup normalized to 1-9 slots:")
    # keep the *last* meta row in case you ever fetch the same date twice
    meta_unique = (
        df_meta.drop_duplicates(
            subset=["game_id", "game_date", "batter_id", "lineup", "is_home"],
            keep="last"
        )
    )
    # identify common columns for merging
    common_cols = df_pa.columns.intersection(meta_unique.columns).tolist()
    print(f"Common columns for merging: {common_cols}")

    df_new = df_pa.merge(
        meta_unique[
            [
                "game_id", "game_date",
                "batter_id", "lineup", "is_home",
                "plate_umpire_id", "venue",
                "weather_condition", "weather_temp", "weather_wind_mph",
                "series_game_number", "games_in_series", "day_night"
            ]
        ],
        on=["game_id", "game_date", "batter_id", "lineup", "is_home",
        "series_game_number", "games_in_series"],
        how="left",
        validate="many_to_one",
    )


    mlb_stats = pd.concat([df, df_new], ignore_index=True)
    mlb_stats["game_date"] = pd.to_datetime(mlb_stats["game_date"]).dt.date
    mlb_stats["half"] = mlb_stats["half"].map({"top": 0, "bottom": 1})
    mlb_stats.sort_values(["game_date", "game_id", "inning", "half", "lineup"], inplace=True)
    mlb_stats.reset_index(drop=True, inplace=True)

    if output_path is not None:
        mlb_stats.to_parquet(output_path, index=False)

    print(f"Patched {len(games_to_fetch)} game(s)")

    return mlb_stats


#### update_batter_ytd_data ####

def batter_ytd_data(
    master_schedule: list[dict],
    output_parquet_path: Path,
    max_workers: int
) -> pd.DataFrame:
    """
    Build or update season-to-date batting statistics per game and batter.
    Only fetches new games beyond existing data, processes boxscores with
    error guards, and ensures numeric safety for hits and at-bats.
    """
    # 1) Load existing data if available
    if output_parquet_path.exists():
        df_existing = pd.read_parquet(output_parquet_path)
        last_date = df_existing["game_date"].max()
        if isinstance(last_date, pd.Timestamp):
            last_date = last_date.date()
        print(f"existing data through {last_date}")
    else:
        df_existing = pd.DataFrame()
        last_date = datetime.min.date()
        print("no existing parquet; computing all dates")

    # 2) Identify new games in one pass
    all_game_tuples = [
        (g["game_id"], pd.to_datetime(g["game_date"]).date())
        for g in master_schedule
        if pd.to_datetime(g["game_date"]).date() > last_date
    ]
    if not all_game_tuples:
        print("no new games; loading existing data")
        return df_existing.copy()

    print(f"{len(all_game_tuples)} new game(s) to fetch")

    # 3) Safe float converter
    def safe_float(val):
        try:
            return float(val)
        except (TypeError, ValueError):
            return 0.0

    # 4) Fetch and parse each game in parallel
    def process_game(game: tuple[int, datetime.date]) -> list[dict]:
        game_id, game_date = game
        try:
            game_json = statsapi.get("game", {"gamePk": game_id})
            gd = game_json.get("gameData", {})
            box = game_json["liveData"]["boxscore"]
        except Exception as e:
            print(f"failed to fetch boxscore for game {game_id}: {e}")
            return []

        rows = []

        for side in ("away", "home"):
            team = box["teams"][side]["team"]
            batters = box["teams"][side]["batters"]
            players = box["teams"][side]["players"]
            for pid in batters:
                player = players.get(f"ID{pid}")
                if not player:
                    continue
                bat_stats = player.get("seasonStats", {}).get("batting", {})
                if not bat_stats:
                    continue
                # now that pid is defined, get SZT/SZB per batter
                batter_profile = gd.get("players", {}).get(f"ID{pid}", {})
                szt = batter_profile.get("strikeZoneTop")
                szb = batter_profile.get("strikeZoneBottom")

                rows.append({
                    "game_date": game_date,
                    "game_id": game_id,
                    "batter_id": pid,
                    "batter_team_id": team.get("id", 0),
                    "hitsYTD": safe_float(bat_stats.get("hits", 0)),
                    "at_batsYTD": safe_float(bat_stats.get("atBats", 0)),
                    "avgYTD": safe_float(bat_stats.get("avg", 0)),
                    "airOutsYTD": bat_stats.get("airOuts", 0),
                    "bapipYTD": safe_float(bat_stats.get("babip", 0)),
                    "walksYTD": bat_stats.get("baseOnBalls", 0),
                    "doublesYTD": bat_stats.get("doubles", 0),
                    "triplesYTD": bat_stats.get("triples", 0),
                    "home_runsYTD": bat_stats.get("homeRuns", 0),
                    "flyoutsYTD": bat_stats.get("flyOuts", 0),
                    "gamesPlayedYTD": bat_stats.get("gamesPlayed", 0),
                    "groundOutsYTD": bat_stats.get("groundOuts", 0),
                    "hbpYTD": bat_stats.get("hitByPitch", 0),
                    "ibbYTD": bat_stats.get("intentionalWalks", 0),
                    "lineoutsYTD": bat_stats.get("lineOuts", 0),
                    "obpYTD": safe_float(bat_stats.get("obp", 0)),
                    "opsYTD": safe_float(bat_stats.get("ops", 0)),
                    "popOutsYTD": bat_stats.get("popOuts", 0),
                    "sacBuntsYTD": bat_stats.get("sacBunts", 0),
                    "slgYTD": safe_float(bat_stats.get("slg", 0)),
                    "ksYTD": bat_stats.get("strikeOuts", 0),
                    "batter_strikeZoneTop": szt,
                    "batter_strikeZoneBottom": szb
                })
        return rows

    all_rows = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(process_game, game) for game in all_game_tuples]
        for idx, fut in enumerate(as_completed(futures), start=1):
            try:
                all_rows.extend(fut.result())
                if idx % 500 == 0 or idx == len(all_game_tuples):
                    print(f"\n--- Progress: {idx}/{len(all_game_tuples)} scraped ---")
            except Exception as e:
                print(f"Error processing game: {e}")

    df_new = pd.DataFrame(all_rows)
    if df_new.empty:
        raise RuntimeError("no season-to-date batting data found for new games")

    # 5) Sort, rank, concatenate, dedupe, and save
    df_new = df_new.sort_values(
        ["game_date", "batter_id", "hitsYTD"],
        ascending=[True, True, False]
    )
    df_new["top10_batter"] = (
        df_new.groupby("game_date")["hitsYTD"]
              .rank(method="first", ascending=False)
              .le(10)
              .astype(int)
    )

    df_batter_ytd = pd.concat([df_existing, df_new], ignore_index=True)
    df_batter_ytd = (
        df_batter_ytd
        .sort_values(["game_date", "game_id", "batter_id"], ascending=[True, True, True])
        .drop_duplicates(["game_date", "game_id", "batter_id"], keep="last")
    )
    df_batter_ytd.to_parquet(output_parquet_path, index=False)
    print(f"updated through {df_new['game_date'].max()}")
    return df_batter_ytd



def patch_batter_ytd_parquet(df_existing, missing_games: list[tuple[int, datetime.date]], max_workers: int, output_path: Path = None):

    df_existing = df_existing.copy()
    def safe_float(val):
        try:
            return float(val)
        except (TypeError, ValueError):
            return 0.0

    def process_game(game_id, game_date):
        try:
            game_json = statsapi.get("game", {"gamePk": game_id})
            box = game_json["liveData"]["boxscore"]
        except Exception as e:
            print(f"failed to fetch boxscore for game {game_id}: {e}")
            return []

        rows = []
        for side in ("away", "home"):
            team = box["teams"][side]["team"]
            batters = box["teams"][side]["batters"]
            players = box["teams"][side]["players"]
            for pid in batters:
                p = players[f"ID{pid}"]
                bat = p["seasonStats"]["batting"]

                rows.append({
                    "game_date": game_date,
                    "game_id": game_id,
                    "batter_id": pid,
                    "batter_team_id": team["id"],
                    "hitsYTD": bat["hits"],
                    "at_batsYTD": bat["atBats"],
                    "avgYTD": safe_float(bat["avg"]),
                    "airOutsYTD": bat["airOuts"],
                    "bapipYTD": safe_float(bat["babip"]),
                    "walksYTD": bat["baseOnBalls"],
                    "doublesYTD": bat["doubles"],
                    "triplesYTD": bat["triples"],
                    "home_runsYTD": bat["homeRuns"],
                    "flyoutsYTD": bat["flyOuts"],
                    "gamesPlayedYTD": bat["gamesPlayed"],
                    "groundOutsYTD": bat["groundOuts"],
                    "hbpYTD": bat["hitByPitch"],
                    "ibbYTD": bat["intentionalWalks"],
                    "lineoutsYTD": bat["lineOuts"],
                    "obpYTD": safe_float(bat["obp"]),
                    "opsYTD": safe_float(bat["ops"]),
                    "popOutsYTD": bat["popOuts"],
                    "sacBuntsYTD": bat["sacBunts"],
                    "slgYTD": safe_float(bat["slg"]),
                    "ksYTD": bat["strikeOuts"]
                })
        return rows

    all_rows = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(process_game, gid, gdate) for gid, gdate in missing_games]
        for fut in as_completed(futures):
            all_rows.extend(fut.result())

    df_patch = pd.DataFrame(all_rows)
    if df_patch.empty:
        print("No data returned from patch.")
        return df_existing

    df_patch["top10_batter"] = (
        df_patch.groupby("game_date")["hitsYTD"]
                .rank(method="first", ascending=False)
                .le(10)
                .astype(int)
    )

    df_updated = (
        pd.concat([df_existing, df_patch], ignore_index=True)
        .sort_values(["game_date", "game_id", "batter_id"])
        .drop_duplicates(["game_date", "game_id", "batter_id"], keep="last")
    )

    if output_path is not None:
        df_updated.to_parquet(output_path, index=False)
    print(f"Patched and saved {len(df_patch)} new rows for {len(missing_games)} missing game(s)")
    return df_updated


#### shift_ytd_stats_to_pregame ####

def shift_batter_stats(df: pd.DataFrame, stats_cols: list[str]) -> pd.DataFrame:
    """
    For each batter, shift YTD stats back one row to reflect pre-game state.
    Fills first-game rows with 0 for count/rate columns,
    and physical defaults for strike zone dimensions.
    """
    df = df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    # sort by batter and game chronology
    df = df.sort_values(["game_date", "game_id", "batter_id"])
    # shift only the stat columns within each batter
    shifted = (
        df.groupby("batter_id", group_keys=False)[stats_cols]
          .shift(1)
    )
    # Fill with physical defaults for strike zone, 0 for everything else
    fill_defaults = {col: 0 for col in stats_cols}
    fill_defaults.update({
        "batter_strikeZoneTop": 3.4,
        "batter_strikeZoneBottom": 1.6,
    })
    for col in stats_cols:
        df[col] = shifted[col].fillna(fill_defaults.get(col, 0))

    # League-average YTD rate stats for first-game rows
    first_game_mask = df.groupby("batter_id").cumcount() == 0
    lg_defaults = {"avgYTD": 0.248, "obpYTD": 0.315, "opsYTD": 0.710,
                   "slgYTD": 0.395, "bapipYTD": 0.295}
    for col, val in lg_defaults.items():
        if col in stats_cols:
            df.loc[first_game_mask, col] = val

    return df


#### run_batter_ytd_sanity_check ####

def run_batter_ytd_sanity_check(df: pd.DataFrame, stats_cols: list[str]) -> None:
    # A) First-game YTD stats must be zero
    first_games = (
        df
        .sort_values(["game_date", "batter_id"])
        .drop_duplicates("batter_id", keep="first")
    )
    bad_first = first_games[first_games[stats_cols].any(axis=1)]
    if not bad_first.empty:
        print("First-game non-zero rows:\n", bad_first)

    # B) YTD values must be monotonic for each batter
    df_sorted = df.sort_values(["game_date", "batter_id", "game_id"]).reset_index(drop=True)

    df_sorted["prev_hitsYTD"]   = df_sorted.groupby(["game_date","batter_id"])["hitsYTD"].shift(1)
    df_sorted["prev_game_date"] = df_sorted.groupby(["game_date","batter_id"])["game_date"].shift(1)
    df_sorted["prev_game_id"]   = df_sorted.groupby(["game_date","batter_id"])["game_id"].shift(1)

    violations = df_sorted[df_sorted["hitsYTD"] < df_sorted["prev_hitsYTD"]]

    for _, row in violations.iterrows():
        print(f"Player ID: {row['batter_id']})")
        print(f"Previous game: {row['prev_game_date']} game_id {row['prev_game_id']} hitsYTD {row['prev_hitsYTD']}")
        print(f"Violating game: {row['game_date']} game_id {row['game_id']} hitsYTD {row['hitsYTD']}")
        print()

    # C) No more than 10 players flagged per game_date
    top10_counts = (
        df
        .groupby("game_date", observed=True)["top10_batter"]
        .sum()
        .reset_index(name="count")
    )
    bad_top10 = top10_counts[top10_counts["count"] > 10]
    if not bad_top10.empty:
        print("\nGames with >10 top-10 flags:\n", bad_top10)

    # Summary
    print(f"\nTotal rows: {len(df)}")
    print(f"Bad first-game resets: {len(bad_first)}")
    print(f"Monotonicity violations: {len(violations)}")
    print(f"Games over-flagged: {len(bad_top10)}")


#### update_pitcher_ytd_top10 ####

def pitcher_ytd_data(
    master_schedule: list[dict],
    output_parquet_path: Path,
    max_workers: int
) -> pd.DataFrame:

    # 1) Load existing data if available
    if output_parquet_path.exists():
        df_existing = pd.read_parquet(output_parquet_path)
        last_date = df_existing["game_date"].max()
        if isinstance(last_date, pd.Timestamp):
            last_date = last_date.date()
        print(f"existing data through {last_date}")
    else:
        df_existing = pd.DataFrame()
        last_date = datetime.min.date()
        print("no existing parquet; computing all dates")

    # 2) Identify new games in one pass
    all_game_tuples = [
        (g["game_id"], pd.to_datetime(g["game_date"]).date())
        for g in master_schedule
        if pd.to_datetime(g["game_date"]).date() > last_date
    ]
    if not all_game_tuples:
        print("no new games; loading existing data")
        return df_existing.copy()
    print(f"{len(all_game_tuples)} new game(s) to fetch")

    # 3) Safe float converter
    def safe_float(val):
        try:
            return float(val)
        except (TypeError, ValueError):
            return 0.0

    # 4) Fetch and parse each game in parallel
    def fetch_boxscore_rows(game: tuple[int, datetime.date]) -> list[dict]:
        game_id, game_date = game
        try:
            game_json = statsapi.get("game", {"gamePk": game_id})
            gd = game_json.get("gameData", {})
            box = game_json["liveData"]["boxscore"]
        except Exception as e:
            print(f"[red]failed to fetch boxscore for game {game_id} on {game_date}: {e}")
            return []

        rows = []
        for side in ("away", "home"):
            team = box["teams"][side]["team"]
            players = box["teams"][side]["players"]
            pitchers = box["teams"][side]["pitchers"]
            for pid in pitchers:
                p = players.get(f"ID{pid}")
                if not p or "pitching" not in p.get("seasonStats", {}):
                    continue
                throw = p["seasonStats"]["pitching"]
                # now that pid is defined, get SZT/SZB per batter
                pitcher_profile = gd["players"].get(f"ID{pid}", {})
                szt = pitcher_profile.get("strikeZoneTop")
                szb = pitcher_profile.get("strikeZoneBottom")
                rows.append({
                    "game_date":              game_date,
                    "game_id":                game_id,
                    "pitcher_id":             pid,
                    "pitcher_team_id":        team["id"],
                    "hits_surrendered_YTD":   safe_float(throw.get("hits")),
                    "vsBatter_at_batsYTD":    safe_float(throw.get("atBats")),
                    "walks_surrendered_YTD":  safe_float(throw.get("baseOnBalls")),
                    "battersFacedYTD":        safe_float(throw.get("battersFaced")),
                    "double_surrendered_YTD": safe_float(throw.get("doubles")),
                    "triples_surrendered_YTD":safe_float(throw.get("triples")),
                    "home_runs_surrendered_YTD": safe_float(throw.get("homeRuns")),
                    "flyouts_surrendered_YTD": safe_float(throw.get("flyOuts")),
                    "gamesPitchedYTD":        safe_float(throw.get("gamesPitched")),
                    "gamesStartedYTD":        safe_float(throw.get("gamesStarted")),
                    "ground2airOutsYTD":      safe_float(throw.get("groundOutsToAirouts")),
                    "hitBatsmenYTD":          safe_float(throw.get("hitBatsmen")),
                    "hits9":                  safe_float(throw.get("hitsPer9Inn")),
                    "inningsPitchedYTD":      safe_float(throw.get("inningsPitched")),
                    "IBBYTD":                 safe_float(throw.get("intentionalWalks")),
                    "vsBatter_lineoutsYTD":   safe_float(throw.get("lineOuts")),
                    "numberOfPitchesYTD":     safe_float(throw.get("numberOfPitches")),
                    "vsBatter_obpYTD":        safe_float(throw.get("obp")),
                    "pitchesPerInningYTD":    safe_float(throw.get("pitchesPerInning")),
                    "vsBatter_popOutsYTD":    safe_float(throw.get("popOuts")),
                    "vsBatter_SOsYTD":        safe_float(throw.get("strikeOuts")),
                    "SO9":                    safe_float(throw.get("strikeoutsPer9Inn")),
                    "whip":                   safe_float(throw.get("whip")),
                    "pitcher_strikeZoneTop": szt,
                    "pitcher_strikeZoneBottom": szb
                })
        return rows

    all_rows = []
    
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(fetch_boxscore_rows, game) for game in all_game_tuples]
        for idx, fut in enumerate(as_completed(futures), start=1):
            try:
                all_rows.extend(fut.result())
                if idx % 500 == 0 or idx == len(all_game_tuples):
                    print(f"\n--- Progress: {idx}/{len(all_game_tuples)} scraped ---")
            except Exception as e:
                print(f"[red]Error processing game: {e}")

    df_new = pd.DataFrame(all_rows)
    if df_new.empty:
        raise RuntimeError("no season-to-date pitching data found for new games")

    # 5) Collapse to one row per pitcher per date (lowest hits9)
    df_new = (
        df_new
        .sort_values(["game_date", "pitcher_id", "hits9"])
        .drop_duplicates(["game_date", "pitcher_id"], keep="first")
    )

    # 6) Flag top-10 by ascending hits9
    df_new["top10_pitcher"] = (
        df_new.groupby("game_date")["hits9"]
              .rank(method="first", ascending=True)
              .le(10)
              .astype(int)
    )

    # 7) Merge with existing, dedupe, and save
    df_all = pd.concat([df_existing, df_new], ignore_index=True)
    df_all = (
        df_all
        .sort_values(["game_date", "pitcher_id"])
        .drop_duplicates(["game_date", "pitcher_id"], keep="last")
    )
    df_all.to_parquet(output_parquet_path, index=False)
    print(f"updated through {df_all['game_date'].max()}")
    return df_all


def patch_pitcher_ytd_parquet(
    df_existing: pd.DataFrame,
    missing_games: list[tuple[int, datetime.date]],
    max_workers: int,
    output_parquet_path: Path
) -> pd.DataFrame:
    """
    Fetch and append season-to-date pitching stats for the given missing_games,
    then re-save the combined DataFrame to output_parquet_path.
    """
    def safe_float(val):
        try:
            return float(val)
        except (TypeError, ValueError):
            return 0.0

    # 1) Define single-boxscore fetcher
    def process_game(game: tuple[int, datetime.date]) -> list[dict]:
        game_id, game_date = game
        try:
            game_json = statsapi.get("game", {"gamePk": game_id})
            box = game_json["liveData"]["boxscore"]
        except Exception as e:
            print(f"[red]Failed to fetch boxscore for game {game_id} on {game_date}: {e}")
            return []

        rows = []
        for side in ("away", "home"):
            team = box["teams"][side]["team"]
            pitchers = box["teams"][side]["pitchers"]
            players = box["teams"][side]["players"]

            for pid in pitchers:
                p = players.get(f"ID{pid}")
                if not p:
                    continue
                if "pitching" not in p.get("seasonStats", {}):
                    continue

                throw = p["seasonStats"]["pitching"]
                rows.append({
                    "game_date":                  game_date,
                    "game_id":                    game_id,
                    "pitcher_id":                 pid,
                    "pitcher_team_id":            team["id"],
                    "hits_surrendered_YTD":       throw["hits"],
                    "vsBatter_at_batsYTD":        throw["atBats"],
                    "walks_surrendered_YTD":      throw["baseOnBalls"],
                    "battersFacedYTD":            throw["battersFaced"],
                    "double_surrendered_YTD":     throw["doubles"],
                    "triples_surrendered_YTD":    throw["triples"],
                    "home_runs_surrendered_YTD":  throw["homeRuns"],
                    "flyouts_surrendered_YTD":    throw["flyOuts"],
                    "gamesPitchedYTD":            throw["gamesPitched"],
                    "gamesStartedYTD":            throw["gamesStarted"],
                    "ground2airOutsYTD":          safe_float(throw["groundOutsToAirouts"]),
                    "hitBatsmenYTD":              throw["hitBatsmen"],
                    "hits9":                      safe_float(throw["hitsPer9Inn"]),
                    "inningsPitchedYTD":          throw["inningsPitched"],
                    "IBBYTD":                     throw["intentionalWalks"],
                    "vsBatter_lineoutsYTD":       throw["lineOuts"],
                    "numberOfPitchesYTD":         throw["numberOfPitches"],
                    "vsBatter_obpYTD":            safe_float(throw["obp"]),
                    "pitchesPerInningYTD":        safe_float(throw["pitchesPerInning"]),
                    "vsBatter_popOutsYTD":        throw["popOuts"],
                    "vsBatter_SOsYTD":            throw["strikeOuts"],
                    "SO9":                        safe_float(throw["strikeoutsPer9Inn"]),
                    "whip":                       safe_float(throw["whip"]),
                })
                for row in rows:
                    print(f"Patching row: {(row['game_date'], row['game_id'], row['pitcher_id'])}")
        return rows

    # 2) Parallel fetch with precise logging
    all_rows = []
    future_to_game = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for game in missing_games:
            fut = executor.submit(process_game, game)
            future_to_game[fut] = game

        for idx, fut in enumerate(as_completed(future_to_game), start=1):
            game_id, game_date = future_to_game[fut]
            try:
                rows = fut.result()
                all_rows.extend(rows)
            except Exception as e:
                print(f"[red]Error patching game {game_id} on {game_date}: {e}")
            if idx % 500 == 0 or idx == len(missing_games):
                print(f"  → Progress: {idx}/{len(missing_games)} games patched")

    # 3) Build new DataFrame
    df_new = pd.DataFrame(all_rows)
    if df_new.empty:
        raise RuntimeError("No data returned for patched games")

    # 4) Dedupe per (date, pitcher) by lowest hits9
    df_new = (
        df_new
        .sort_values(["game_date", "pitcher_id", "hits9"])
        .drop_duplicates(["game_date", "pitcher_id"], keep="first")
    )

    # 5) Flag top-10 by ascending hits9
    df_new["top10_pitcher"] = (
        df_new.groupby("game_date")["hits9"]
              .rank(method="first", ascending=True)
              .le(10)
              .astype(int)
    )

    # 6) Merge with existing, dedupe, and enforce numeric types
    df_all = pd.concat([df_existing, df_new], ignore_index=True)
    df_all = (
        df_all
        .sort_values(["game_date", "pitcher_id"])
        .drop_duplicates(["game_date", "pitcher_id"], keep="last")
    )

    numeric_cols = [
        "hits_surrendered_YTD", "vsBatter_at_batsYTD", "walks_surrendered_YTD",
        "battersFacedYTD", "double_surrendered_YTD", "triples_surrendered_YTD",
        "home_runs_surrendered_YTD", "flyouts_surrendered_YTD", "gamesPitchedYTD",
        "gamesStartedYTD", "ground2airOutsYTD", "hitBatsmenYTD", "hits9",
        "inningsPitchedYTD", "IBBYTD", "vsBatter_lineoutsYTD", "numberOfPitchesYTD",
        "vsBatter_obpYTD", "pitchesPerInningYTD", "vsBatter_popOutsYTD",
        "vsBatter_SOsYTD", "SO9", "whip", "top10_pitcher"
    ]
    for col in numeric_cols:
        if col in df_all:
            df_all[col] = pd.to_numeric(df_all[col], errors="coerce")

    # 7) Save and report
    df_all.to_parquet(output_parquet_path, index=False)
    print(f"Patched and saved {len(df_new)} new rows from {len(missing_games)} game(s)")
    return df_all


def shift_pitcher_ytd_stats_to_pregame(
    df: pd.DataFrame,
    stats_cols: list[str]
) -> pd.DataFrame:
    """
    Shift pitcher YTD stats back one row for pre-game state.
    First-game rows get physical defaults for strike zone,
    league-average defaults for rate stats, and 0 for counts.
    """
    df = df.sort_values(["game_date", "game_id", "pitcher_id"])
    shifted = (
        df.groupby("pitcher_id", group_keys=False)[stats_cols]
        .shift(1)
    )
    fill_defaults = {col: 0 for col in stats_cols}
    fill_defaults.update({
        "pitcher_strikeZoneTop": 3.4,
        "pitcher_strikeZoneBottom": 1.6,
    })
    for col in stats_cols:
        df[col] = shifted[col].fillna(fill_defaults.get(col, 0))

    # League-average pitcher rate stats for first appearance
    first_game_mask = df.groupby("pitcher_id").cumcount() == 0
    lg_defaults = {"hits9": 8.5, "SO9": 8.5, "whip": 1.27,
                   "vsBatter_obpYTD": 0.315, "pitchesPerInningYTD": 16.0}
    for col, val in lg_defaults.items():
        if col in stats_cols:
            df.loc[first_game_mask, col] = val

    return df


def sanity_check_pitcher_ytd(
    df_pitching_ytd: pd.DataFrame,
    stats_cols: list[str],
    cumulative_cols: list[str],
    test_pitcher_id: int
) -> None:
    """
    1) Asserts that the first YTD row for every pitcher is zero across stats_cols.
    2) Coerces cumulative_cols to numeric.
    3) Runs a monotonicity check (no downward jumps) on the given test_pitcher_id
       and prints any violations.
    """

    # 1) first-game zeros
    bad_vals = (
        df_pitching_ytd
            .loc[df_pitching_ytd.groupby("pitcher_id").head(1).index, stats_cols]
            .to_numpy()
            .sum()
    )
    assert bad_vals == 0, "shift failed - first-game rows contain non-zero data"

    # 2) ensure cumulative columns are numeric
    df_pitching_ytd[cumulative_cols] = (
        df_pitching_ytd[cumulative_cols]
          .apply(pd.to_numeric, errors="coerce")
          .fillna(0)
    )

    # 3) monotonicity check on a single pitcher
    df_p = (
        df_pitching_ytd[df_pitching_ytd["pitcher_id"] == test_pitcher_id]
          .sort_values(["game_date", "game_id"])
          .reset_index(drop=True)
    )

    neg_jumps = df_p[cumulative_cols].diff() < 0
    if not neg_jumps.any().any():
        print("OK - no downward jumps in cumulative stats.")
    else:
        bad = neg_jumps.stack().loc[lambda x: x].reset_index()
        bad["prev"] = bad.apply(
            lambda r: df_p.at[r["level_0"] - 1, r["level_1"]], axis=1
        )
        bad["curr"] = bad.apply(
            lambda r: df_p.at[r["level_0"], r["level_1"]], axis=1
        )
        bad["game_date"] = df_p.loc[bad["level_0"], "game_date"].values
        bad["game_id"]   = df_p.loc[bad["level_0"], "game_id"].values

        print(
            bad[["game_date", "game_id", "level_1", "prev", "curr"]]
            .to_string(index=False)
        )


def reorder_columns(df: pd.DataFrame, priority_cols: list) -> pd.DataFrame:
    others = [c for c in df.columns if c not in priority_cols]
    return df[priority_cols + others]


def fetch_team_lookup() -> dict:
    teams = statsapi.get("teams", {"sportId": 1})["teams"]
    return {str(team["id"]): team["name"] for team in teams}


def fetch_players_by_season(seasons: List[int]) -> Dict[str, dict]:
    all_players = {}
    for year in sorted(seasons):
        print(f"Fetching players for {year}")
        season_data = statsapi.get("sports_players", {"sportId": 1, "season": year})
        for player in season_data.get("people", []):
            pid = str(player.get("id"))
            all_players[pid] = player  # Later seasons overwrite earlier ones
    return all_players


def build_player_lookup(player_ids: List[str], seasons: List[int]) -> Dict[str, Dict]:
    player_ids = set(str(pid) for pid in player_ids)
    print(f"Looking up {len(player_ids)} players from seasons {seasons}")
    
    team_lookup = fetch_team_lookup()
    all_players = fetch_players_by_season(seasons)

    lookup = {}
    for pid in player_ids:
        player = all_players.get(pid)
        if not player:
            continue
        
        name = player.get("fullName")
        position = player.get("primaryPosition", {}).get("abbreviation")
        team_info = player.get("currentTeam", {})
        team_id = str(team_info.get("id")) if team_info else None
        team_name = team_lookup.get(team_id, "Unknown") if team_id else "Unknown"
        
        lookup[pid] = {
            "name": name,
            "position": position,
            "team_id": team_id,
            "team_name": team_name
        }

    print(f"Built lookup with {len(lookup)} players")
    return lookup

def batter_rate_feat(df):
    """
    Compute batting performance rate features and remove raw count columns.
    First-game rows (at_batsYTD == 0) get MLB league-average rates
    instead of 0.0 so they read as "unknown" not "terrible."
    """
    df = df.copy()
    at_bats = df["at_batsYTD"]
    mask_ab = at_bats > 0

    # MLB league-average rates (approximate 2022-2025 averages)
    _LG = {
        "walk_rate": 0.085, "strikeout_rate": 0.224, "hbp_rate": 0.012,
        "ibb_rate": 0.005, "doubles_rate": 0.045, "triples_rate": 0.004,
        "hr_rate": 0.032, "flyout_rate": 0.13, "groundout_rate": 0.17,
        "lineout_rate": 0.07, "popout_rate": 0.05,
    }

    df["walk_rate"]       = np.where(mask_ab, df["walksYTD"]     / at_bats, _LG["walk_rate"])
    df["strikeout_rate"]  = np.where(mask_ab, df["ksYTD"]        / at_bats, _LG["strikeout_rate"])
    df["hbp_rate"]        = np.where(mask_ab, df["hbpYTD"]       / at_bats, _LG["hbp_rate"])
    df["ibb_rate"]        = np.where(mask_ab, df["ibbYTD"]       / at_bats, _LG["ibb_rate"])
    df["doubles_rate"]    = np.where(mask_ab, df["doublesYTD"]   / at_bats, _LG["doubles_rate"])
    df["triples_rate"]    = np.where(mask_ab, df["triplesYTD"]   / at_bats, _LG["triples_rate"])
    df["hr_rate"]         = np.where(mask_ab, df["home_runsYTD"]/ at_bats, _LG["hr_rate"])
    df["flyout_rate"]     = np.where(mask_ab, df["flyoutsYTD"]   / at_bats, _LG["flyout_rate"])
    df["groundout_rate"]  = np.where(mask_ab, df["groundOutsYTD"]/ at_bats, _LG["groundout_rate"])
    df["lineout_rate"]    = np.where(mask_ab, df["lineoutsYTD"]  / at_bats, _LG["lineout_rate"])
    df["popout_rate"]     = np.where(mask_ab, df["popOutsYTD"]   / at_bats, _LG["popout_rate"])

    # Efficiency over games
    mask_games = df["batter_game_num"] > 0
    df["airouts_per_game"] = np.where(mask_games, df["airOutsYTD"] / df["batter_game_num"], 0.0)

    dropped_cols = [
        "walksYTD", "ksYTD", "hbpYTD", "ibbYTD",
        "doublesYTD", "triplesYTD", "home_runsYTD",
        "flyoutsYTD", "groundOutsYTD", "lineoutsYTD",
        "popOutsYTD", "airOutsYTD"
    ]
    df = df.drop(columns=dropped_cols)

    print(f"Dropped columns: {dropped_cols}")

    return df


def pitcher_rate_feat(df):
    """
    Compute pitching performance rate features and print dropped columns.
    First-game rows (IP == 0) get MLB league-average rates
    instead of 0.0 so they read as "unknown" not "terrible."
    """
    df = df.copy()
    ip = df["inningsPitchedYTD"]
    gp = df["gamesPitchedYTD"]
    mask_ip = ip > 0
    mask_gp = gp > 0

    # MLB league-average pitcher rates (approximate 2022-2025)
    _LG = {
        "hits_allowed_rate": 1.0, "walks_allowed_rate": 0.35,
        "hr_allowed_rate": 0.12, "batters_faced_per_game": 25.0,
        "doubles_allowed_rate": 0.22, "triples_allowed_rate": 0.02,
        "pitches_per_game": 90.0,
    }

    df["hits_allowed_rate"]      = np.where(mask_ip, df["hits_surrendered_YTD"]       / ip, _LG["hits_allowed_rate"])
    df["walks_allowed_rate"]     = np.where(mask_ip, df["walks_surrendered_YTD"]     / ip, _LG["walks_allowed_rate"])
    df["hr_allowed_rate"]        = np.where(mask_ip, df["home_runs_surrendered_YTD"] / ip, _LG["hr_allowed_rate"])

    df["batters_faced_per_game"] = np.where(mask_gp, df["battersFacedYTD"] / gp, _LG["batters_faced_per_game"])

    df["doubles_allowed_rate"]   = np.where(mask_ip, df["double_surrendered_YTD"]    / ip, _LG["doubles_allowed_rate"])
    df["triples_allowed_rate"]   = np.where(mask_ip, df["triples_surrendered_YTD"]   / ip, _LG["triples_allowed_rate"])

    df["pitches_per_game"]       = np.where(mask_gp, df["numberOfPitchesYTD"] / gp, _LG["pitches_per_game"])

    dropped_cols = [
        "hits_surrendered_YTD", "walks_surrendered_YTD", "home_runs_surrendered_YTD",
        "battersFacedYTD", "double_surrendered_YTD", "triples_surrendered_YTD",
        "numberOfPitchesYTD"
    ]
    df = df.drop(columns=dropped_cols)

    print(f"Dropped columns: {dropped_cols}")

    return df


def build_umpire_krate(pa_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute rolling strikeout rate per home-plate umpire from historical PA data.
    Returns one row per (game_id, plate_umpire_id) with the umpire's K-rate
    going into that game (shifted, no leakage).
    """
    pa = pa_df.copy()
    pa["game_date"] = pd.to_datetime(pa["game_date"])
    pa["_is_k"] = (pa["event"] == "Strikeout").astype(int)

    # Aggregate to game level per umpire
    ump_game = (
        pa.groupby(["game_id", "game_date", "plate_umpire_id"])
        .agg(game_ks=("_is_k", "sum"), game_pa=("event", "count"))
        .reset_index()
        .sort_values(["plate_umpire_id", "game_date"])
    )
    ump_game["game_krate"] = ump_game["game_ks"] / ump_game["game_pa"].replace(0, 1)

    # Rolling 30-game K-rate, shifted so it's pre-game
    ump_game["umpire_krate"] = (
        ump_game.groupby("plate_umpire_id")["game_krate"]
        .transform(lambda x: x.shift(1).rolling(30, min_periods=10).mean())
    )
    # Fill early-career umpires with league average K-rate
    ump_game["umpire_krate"] = ump_game["umpire_krate"].fillna(0.224)

    return ump_game[["game_id", "plate_umpire_id", "umpire_krate"]].drop_duplicates()


def build_ballpark_factor(pa_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute a rolling runs-per-game factor for each venue from historical data.
    Returns one row per (game_id, venue) with the park's scoring tendency
    going into that game (shifted, no leakage).
    """
    pa = pa_df.copy()
    pa["game_date"] = pd.to_datetime(pa["game_date"])

    hit_events = {"Single", "Double", "Triple", "Home Run"}
    pa["_hit"] = pa["event"].isin(hit_events).astype(int)

    # Hits per game at each venue (proxy for run environment)
    venue_game = (
        pa.groupby(["game_id", "game_date", "venue"])
        .agg(game_hits=("_hit", "sum"))
        .reset_index()
        .sort_values(["venue", "game_date"])
    )

    # Rolling 40-game average hits at this venue, shifted
    venue_game["park_hits_factor"] = (
        venue_game.groupby("venue")["game_hits"]
        .transform(lambda x: x.shift(1).rolling(40, min_periods=15).mean())
    )
    # Normalize: divide by league-wide average (~9 hits/game)
    lg_avg = venue_game["game_hits"].mean()
    venue_game["park_hits_factor"] = venue_game["park_hits_factor"] / max(lg_avg, 1)
    # Fill early/new parks with neutral 1.0
    venue_game["park_hits_factor"] = venue_game["park_hits_factor"].fillna(1.0)

    return venue_game[["game_id", "venue", "park_hits_factor"]].drop_duplicates()


def build_rolling_features(pa_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build batter-game rolling stats, pitcher rest days, and pitcher
    recent form from raw PA data.  Every rolling window is pre-game
    shifted (shift(1) before rolling) so no future leakage.

    Returns one row per (game_id, batter_id, is_home) with columns:
        batter_hitrate_3g/5g/7g/14g/30g, batter_krate_3g/5g/7g/14g/30g,
        batter_krate_ewm10,
        batter_trend (= 7g hitrate - 30g hitrate),
        rolling30_vs_LHP, rolling30_vs_RHP,
        games_last_7d, opp_pitcher_rest_days,
        opp_p_hitrate_3g, opp_p_hitrate_7g, opp_p_hitrate_ewm10
    The 3g/5g windows use min_periods=1 for early-season coverage; the
    7/14/30g windows use min_periods=3 (unchanged) so they don't fire on
    fewer than 3 observations.
    """
    pa = pa_df.copy()
    pa["game_date"] = pd.to_datetime(pa["game_date"])

    hit_events = {"Single", "Double", "Triple", "Home Run"}
    # Non-AB plate appearances per MLB official scoring.
    non_ab_events = {"Walk", "Intent Walk", "Hit By Pitch",
                     "Sac Fly", "Sac Bunt", "Sac Fly Double Play",
                     "Catcher Interference"}
    # Baserunner / non-PA events that StatsAPI lists under the batter row but
    # which aren't actual plate appearances (PA didn't end at the bat).
    non_pa_events = {"Caught Stealing 2B", "Caught Stealing 3B", "Caught Stealing Home",
                     "Pickoff 1B", "Pickoff 2B", "Pickoff 3B",
                     "Pickoff Caught Stealing 2B", "Pickoff Caught Stealing 3B",
                     "Pickoff Caught Stealing Home",
                     "Pickoff Error 1B", "Pickoff Error 3B",
                     "Stolen Base 2B", "Stolen Base 3B",
                     "Wild Pitch", "Balk", "Runner Out", "Game Advisory"}
    pa["_hit"] = pa["event"].isin(hit_events).astype(int)
    pa["_k"]   = (pa["event"] == "Strikeout").astype(int)
    # An AB is a real PA (not a baserunner event) and not a walk / HBP / sac /
    # catcher-interference. Used as the denominator for batting-average style
    # rolling rates so the displayed value matches users' baseball intuition.
    pa["_ab"]  = (~pa["event"].isin(non_ab_events | non_pa_events)).astype(int)

    # ── Batter-game aggregation ──
    bg = (
        pa.groupby(["game_id", "game_date", "batter_id", "is_home"])
        .agg(
            pa_count=("event", "count"),
            hits=("_hit", "sum"),
            ks=("_k", "sum"),
            lineup=("lineup", "first"),
        )
        .reset_index()
        .sort_values(["batter_id", "game_date"])
    )
    bg["hit_rate"] = bg["hits"] / bg["pa_count"].replace(0, 1)

    # ── Platoon splits: rolling 30g batting average vs LHP / RHP ──
    # True BA = sum(hits) / sum(ABs) over the trailing 30 hand-specific games.
    # Earlier versions computed `transform('mean')` on per-game (hits/PAs)
    # ratios — which was neither BA nor a proper rate (small-sample 1-PA
    # walk-only games got equal weight to 4-PA full games, and the denominator
    # included walks/HBP/sacs). The display shows this as ".XXX vs RHP" so it
    # needs to read as a baseball average, not a per-game ratio.
    #
    # ffill rationale: only games where the batter faced this hand contribute
    # to the rolling window. Days the batter didn't face the hand inherit the
    # most recent value instead of getting fillna(0)'d to a fake .000 (bug
    # fixed 2026-04-28 — corrupted ~50% of vs_LHP and ~27% of vs_RHP in the
    # rolling_latest snapshot).
    bg = bg.sort_values(["batter_id", "game_date"])
    for hand in ("L", "R"):
        hand_pa = pa[pa["pitcher_hand"] == hand]
        hand_bg = (
            hand_pa.groupby(["game_id", "game_date", "batter_id"], as_index=False)
            .agg(hits_vs=("_hit", "sum"), ab_vs=("_ab", "sum"))
            .sort_values(["batter_id", "game_date"])
        )
        hits_30 = (
            hand_bg.groupby("batter_id")["hits_vs"]
                   .transform(lambda x: x.shift(1).rolling(30, min_periods=5).sum())
        )
        ab_30 = (
            hand_bg.groupby("batter_id")["ab_vs"]
                   .transform(lambda x: x.shift(1).rolling(30, min_periods=5).sum())
        )
        hand_bg[f"rolling30_vs_{hand}HP"] = hits_30 / ab_30.replace(0, np.nan)
        bg = bg.merge(
            hand_bg[["game_id", "batter_id", f"rolling30_vs_{hand}HP"]],
            on=["game_id", "batter_id"], how="left"
        )
        bg[f"rolling30_vs_{hand}HP"] = (
            bg.groupby("batter_id")[f"rolling30_vs_{hand}HP"].ffill()
        )

    # ── Rolling windows (pre-game shifted) ──
    for window in (7, 14, 30):
        bg[f"batter_hitrate_{window}g"] = (
            bg.groupby("batter_id")["hit_rate"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=3).mean())
        )
        bg[f"batter_krate_{window}g"] = (
            bg.groupby("batter_id")["ks"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=3).mean())
        ) / bg["pa_count"].replace(0, 1)

    # Short-window streak / slump signals. min_periods=1 so early-season
    # batters get values immediately (intentional — the noise is acceptable
    # because the model can weight against it via the longer windows).
    for window in (3, 5):
        bg[f"batter_hitrate_{window}g"] = (
            bg.groupby("batter_id")["hit_rate"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )
        bg[f"batter_krate_{window}g"] = (
            bg.groupby("batter_id")["ks"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        ) / bg["pa_count"].replace(0, 1)

    # Exponentially-weighted K-rate. Halflife=10 games — recent games count
    # more but older games still contribute with decaying weight, balancing
    # "hot right now" with "who is this batter really". Same shifted/divided-
    # by-today's-pa_count convention as the fixed windows above so the
    # consensus selector compares them on equal footing.
    bg["batter_krate_ewm10"] = (
        bg.groupby("batter_id")["ks"]
          .transform(lambda x: x.shift(1).ewm(halflife=10, adjust=False).mean())
    ) / bg["pa_count"].replace(0, 1)

    # Trend: positive => heating up vs season baseline, negative => cooling.
    bg["batter_trend"] = bg["batter_hitrate_7g"] - bg["batter_hitrate_30g"]

    # ── Rolling lineup position (added 2026-05-01) ──
    # `lineup_avg_*g` capture "where this batter typically hits" — a regular
    # #2 hitter is a different player profile than a regular #7 hitter, even
    # on a day they happen to share the same slot. `lineup_delta` flags
    # day-to-day movement: positive = moved UP vs the 7g average.
    # Pre-game shifted; min_periods=2 (7g) and 3 (14g) so we don't fire on
    # a single observation. Cold-start cells fillna(0) at output time below.
    bg["lineup_avg_7g"] = (
        bg.groupby("batter_id")["lineup"]
          .transform(lambda x: x.shift(1).rolling(7, min_periods=2).mean())
    )
    bg["lineup_avg_14g"] = (
        bg.groupby("batter_id")["lineup"]
          .transform(lambda x: x.shift(1).rolling(14, min_periods=3).mean())
    )
    bg["lineup_delta"] = bg["lineup_avg_7g"] - bg["lineup"]

    # ── Batter games in last 7 calendar days ──
    bg["_one"] = 1
    bg["games_last_7d"] = (
        bg.set_index("game_date")
        .groupby("batter_id")["_one"]
        .transform(lambda x: x.shift(1).rolling("7D").sum())
        .fillna(0)
        .values
    )
    bg = bg.drop(columns=["_one"])

    # ── Pitcher rest days ──
    starters = (
        pa.groupby(["game_id", "game_date"])
        .agg(home_starter=("home_starter_id", "first"),
             away_starter=("away_starter_id", "first"))
        .reset_index()
    )
    home_starts = starters[["game_date", "home_starter"]].rename(columns={"home_starter": "pitcher_id"})
    away_starts = starters[["game_date", "away_starter"]].rename(columns={"away_starter": "pitcher_id"})
    all_starts = pd.concat([home_starts, away_starts]).drop_duplicates().sort_values(["pitcher_id", "game_date"])
    all_starts["days_rest"] = (
        all_starts.groupby("pitcher_id")["game_date"].diff().dt.days.fillna(999).clip(upper=30)
    )

    bg = bg.merge(starters[["game_id", "home_starter", "away_starter"]], on="game_id", how="left")
    bg["facing_starter"] = np.where(bg["is_home"] == 1, bg["away_starter"], bg["home_starter"])
    bg = bg.merge(
        all_starts[["game_date", "pitcher_id", "days_rest"]].rename(
            columns={"pitcher_id": "facing_starter", "days_rest": "opp_pitcher_rest_days"}
        ),
        on=["game_date", "facing_starter"], how="left"
    )
    bg["opp_pitcher_rest_days"] = bg["opp_pitcher_rest_days"].fillna(5).clip(upper=30)

    # ── Opposing pitcher rolling hit rate ──
    pitcher_game = (
        pa.groupby(["game_id", "game_date", "pitcher_id"])
        .agg(hits_allowed=("_hit", "sum"), pa_faced=("event", "count"))
        .reset_index()
    )
    starter_ids = set(starters["home_starter"]) | set(starters["away_starter"])
    pitcher_game = pitcher_game[pitcher_game["pitcher_id"].isin(starter_ids)]
    pitcher_game = pitcher_game.sort_values(["pitcher_id", "game_date"])
    pitcher_game["p_hits_rate"] = pitcher_game["hits_allowed"] / pitcher_game["pa_faced"].replace(0, 1)

    for window in (3, 7):
        pitcher_game[f"p_hitrate_{window}g"] = (
            pitcher_game.groupby("pitcher_id")["p_hits_rate"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=2).mean())
        )

    # Exponentially-weighted version of the 3g/7g, mirroring `batter_krate_ewm10`
    # above. Halflife=10 starts. Lets the consensus selector compare a
    # temporally-weighted recency signal against the fixed-window 3g/7g (which
    # are 0.82 correlated with each other and individually rank low in the
    # current model). Same shifted convention to avoid leakage.
    pitcher_game["p_hitrate_ewm10"] = (
        pitcher_game.groupby("pitcher_id")["p_hits_rate"]
        .transform(lambda x: x.shift(1).ewm(halflife=10, adjust=False).mean())
    )

    bg = bg.merge(
        pitcher_game[["game_id", "pitcher_id",
                      "p_hitrate_3g", "p_hitrate_7g", "p_hitrate_ewm10"]].rename(
            columns={"pitcher_id": "facing_starter",
                      "p_hitrate_3g": "opp_p_hitrate_3g",
                      "p_hitrate_7g": "opp_p_hitrate_7g",
                      "p_hitrate_ewm10": "opp_p_hitrate_ewm10"}
        ),
        on=["game_id", "facing_starter"], how="left"
    )

    # ── Select output columns ──
    out_cols = [
        "game_id", "game_date", "batter_id", "is_home",
        "batter_hitrate_3g", "batter_hitrate_5g",
        "batter_hitrate_7g", "batter_hitrate_14g", "batter_hitrate_30g",
        "batter_krate_3g", "batter_krate_5g",
        "batter_krate_7g", "batter_krate_14g", "batter_krate_30g",
        "batter_krate_ewm10",
        "batter_trend",
        "lineup_avg_7g", "lineup_avg_14g", "lineup_delta",
        "rolling30_vs_LHP", "rolling30_vs_RHP",
        "games_last_7d", "opp_pitcher_rest_days",
        "opp_p_hitrate_3g", "opp_p_hitrate_7g", "opp_p_hitrate_ewm10",
    ]
    result = bg[[c for c in out_cols if c in bg.columns]].copy()
    # Fillna(0) for every column EXCEPT the batter platoon rolling
    # features. Cold-start NaN must survive into `rolling_latest.parquet`
    # so the BTS Picks display + heatmap (via `load_batter_rolling_lookup`
    # in predict_hits.py) can render "—" for batters with no LHP/RHP
    # history rather than a misleading ".000" sentinel. The downstream
    # `merge_ytd_data` calls in run_pipeline.py still fillna(0) on these
    # columns when they merge into mlb_ts.parquet and mlbStats_predict.parquet,
    # so the model's training and inference paths are unchanged.
    preserve_nan_cols = {"rolling30_vs_LHP", "rolling30_vs_RHP"}
    fill_cols = [c for c in result.columns if c not in preserve_nan_cols]
    result[fill_cols] = result[fill_cols].fillna(0)

    print(f"Rolling features: {result.shape}")
    return result


def build_pitcher_platoon_rolling(pa_df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-pitcher-game rolling 30-game hit rate allowed against LHB and RHB.
    Mirrors the batter-side `rolling30_vs_LHP/RHP` pattern in
    `build_rolling_features` — pre-game shifted, min_periods=5, restricted
    to starting pitchers.

    Returns a frame at (game_id, game_date, pitcher_id) grain with columns
        opp_p_hitrate_30g_vs_LHB, opp_p_hitrate_30g_vs_RHB
    Caller merges onto the training frame by (game_id, pitcher_id) and
    derives a latest-per-pitcher snapshot for the today-prediction step.
    """
    pa = pa_df.copy()
    pa["game_date"] = pd.to_datetime(pa["game_date"])
    hit_events = {"Single", "Double", "Triple", "Home Run"}
    non_ab_events = {"Walk", "Intent Walk", "Hit By Pitch",
                     "Sac Fly", "Sac Bunt", "Sac Fly Double Play",
                     "Catcher Interference"}
    non_pa_events = {"Caught Stealing 2B", "Caught Stealing 3B", "Caught Stealing Home",
                     "Pickoff 1B", "Pickoff 2B", "Pickoff 3B",
                     "Pickoff Caught Stealing 2B", "Pickoff Caught Stealing 3B",
                     "Pickoff Caught Stealing Home",
                     "Pickoff Error 1B", "Pickoff Error 3B",
                     "Stolen Base 2B", "Stolen Base 3B",
                     "Wild Pitch", "Balk", "Runner Out", "Game Advisory"}
    pa["_hit"] = pa["event"].isin(hit_events).astype(int)
    pa["_ab"]  = (~pa["event"].isin(non_ab_events | non_pa_events)).astype(int)

    starters = (
        pa.groupby(["game_id", "game_date"])
        .agg(home_starter=("home_starter_id", "first"),
             away_starter=("away_starter_id", "first"))
        .reset_index()
    )
    starter_ids = set(starters["home_starter"]) | set(starters["away_starter"])

    # Spine of every starter-game so we can left-merge each handedness's
    # rolling series and preserve games where a pitcher faced 0 of one side.
    pg_spine = (
        pa[pa["pitcher_id"].isin(starter_ids)]
        .groupby(["game_id", "game_date", "pitcher_id"], as_index=False)
        .size()
        .drop(columns="size")
    )

    pg_spine = pg_spine.sort_values(["pitcher_id", "game_date"])
    for hand in ("L", "R"):
        hand_pa = pa[(pa["bat_side"] == hand) & pa["pitcher_id"].isin(starter_ids)]
        hand_pg = (
            hand_pa.groupby(["game_id", "game_date", "pitcher_id"], as_index=False)
            .agg(hits_vs=("_hit", "sum"), ab_vs=("_ab", "sum"))
            .sort_values(["pitcher_id", "game_date"])
        )
        hits_30 = (
            hand_pg.groupby("pitcher_id")["hits_vs"]
                   .transform(lambda x: x.shift(1).rolling(30, min_periods=5).sum())
        )
        ab_30 = (
            hand_pg.groupby("pitcher_id")["ab_vs"]
                   .transform(lambda x: x.shift(1).rolling(30, min_periods=5).sum())
        )
        # True BA-allowed: sum(hits)/sum(ABs) over trailing 30 starts. Same
        # rationale as the batter-side change — display shows ".XXX vs LHB"
        # which reads as a baseball average; the prior `mean(per-game ratio)`
        # was neither BA nor a proper rate.
        hand_pg[f"opp_p_hitrate_30g_vs_{hand}HB"] = hits_30 / ab_30.replace(0, np.nan)
        pg_spine = pg_spine.merge(
            hand_pg[["game_id", "pitcher_id", f"opp_p_hitrate_30g_vs_{hand}HB"]],
            on=["game_id", "pitcher_id"], how="left",
        )
        # Forward-fill per pitcher so starts where this hand wasn't faced
        # inherit the prior rolling value instead of staying NaN.
        pg_spine[f"opp_p_hitrate_30g_vs_{hand}HB"] = (
            pg_spine.groupby("pitcher_id")[f"opp_p_hitrate_30g_vs_{hand}HB"].ffill()
        )

    print(f"Pitcher platoon rolling: {pg_spine.shape}")
    return pg_spine


def build_bullpen_hitrate_rolling(
    pa_df: pd.DataFrame, pitcher_ytd: pd.DataFrame,
) -> pd.DataFrame:
    """
    Per-team rolling 30-game bullpen hit rate allowed. Display-only context
    for the BTS Picks output: "if my pick goes 0-for vs the starter, how
    hittable is the opposing bullpen behind him?"

    A PA is "bullpen" if pitcher_id != that pitcher's own team's starter for
    the day. The pitcher's team is resolved per-game from `pitcher_ytd`'s
    (game_date, pitcher_id) → pitcher_team_id mapping (handles in-season
    trades — ~10% of pitchers change teams within a season).

    Returns one row per (team_id, game_date, game_id) with
        bullpen_hitrate_30g
    pre-game shifted, min_periods=10. Caller persists the latest-per-team
    snapshot for the today-prediction step.
    """
    pa = pa_df.copy()
    pa["game_date"] = pd.to_datetime(pa["game_date"])
    hit_events = {"Single", "Double", "Triple", "Home Run"}
    pa["_hit"] = pa["event"].isin(hit_events).astype("int16")

    # The pitcher's OWN team's starter that day. Note that
    # filter_starting_pitchers uses the *opposing* starter (relative to the
    # batter); here we want the pitcher's own starter to flag him as relief.
    own_starter = np.where(pa["is_home"] == 0,
                           pa["home_starter_id"],
                           pa["away_starter_id"])
    pa["_is_bullpen"] = (pa["pitcher_id"] != own_starter).astype("int8")
    bp = pa[pa["_is_bullpen"] == 1].copy()

    # Attach pitcher team via per-game-date YTD lookup (per-game, not
    # per-season, so trades resolve correctly).
    ytd = pitcher_ytd[["game_date", "pitcher_id", "pitcher_team_id"]].copy()
    ytd["game_date"] = pd.to_datetime(ytd["game_date"])
    bp = bp.merge(ytd, on=["game_date", "pitcher_id"], how="left")
    bp = bp.dropna(subset=["pitcher_team_id"])
    bp["pitcher_team_id"] = bp["pitcher_team_id"].astype("int32")

    # Per-team-game bullpen tallies
    tg = (bp.groupby(["pitcher_team_id", "game_date", "game_id"], as_index=False)
            .agg(bp_hits=("_hit", "sum"), bp_pa=("_hit", "count")))
    tg = tg.sort_values(["pitcher_team_id", "game_date", "game_id"])

    rolling = tg.groupby("pitcher_team_id")[["bp_hits", "bp_pa"]].transform(
        lambda x: x.shift(1).rolling(30, min_periods=10).sum()
    )
    tg["bullpen_hitrate_30g"] = rolling["bp_hits"] / rolling["bp_pa"]

    out = (tg[["game_id", "game_date", "pitcher_team_id", "bullpen_hitrate_30g"]]
             .rename(columns={"pitcher_team_id": "team_id"}))
    print(f"Bullpen rolling: {out.shape}")
    return out


# Out-event taxonomy used by `build_starter_avg_ip` to recover IP from the
# per-PA event field. Counts the official outs each event records (PA-level —
# pickoffs and caught stealings have their own rows in `mlbStats.parquet`).
# Unlisted events default to 0 outs (hits, walks, HBP, errors, fielder's choice
# advancements, balks, stolen bases, wild pitches, catcher interference,
# game advisories).
_OUT_EVENTS_1 = frozenset({
    "Strikeout", "Groundout", "Flyout", "Lineout", "Pop Out", "Forceout",
    "Sac Fly", "Sac Bunt", "Bunt Groundout", "Bunt Pop Out", "Bunt Lineout",
    "Field Out", "Fielders Choice Out", "Runner Out",
    "Caught Stealing 2B", "Caught Stealing 3B", "Caught Stealing Home",
    "Pickoff 1B", "Pickoff 2B", "Pickoff 3B",
    "Pickoff Caught Stealing 2B", "Pickoff Caught Stealing 3B",
    "Pickoff Caught Stealing Home",
})
_OUT_EVENTS_2 = frozenset({
    "Grounded Into DP", "Double Play",
    "Strikeout Double Play", "Sac Fly Double Play",
})
_OUT_EVENTS_3 = frozenset({"Triple Play"})


# Hit-event set + blowup threshold for the per-start volatility features in
# `build_starter_avg_ip`. The 8-hit threshold matches the empirical analysis
# that selected blowup_rate_10 as a candidate feature: full-history baseline
# is ~13% of starts, leaving enough density per pitcher for the rolling
# average to vary meaningfully without saturating at 0.
_HIT_EVENTS_FOR_STARTER = frozenset({"Single", "Double", "Triple", "Home Run"})
_BLOWUP_HITS_MIN = 8


def build_starter_avg_ip(pa_df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-pitcher rolling starter-only metrics, all shifted pre-game:

        opp_starter_avg_ip      30-start avg IP. Existing feature — pairs
                                with `opp_bullpen_hitrate_30g` to model how
                                much of the game the batter spends facing
                                the starter vs the bullpen.

        hits_per_start_std_10   10-start std of hits allowed per start.
                                Orthogonal to existing pitcher rolling
                                features (r<0.13 with every `opp_p_hitrate_*g`
                                and `hits_allowed_rate`) — encodes
                                boom/bust regime, not the level of hits.

        blowup_rate_10          10-start share of starts with ≥8 hits
                                allowed (tail-risk). Half-redundant with
                                the per-PA rolling rates (r≈0.5 with
                                `opp_p_hitrate_7g`) but adds the tail
                                shape the means don't.

    IP is recovered from the per-PA `event` column via `_OUT_EVENTS_*`
    constants above (1/2/3-out events). Hits are recovered the same way
    via `_HIT_EVENTS_FOR_STARTER`. min_periods=5 starts so cold-start
    rookies don't fire on a single observation.

    Returns one row per (pitcher_id, game_id, game_date) with all three
    feature columns.
    """
    pa = pa_df.copy()
    pa["game_date"] = pd.to_datetime(pa["game_date"])

    # Identify the starter for the team that's pitching in each PA. When the
    # batter is home, the pitcher is from the away team → away_starter_id.
    own_starter = np.where(pa["is_home"] == 1,
                           pa["away_starter_id"],
                           pa["home_starter_id"])
    sp = pa[pa["pitcher_id"] == own_starter].copy()

    # Outs per PA from the event taxonomy.
    sp["_outs"] = 0
    sp.loc[sp["event"].isin(_OUT_EVENTS_1), "_outs"] = 1
    sp.loc[sp["event"].isin(_OUT_EVENTS_2), "_outs"] = 2
    sp.loc[sp["event"].isin(_OUT_EVENTS_3), "_outs"] = 3
    # Per-PA hit flag (Single/Double/Triple/HR). Sums to total hits allowed
    # in the start at the per-game aggregation below.
    sp["_hit"] = sp["event"].isin(_HIT_EVENTS_FOR_STARTER).astype("int8")

    pg = (sp.groupby(["pitcher_id", "game_id", "game_date"], as_index=False)
            .agg(outs_recorded=("_outs", "sum"),
                 hits=("_hit", "sum")))
    pg["ip"] = pg["outs_recorded"] / 3.0
    pg["blowup8"] = (pg["hits"] >= _BLOWUP_HITS_MIN).astype("int8")
    pg = pg.sort_values(["pitcher_id", "game_date", "game_id"])

    g = pg.groupby("pitcher_id")
    pg["opp_starter_avg_ip"] = g["ip"].transform(
        lambda x: x.shift(1).rolling(30, min_periods=5).mean()
    )
    pg["hits_per_start_std_10"] = g["hits"].transform(
        lambda x: x.shift(1).rolling(10, min_periods=5).std()
    )
    pg["blowup_rate_10"] = g["blowup8"].transform(
        lambda x: x.shift(1).rolling(10, min_periods=5).mean()
    )

    out = pg[["game_id", "game_date", "pitcher_id",
              "opp_starter_avg_ip", "hits_per_start_std_10", "blowup_rate_10"]]
    print(f"Starter rolling (IP + volatility): {out.shape}")
    return out


def validate_data(batter_df, final_stats_df):
    """
    Check for NaN/Inf, constant features, missing batter_ids,
    and ensure game_date columns are datetime.date.
    """
    # NaN and Inf counts
    total_nan = batter_df.isna().sum().sum()
    numeric_df = batter_df.select_dtypes(include=[np.number])
    total_inf = np.isinf(numeric_df.values).sum()
    print(f"Checking for NaN/Inf: NaN={total_nan}, Inf={total_inf}")

    if total_nan > 0:
        nan_cols = batter_df.columns[batter_df.isna().any()].tolist()
        print(f"Columns with NaN: {nan_cols}")

    # Constant features
    nunique = batter_df.nunique()
    constant_features = nunique[nunique == 1].index.tolist()
    for col, count in batter_df[constant_features].iloc[0].items():
        print(f"Constant feature {col}: value={count}")
    print(f"Total constant features: {len(constant_features)}")

    # Missing batter_ids
    existing = set(batter_df["batter_id"].unique())
    all_ids = set(final_stats_df["batter_id"].unique())
    missing = all_ids - existing
    if missing:
        print(f"Missing batter_ids ({len(missing)}): {list(missing)[:5]}")
    else:
        print("No missing batter_ids.")

    # Convert game_date to datetime.date if there are missing values
    for name, df in [("Final_mlbStats", final_stats_df), ("Final_batterYTD", batter_df)]:
        if df.isnull().values.any() and "game_date" in df.columns:
            print(f"Converting game_date in {name} to datetime.date")
            df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce").dt.date
        else:
            print(f"No missing values in {name}.")


def load_batter_ytd(schedule, parquet_path, max_workers):
    df = batter_ytd_data(schedule, parquet_path, max_workers)
    return df.sort_values(["game_date", "game_id", "batter_id"]).reset_index(drop=True)


def get_common_batters(main_df, ytd_df):
    return set(main_df["batter_id"]) & set(ytd_df["batter_id"])

def get_common_pitchers(main_df, ytd_df):
    return set(main_df["pitcher_id"]) & set(ytd_df["pitcher_id"])

def get_common_matchups(main_df, ytd_df):
    return set(main_df["batter_pitcher_matchup"]) & set(ytd_df["batter_pitcher_matchup"])

def ensure_date_col(df: pd.DataFrame, col: str) -> None:
    df[col] = pd.to_datetime(df[col], errors="coerce").dt.date

def ensure_columns(df: pd.DataFrame, cols: list[str], df_name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{df_name} missing columns: {missing}")


def merge_ytd_data(
    main_df: pd.DataFrame,
    ytd_df: pd.DataFrame,
    keys: list[str],
    df_label: str,
    fill_value: int = 0
) -> pd.DataFrame:
    # Confirm required keys
    ensure_columns(main_df, keys, "main_df")
    ensure_columns(ytd_df, keys, df_label)

    # Drop duplicates for safe merge
    ytd_unique = ytd_df.drop_duplicates(subset=keys)

    # Ensure consistent key dtypes. When both sides are numeric, harmonize
    # on nullable Int64 — the predict-only path can hand us float64 ids
    # (NaN-promoted columns from `today_mlb_data` when a starter is TBD),
    # and a naive cast-to-string emits "608566.0" on the float side vs
    # "608566" on the int side, silently breaking every join. Falling back
    # to StringDtype only for non-numeric keys (e.g. `batter_pitcher_matchup`).
    for col in keys:
        if main_df[col].dtype == ytd_unique[col].dtype:
            continue
        m_numeric = pd.api.types.is_numeric_dtype(main_df[col])
        y_numeric = pd.api.types.is_numeric_dtype(ytd_unique[col])
        if m_numeric and y_numeric:
            main_df[col]    = pd.to_numeric(main_df[col],    errors="coerce").astype("Int64")
            ytd_unique[col] = pd.to_numeric(ytd_unique[col], errors="coerce").astype("Int64")
        else:
            main_df[col]    = main_df[col].astype("string")
            ytd_unique[col] = ytd_unique[col].astype("string")

    # Merge
    merged = main_df.merge(
        ytd_unique,
        on=keys,
        how="left",
        validate="many_to_one"
    )

    # Identify the YTD columns (all columns in ytd_df except the keys)
    ytd_cols = [c for c in ytd_df.columns if c not in keys]

    # Fill missing values in numeric columns only
    for col in ytd_cols:
        if pd.api.types.is_numeric_dtype(merged[col]):
            merged[col] = merged[col].fillna(fill_value)

    return merged


# ======================================================================
#  F5 (First-5-Innings) score scraper
# ======================================================================

def _fetch_one_f5(game_entry: dict) -> dict | None:
    """
    Fetch linescore for one game and compute F5 (first 5 innings) scores.
    Returns None for games with fewer than 5 complete innings
    (rain-shortened, suspended, etc.).
    """
    game_id = game_entry["game_id"]
    game_date = game_entry["game_date"]
    try:
        game_json = statsapi.get("game", {"gamePk": game_id})
        gd = game_json["gameData"]
        ld = game_json["liveData"]
        ls = ld["linescore"]
        bs = ld["boxscore"]

        innings = ls.get("innings", [])
        if len(innings) < 5:
            return None

        # Verify innings 1-5 all have runs data for both sides
        for i in range(5):
            inn = innings[i]
            if "runs" not in inn.get("away", {}) or "runs" not in inn.get("home", {}):
                return None

        away_f5 = sum(innings[i]["away"]["runs"] for i in range(5))
        home_f5 = sum(innings[i]["home"]["runs"] for i in range(5))
        away_final = ls.get("teams", {}).get("away", {}).get("runs", 0)
        home_final = ls.get("teams", {}).get("home", {}).get("runs", 0)

        # Team info
        home_team = gd["teams"]["home"]
        away_team = gd["teams"]["away"]

        # Starters
        home_starter = bs["teams"]["home"]["pitchers"][0] if bs["teams"]["home"]["pitchers"] else None
        away_starter = bs["teams"]["away"]["pitchers"][0] if bs["teams"]["away"]["pitchers"] else None

        # Venue / weather
        w = gd.get("weather", {})
        dt_info = gd.get("datetime", {})

        return {
            "game_id":          game_id,
            "game_date":        game_date,
            "home_team_id":     home_team["id"],
            "home_team_name":   home_team["name"],
            "away_team_id":     away_team["id"],
            "away_team_name":   away_team["name"],
            "home_starter_id":  home_starter,
            "away_starter_id":  away_starter,
            "home_f5_runs":     home_f5,
            "away_f5_runs":     away_f5,
            "home_final_runs":  home_final,
            "away_final_runs":  away_final,
            "venue":            gd.get("venue", {}).get("name", ""),
            "day_night":        dt_info.get("dayNight", ""),
            "temp":             w.get("temp", ""),
            "wind":             w.get("wind", ""),
            "condition":        w.get("condition", ""),
        }
    except Exception as e:
        logger.warning(f"F5 fetch failed for game {game_id}: {e}")
        return None


def fetch_f5_scores(
    master_schedule: list[dict],
    output_path: Path,
    max_workers: int = 16,
) -> pd.DataFrame:
    """
    Build or incrementally update a parquet of F5 (first-5-inning) scores.
    Skips games with <5 complete innings.
    """
    if output_path.exists():
        df_existing = pd.read_parquet(output_path)
        existing_ids = set(df_existing["game_id"])
        games_to_fetch = [g for g in master_schedule if g["game_id"] not in existing_ids]
        print(f"F5 scores: {len(df_existing)} cached, {len(games_to_fetch)} new to fetch")
    else:
        df_existing = pd.DataFrame()
        games_to_fetch = list(master_schedule)
        print(f"F5 scores: no cache, fetching all {len(games_to_fetch)} games")

    if not games_to_fetch:
        print("F5 scores up to date.")
        return df_existing

    rows = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch_one_f5, g) for g in games_to_fetch]
        for idx, fut in enumerate(as_completed(futures), 1):
            result = fut.result()
            if result is not None:
                rows.append(result)
            if idx % 500 == 0 or idx == len(games_to_fetch):
                print(f"  F5 progress: {idx}/{len(games_to_fetch)} fetched, {len(rows)} valid")

    df_new = pd.DataFrame(rows)
    if df_new.empty:
        print("No new F5 data.")
        return df_existing

    df_all = pd.concat([df_existing, df_new], ignore_index=True)
    df_all = df_all.drop_duplicates(subset=["game_id"], keep="last")
    df_all = df_all.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    df_all.to_parquet(output_path, index=False)
    print(f"F5 scores: saved {len(df_all)} games to {output_path}")
    return df_all