#!/usr/bin/env python3
"""
early_games.py — Quick-glance tool for today's early MLB slate.

Groups today's games into EARLY (before 4:00 PM MT) and MAIN (4:00 PM+).
For each early game, checks whether either team's active roster contains a
batter from a daily-cached Statcast xwOBA top-30 watchlist — regardless of
whether lineups are posted. Lineup-posted status is shown as a note only.
Independent of run_pipeline.py — no model, no features, no predictions.

Usage:
    python py/early_games.py              # today
    python py/early_games.py 2026-04-22   # specific date
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
import statsapi
from zoneinfo import ZoneInfo

MT = ZoneInfo("America/Denver")
DATA = Path(__file__).resolve().parent.parent / "data"
CUTOFF_HOUR = 16  # early = strictly before 4:00 PM MT
WATCHLIST_SIZE = 30
MIN_PA = 50


def _flip_name(name_rev: str) -> str:
    parts = name_rev.split(", ", 1)
    return f"{parts[1]} {parts[0]}" if len(parts) == 2 else name_rev


def load_watchlist(target_date: str) -> pd.DataFrame:
    """Top-N batters by Statcast xwOBA for the season of target_date.
    Cached per-day to data/watchlist_YYYY-MM-DD.parquet."""
    cache = DATA / f"watchlist_{target_date}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    from pybaseball import statcast_batter_expected_stats

    year = int(target_date[:4])
    df = statcast_batter_expected_stats(year, minPA=MIN_PA)
    top = (
        df.sort_values("est_woba", ascending=False)
        .head(WATCHLIST_SIZE)
        .rename(columns={"last_name, first_name": "name_rev", "est_woba": "xwoba"})
        .copy()
    )
    top["name"] = top["name_rev"].map(_flip_name)

    # K-rate comes from local YTD cache (statcast xw-stats table doesn't carry K%).
    ytd_path = DATA / "mlbStats_batterYTD.parquet"
    if ytd_path.exists():
        ytd = pd.read_parquet(ytd_path)
        latest = ytd.sort_values("game_date").groupby("batter_id", as_index=False).tail(1)
        pa = latest[["at_batsYTD", "walksYTD", "hbpYTD", "sacBuntsYTD"]].sum(axis=1)
        latest = latest.assign(k_rate=latest["ksYTD"] / pa.where(pa > 0))
        top = top.merge(
            latest[["batter_id", "k_rate"]],
            left_on="player_id",
            right_on="batter_id",
            how="left",
        )
    else:
        top["k_rate"] = pd.NA

    top = top[["player_id", "name", "xwoba", "k_rate"]]

    # Evict stale caches so the data dir doesn't accumulate daily files.
    for old in DATA.glob("watchlist_*.parquet"):
        if old.name != cache.name:
            try:
                old.unlink()
            except OSError:
                pass

    top.to_parquet(cache, index=False)
    return top


def get_schedule(target_date: str) -> list[dict]:
    r = statsapi.get("schedule", {
        "sportId": 1,
        "date": target_date,
        "hydrate": "team",
    })
    out = []
    for date_entry in r.get("dates", []):
        for g in date_entry.get("games", []):
            t = g["teams"]
            dt = datetime.fromisoformat(g["gameDate"].replace("Z", "+00:00")).astimezone(MT)
            out.append({
                "game_id": g["gamePk"],
                "dt_mt": dt,
                "time_str": dt.strftime("%-I:%M %p"),
                "away_id": str(t["away"]["team"]["id"]),
                "home_id": str(t["home"]["team"]["id"]),
                "away": t["away"]["team"].get("abbreviation") or t["away"]["team"]["name"],
                "home": t["home"]["team"].get("abbreviation") or t["home"]["team"]["name"],
            })
    return sorted(out, key=lambda x: x["dt_mt"])


def load_roster_by_team() -> dict[str, set[int]]:
    """Map team_id (str) -> set of MLBAM player ids on that roster."""
    path = DATA / "roster_master.json"
    roster = json.loads(path.read_text())
    out: dict[str, set[int]] = {}
    for pid_str, info in roster.items():
        tid = info.get("team_id")
        if not tid:
            continue
        try:
            out.setdefault(str(tid), set()).add(int(pid_str))
        except (TypeError, ValueError):
            continue
    return out


def lineup_posted(game_id: int) -> bool:
    try:
        bs = statsapi.get("game_boxscore", {"gamePk": game_id})
    except Exception:
        return False
    n = 0
    for side in ("home", "away"):
        for p in bs.get("teams", {}).get(side, {}).get("players", {}).values():
            if p.get("battingOrder"):
                n += 1
    return n >= 16


def _fmt_xwoba(v: float) -> str:
    return f".{int(round(v * 1000)):03d}"


def _fmt_k(v) -> str:
    if v is None or pd.isna(v):
        return "K% n/a"
    return f"{v * 100:.1f}% K"


def _team_watchlist(team_id: str, rosters: dict[str, set[int]], by_id: dict[int, object]) -> list:
    pids = rosters.get(team_id, set())
    matches = [by_id[p] for p in pids if p in by_id]
    return sorted(matches, key=lambda r: r.xwoba, reverse=True)


def _print_team_block(label: str, matches: list, indent: str = "    ") -> None:
    if not matches:
        print(f"{indent}{label}: no watchlist batters")
        return
    pad = " " * (len(label) + 2)
    for i, r in enumerate(matches):
        prefix = f"{label}: " if i == 0 else pad
        print(f"{indent}{prefix}★ {r.name} ({_fmt_xwoba(r.xwoba)} xwOBA, {_fmt_k(r.k_rate)})")


def main() -> None:
    target = sys.argv[1] if len(sys.argv) > 1 else datetime.now(MT).strftime("%Y-%m-%d")
    header_date = datetime.strptime(target, "%Y-%m-%d").strftime("%B %-d")

    watchlist = load_watchlist(target)
    by_id = {int(r.player_id): r for r in watchlist.itertuples()}
    rosters = load_roster_by_team()

    games = get_schedule(target)
    early = [g for g in games if g["dt_mt"].hour < CUTOFF_HOUR]
    main_slate = [g for g in games if g["dt_mt"].hour >= CUTOFF_HOUR]

    print(f"\nEARLY GAMES — {header_date}\n")

    if not early:
        print("  (no games before 4:00 PM MT)\n")
    else:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = {pool.submit(lineup_posted, g["game_id"]): g["game_id"] for g in early}
            posted_map = {futs[f]: f.result() for f in as_completed(futs)}

        for g in early:
            away_matches = _team_watchlist(g["away_id"], rosters, by_id)
            home_matches = _team_watchlist(g["home_id"], rosters, by_id)
            posted = posted_map.get(g["game_id"], False)

            print(f"  {g['time_str']}  {g['away']} @ {g['home']}")
            _print_team_block(g["away"], away_matches)
            _print_team_block(g["home"], home_matches)
            print(f"    (lineups {'posted' if posted else 'not yet posted'})")
            if away_matches or home_matches:
                tail = "run pipeline now" if posted else "run pipeline when lineups post"
                print(f"    → Worth monitoring — {tail}")
            else:
                print("    → Skip — wait for main slate")
            print()

    if main_slate:
        first_time = main_slate[0]["time_str"]
        noun = "game" if len(main_slate) == 1 else "games"
        print(f"MAIN SLATE: {len(main_slate)} {noun} starting {first_time}+\n")
    else:
        print("MAIN SLATE: (none)\n")


if __name__ == "__main__":
    main()
