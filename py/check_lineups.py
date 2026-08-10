#!/usr/bin/env python3
"""
check_lineups.py — Quick game-status + lineup check for today's MLB games.

Run before the full pipeline to see which games are actionable and
which (postponed / delayed) the prediction pipeline will skip.

Usage:
    python py/check_lineups.py              # today's games
    python py/check_lineups.py 2026-04-05   # specific date

The State column reflects MLB API's `detailedState`:
    LIVE   — game in progress
    FINAL  — game over (Final / Game Over)
    PPD    — postponed (predict pipeline will skip)
    DELAY  — delayed start (predict pipeline still runs)
    SOON   — pre-game / warmup (lineups typically posted)
    POSTED — scheduled, both lineups posted (predict-ready)
    SCHED  — scheduled, no lineups yet
"""

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import statsapi
from zoneinfo import ZoneInfo

MT = ZoneInfo("America/Denver")


# Full team name → 3-letter abbreviation. Mirrors the map in
# run_pipeline.py / bts_dashboard.py so the rendered matchup column
# uses the same codes the user sees elsewhere.
_TEAM_ABBREV = {
    "Arizona Diamondbacks":  "ARI", "Atlanta Braves":       "ATL",
    "Baltimore Orioles":     "BAL", "Boston Red Sox":       "BOS",
    "Chicago Cubs":          "CHC", "Chicago White Sox":    "CWS",
    "Cincinnati Reds":       "CIN", "Cleveland Guardians":  "CLE",
    "Colorado Rockies":      "COL", "Detroit Tigers":       "DET",
    "Houston Astros":        "HOU", "Kansas City Royals":   "KC",
    "Los Angeles Angels":    "LAA", "Los Angeles Dodgers":  "LAD",
    "Miami Marlins":         "MIA", "Milwaukee Brewers":    "MIL",
    "Minnesota Twins":       "MIN", "New York Mets":        "NYM",
    "New York Yankees":      "NYY", "Oakland Athletics":    "OAK",
    "Athletics":             "ATH", "Philadelphia Phillies":"PHI",
    "Pittsburgh Pirates":    "PIT", "San Diego Padres":     "SD",
    "San Francisco Giants":  "SF",  "Seattle Mariners":     "SEA",
    "St. Louis Cardinals":   "STL", "Tampa Bay Rays":       "TB",
    "Texas Rangers":         "TEX", "Toronto Blue Jays":    "TOR",
    "Washington Nationals":  "WSH",
}


def _abbrev(team_name: str) -> str:
    return _TEAM_ABBREV.get(team_name) or (team_name[:3].upper() if team_name else "???")


# Game states that the prediction pipeline cannot meaningfully act on:
# Postponed → game won't be played today. The pipeline skips these
# (see run_pipeline.py:run_predict_step).
SKIPPED_STATES = frozenset({"Postponed", "Cancelled"})

# Game states where boxscore-lineup polling is pointless (lineups
# either don't exist yet or already definitively set by game start).
# Saves N statsapi round-trips per check.
LINEUP_POLL_SKIP_STATES = frozenset({
    "Postponed", "Cancelled", "Delayed", "Delayed Start",
})


def _state_short(detailed_state: str) -> str:
    """Map MLB API `detailedState` to a 1-6 char short code for the
    State column. Unknown states fall through to "?".

    SCHED vs POSTED is resolved in `main()` after the lineup count is
    known — both map to "SCHED" here and POSTED is upgraded when the
    boxscore reports both lineups set.
    """
    s = (detailed_state or "").strip()
    if s == "In Progress" or s.startswith("Manager Challenge"):
        return "LIVE"
    if s in ("Final", "Game Over", "Completed Early"):
        return "FINAL"
    if s in ("Postponed", "Cancelled"):
        return "PPD"
    if s.startswith("Delayed"):           # "Delayed", "Delayed Start"
        return "DELAY"
    if s in ("Pre-Game", "Warmup"):
        return "SOON"
    if s in ("Scheduled", "Preview"):
        return "SCHED"
    return s[:6].upper() or "?"


def _lineup_label(state_short: str, count: int) -> str:
    """Render the right-column label. Format intentionally matches the
    user-spec terminal display — ✓ for actionable, ✗ for incomplete,
    — for non-actionable (postponed / delayed)."""
    if state_short == "PPD":
        return "— Postponed"
    if state_short == "DELAY":
        return "— Delayed"
    if state_short in ("LIVE", "FINAL"):
        return "✓ Both posted"
    # SOON / POSTED / SCHED — driven by lineup count
    if count >= 16:                       # 9 batters × 2 sides
        return "✓ Both posted"
    if count > 0:
        return f"— Partial ({count})"
    return "✗ Not yet"


def get_schedule(target_date: str) -> list[dict]:
    """Fetch today's schedule with probable pitchers + detailedState."""
    r = statsapi.get("schedule", {
        "sportId": 1,
        "date": target_date,
        "hydrate": "probablePitcher,linescore",
    })
    games = []
    for date_entry in r.get("dates", []):
        for g in date_entry.get("games", []):
            teams = g["teams"]
            game_dt = datetime.fromisoformat(g["gameDate"].replace("Z", "+00:00"))
            detailed = g["status"]["detailedState"]
            games.append({
                "game_id":      g["gamePk"],
                "game_time_mt": game_dt.astimezone(MT).strftime("%-I:%M %p"),
                "_sort_dt":     game_dt,        # robust chronological sort
                "detailed":     detailed,
                "state_short":  _state_short(detailed),
                "away":         teams["away"]["team"]["name"],
                "home":         teams["home"]["team"]["name"],
            })
    return sorted(games, key=lambda g: g["_sort_dt"])


def check_lineup(game_id: int) -> int:
    """Return number of batters with batting order set for a game."""
    try:
        bs = statsapi.get("game_boxscore", {"gamePk": game_id})
        count = 0
        for side in ("home", "away"):
            players = bs.get("teams", {}).get(side, {}).get("players", {})
            count += sum(1 for p in players.values() if p.get("battingOrder"))
        return count
    except Exception:
        return 0


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else datetime.now().strftime("%Y-%m-%d")
    print(f"\n  MLB Lineup Check — {target}\n")

    games = get_schedule(target)
    if not games:
        print("  No games scheduled.\n")
        return

    # Fan out boxscore polls only for games where lineups are
    # meaningful to count. PPD / DELAY get rendered without a
    # round-trip — keeps the check fast even when half the slate
    # has a weather hold.
    lineup_counts: dict[int, int] = {}
    pollable = [g for g in games if g["state_short"] not in LINEUP_POLL_SKIP_STATES]
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = {pool.submit(check_lineup, g["game_id"]): g["game_id"]
                for g in pollable}
        for fut in as_completed(futs):
            lineup_counts[futs[fut]] = fut.result()

    # Upgrade SCHED → POSTED for games whose lineups are fully in.
    # PPD / DELAY / LIVE / FINAL are left as-is.
    for g in games:
        if g["state_short"] == "SCHED" and lineup_counts.get(g["game_id"], 0) >= 16:
            g["state_short"] = "POSTED"

    # Render the per-game table — header columns mirror the user spec.
    header = f"  {'Time':<9}  {'State':<6}  {'Matchup':<13}  {'Lineups'}"
    print(header)
    print("  " + "─" * (len(header) - 2))

    n_actionable = 0   # POSTED / LIVE / SOON with full lineups
    n_skipped    = 0   # PPD / Cancelled
    for g in games:
        matchup = f"{_abbrev(g['away'])} @ {_abbrev(g['home'])}"
        count   = lineup_counts.get(g["game_id"], 0)
        label   = _lineup_label(g["state_short"], count)
        if g["detailed"] in SKIPPED_STATES:
            n_skipped += 1
        elif label.startswith("✓"):
            n_actionable += 1
        print(f"  {g['game_time_mt']:<9}  {g['state_short']:<6}  "
              f"{matchup:<13}  {label}")

    total = len(games)
    print()
    print(f"  Summary: {n_actionable}/{total} actionable · "
          f"{n_skipped} skipped (PPD/Cancelled) · "
          f"{total - n_actionable - n_skipped} pending")
    if n_skipped:
        skipped_names = ", ".join(
            f"{_abbrev(g['away'])} @ {_abbrev(g['home'])}"
            for g in games if g["detailed"] in SKIPPED_STATES
        )
        print(f"  Predict pipeline will skip: {skipped_names}")
    print()


if __name__ == "__main__":
    main()
