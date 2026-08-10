"""
BTSmlb daily workflow — single entry point.

Modes:
    python run_pipeline.py                 # DEFAULT: data refresh + score
                                           # + retrain + write
                                           # data/morning_report.html.
                                           # No slate, no dashboard, no
                                           # landscapes, no browser.
    python run_pipeline.py --expected      # Morning prep — the only mode
                                           # that renders the two pitcher
                                           # landscapes: statcast_trends
                                           # + pitcher_landscape_3d, then
                                           # predicts on synthesized
                                           # lineups + dashboard
    python run_pipeline.py --predict-only  # After lineups post: predicts on
                                           # real lineups + dashboard
    python run_pipeline.py --score         # Just re-score (no data fetch /
                                           # retrain)
    python run_pipeline.py --no-retrain    # Data + score (skip retrain).
                                           # For hurried days.
    python run_pipeline.py --retrain-only  # Just retrain the production models.
    python run_pipeline.py --no-open       # Modifier on --expected /
                                           # --predict-only: write static
                                           # HTML, skip Dash server.

Daily flow:
    Morning:  python run_pipeline.py            # data + score + retrain
              python run_pipeline.py --expected # slate + landscapes + dash
    Lineups:  python run_pipeline.py --predict-only
"""
import sys
import argparse
import subprocess
import time
import traceback
from pathlib import Path

# ── project paths ──
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd
import json
from datetime import datetime, timedelta
from pprint import pprint

from scrapers import (
    build_master_schedule,
    build_today_schedule,
    master_mlb_data,
    today_mlb_data,
    apply_pipelines,
    filter_starting_pitchers,
    add_familiarity,
    add_date_features,
    add_lineup_and_hand_matchups,
    add_weather_features,
    tag_opening_day_and_game_number,
    calculate_hit_streaks,
    aggregate_batter_level,
    batter_ytd_data,
    shift_batter_stats,
    pitcher_ytd_data,
    shift_pitcher_ytd_stats_to_pregame,
    add_home_flags_and_matchup,
    calculate_hits,
    calculate_matchup_cumulative_hits,
    batter_rate_feat,
    pitcher_rate_feat,
    merge_ytd_data,
    build_player_lookup,
    is_hit_hr,
    build_rolling_features,
    build_pitcher_platoon_rolling,
    build_bullpen_hitrate_rolling,
    build_starter_avg_ip,
    build_umpire_krate,
    build_ballpark_factor,
)
from statcast import (
    fetch_statcast_incremental,
    build_batter_statcast_rolling,
    build_pitcher_statcast_rolling,
    merge_statcast_features,
    build_statcast_today_snapshots,
    LEAGUE_DEFAULTS_BATTER,
    LEAGUE_DEFAULTS_PITCHER,
)

pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", 1000)

# ── constants ──
SPORT_ID    = 1
MAX_WORKERS = 16
TODAY       = datetime.now()
END_DATE_TOD = TODAY.strftime("%Y-%m-%d")
START_YEAR  = 2022

CACHED            = PROJECT_ROOT / "data" / "schedule_cached.pkl"
MLB_DATA_CACHED   = PROJECT_ROOT / "data" / "mlbStats.parquet"
MLB_DATA_TODAY    = PROJECT_ROOT / "data" / "mlbStats_today.parquet"
MLB_PREDICT       = PROJECT_ROOT / "data" / "mlbStats_predict.parquet"
MLB_PREDICT_EXPECTED = PROJECT_ROOT / "data" / "mlbStats_predict_expected.parquet"
MLB_DATA_TODAY_EXPECTED = PROJECT_ROOT / "data" / "mlbStats_today_expected.parquet"
MLB_TS            = PROJECT_ROOT / "data" / "mlb_ts.parquet"
MLB_ROSTER        = PROJECT_ROOT / "data" / "roster_master.json"
SCHEDULE_TODAY    = PROJECT_ROOT / "data" / "schedule_today.parquet"

BATTER_YTD_PARQUET  = PROJECT_ROOT / "data" / "mlbStats_batterYTD.parquet"
PITCHER_YTD_PARQUET = PROJECT_ROOT / "data" / "mlbStats_pitcherYTD.parquet"

# Statcast
STATCAST_RAW     = PROJECT_ROOT / "data" / "statcast_raw.parquet"
STATCAST_BATTER  = PROJECT_ROOT / "data" / "statcast_batter_rolling.parquet"
STATCAST_PITCHER = PROJECT_ROOT / "data" / "statcast_pitcher_rolling.parquet"
STATCAST_START   = "2022-03-01"

# Lookup snapshots — persisted by the morning full run, consumed by Step 8 in
# both full and --predict-only modes. Small files (one row per batter / matchup
# / umpire / venue), enable Step 8 to run without re-running Steps 1-7.
LOOKUPS_DIR        = PROJECT_ROOT / "data" / "lookups"
HR_LOOKUP          = LOOKUPS_DIR / "hr_lookup.parquet"
STREAK_LOOKUP      = LOOKUPS_DIR / "streak_lookup.parquet"
MATCHUP_LOOKUP     = LOOKUPS_DIR / "matchup_lookup.parquet"
FAM_LOOKUP         = LOOKUPS_DIR / "fam_lookup.parquet"
LAST_GAME_LOOKUP   = LOOKUPS_DIR / "last_game_lookup.parquet"
ROLLING_LATEST     = LOOKUPS_DIR / "rolling_latest.parquet"
P_PLATOON_LATEST   = LOOKUPS_DIR / "pitcher_platoon_latest.parquet"
BULLPEN_LATEST     = LOOKUPS_DIR / "bullpen_hitrate.parquet"
STARTER_IP_LATEST  = LOOKUPS_DIR / "starter_avg_ip.parquet"
UMP_LATEST         = LOOKUPS_DIR / "ump_latest.parquet"
PARK_LATEST        = LOOKUPS_DIR / "park_latest.parquet"

PREDICT_ONLY_REQUIRED = [
    BATTER_YTD_PARQUET, PITCHER_YTD_PARQUET,
    STATCAST_BATTER, STATCAST_PITCHER, MLB_TS, MLB_DATA_CACHED,
    HR_LOOKUP, STREAK_LOOKUP, MATCHUP_LOOKUP, FAM_LOOKUP,
    LAST_GAME_LOOKUP, ROLLING_LATEST, P_PLATOON_LATEST, BULLPEN_LATEST,
    STARTER_IP_LATEST, UMP_LATEST, PARK_LATEST,
]


def banner(msg):
    print(f"\n{'='*60}\n  {msg}\n{'='*60}")


# ======================================================================
#  STEPS 1–7 — full historical refresh + lookup persistence
# ======================================================================
def run_full_refresh() -> None:
    """Steps 1–7: refresh all historical data, build training parquet,
    and persist the per-batter / per-matchup / per-umpire / per-venue
    lookup snapshots that Step 8 consumes."""

    LOOKUPS_DIR.mkdir(parents=True, exist_ok=True)

    # ── STEP 1 — Refresh schedule cache ─────────────────────────────────
    banner("STEP 1: Refresh schedule cache")
    master_schedule = build_master_schedule(
        file_path    = CACHED,
        sport_id     = SPORT_ID,
        startYear    = START_YEAR,
        todayDate    = TODAY,
        max_workers  = MAX_WORKERS,
        end_date_tod = END_DATE_TOD,
    )
    print(f"Schedule: {len(master_schedule)} games, "
          f"{master_schedule[0]['game_date']} → {master_schedule[-1]['game_date']}")

    # ── STEP 2 — Backfill historical play-by-play ───────────────────────
    banner("STEP 2: Backfill historical MLB data")
    mlb_df = master_mlb_data(master_schedule, MLB_DATA_CACHED, MAX_WORKERS)
    print(f"mlbStats.parquet: {mlb_df.shape}")
    print(f"Date range: {mlb_df['game_date'].min()} → {mlb_df['game_date'].max()}")

    # ── STEP 3 — Feature engineering pipeline ───────────────────────────
    banner("STEP 3: Feature engineering pipeline")
    mlb_init = mlb_df.copy()

    mlb_tmp = (
        mlb_init
        .pipe(add_date_features)
        .pipe(is_hit_hr)
    )

    mlb_tmp, raw_hits_metrics = calculate_hits(mlb_tmp)
    mlb_tmp, raw_streak_metrics = calculate_hit_streaks(mlb_tmp)

    mlb_stats = mlb_tmp.pipe(filter_starting_pitchers)

    post_filter_pipes = [
        add_lineup_and_hand_matchups,
        add_weather_features,
        tag_opening_day_and_game_number,
    ]

    mlb_stats = (
        mlb_stats
        .pipe(apply_pipelines, post_filter_pipes)
        .pipe(aggregate_batter_level)
        .pipe(add_home_flags_and_matchup)
    )

    # last_game lookup for today pipeline (per-batter max game number)
    last_game = (
        mlb_stats
        .groupby("batter_id", as_index=False)["batter_game_num"]
        .max()
        .rename(columns={"batter_game_num": "prev_game_num"})
    )
    last_game.to_parquet(LAST_GAME_LOOKUP, index=False)

    mlb_stats, raw_matchup_metrics = calculate_matchup_cumulative_hits(mlb_stats)

    mlb_stats, batter_familiarity_last_game = add_familiarity(
        mlb_stats, ["batter_id"], "batter_pitcher_matchup", "total_familiarity"
    )

    Final_mlbStats = mlb_stats
    print(f"Final_mlbStats: {Final_mlbStats.shape}")

    # Persist per-batter / per-matchup lookup snapshots for Step 8.
    # We collapse to the latest row here so Step 8 can load directly.
    hr_lookup = (
        raw_hits_metrics
        .sort_values(["batter_id", "game_date", "game_id"], ignore_index=True)
        .groupby("batter_id", as_index=False).last()
        .drop(columns=["game_date", "game_id", "season"])
    )
    hr_lookup.to_parquet(HR_LOOKUP, index=False)

    streak_lookup = (
        raw_streak_metrics
        .sort_values(["batter_id", "season", "game_date", "game_id"], ignore_index=True)
        .drop_duplicates(subset="batter_id", keep="last")
        .drop(columns=["season", "game_date", "game_id"])
    )
    streak_lookup.to_parquet(STREAK_LOOKUP, index=False)

    matchup_lookup = (
        raw_matchup_metrics
        .sort_values(["batter_pitcher_matchup", "season", "game_date", "game_id"], ignore_index=True)
        .drop_duplicates(subset="batter_pitcher_matchup", keep="last")
        .drop(columns=["season", "game_date", "game_id"])
    )
    matchup_lookup.to_parquet(MATCHUP_LOOKUP, index=False)

    fam_lookup = (
        batter_familiarity_last_game
        .drop(columns=["pitcher_id"])
        .sort_values(["batter_pitcher_matchup", "season", "game_date", "game_id"], ignore_index=True)
        .drop_duplicates(subset="batter_pitcher_matchup", keep="last")
        .drop(columns=["game_date", "game_id", "season", "batter_id"])
    )
    fam_lookup.to_parquet(FAM_LOOKUP, index=False)

    print(f"Saved lookups: hr={hr_lookup.shape}, streak={streak_lookup.shape}, "
          f"matchup={matchup_lookup.shape}, fam={fam_lookup.shape}, "
          f"last_game={last_game.shape}")

    # ── STEP 4 — Batter YTD stats ───────────────────────────────────────
    banner("STEP 4: Batter YTD stats")
    STATS_COLS_YTD = [
        "hitsYTD", "at_batsYTD", "avgYTD", "airOutsYTD", "bapipYTD", "walksYTD",
        "doublesYTD", "triplesYTD", "home_runsYTD", "flyoutsYTD", "gamesPlayedYTD",
        "groundOutsYTD", "hbpYTD", "ibbYTD", "lineoutsYTD", "obpYTD", "opsYTD",
        "popOutsYTD", "sacBuntsYTD", "slgYTD", "ksYTD", "top10_batter",
        "batter_strikeZoneTop", "batter_strikeZoneBottom"
    ]

    batterYTD_init = batter_ytd_data(master_schedule, BATTER_YTD_PARQUET, MAX_WORKERS)
    batterYTD_shifted = shift_batter_stats(batterYTD_init, STATS_COLS_YTD)
    batterYTD_shifted = (
        batterYTD_shifted
        .sort_values(["batter_id", "game_date", "game_id"])
        .reset_index(drop=True)
    )
    print(f"Batter YTD: {batterYTD_shifted.shape}")

    # ── STEP 5 — Pitcher YTD stats ──────────────────────────────────────
    banner("STEP 5: Pitcher YTD stats")
    pitcher_stats_cols = [
        "hits_surrendered_YTD", "vsBatter_at_batsYTD", "walks_surrendered_YTD",
        "battersFacedYTD", "double_surrendered_YTD", "triples_surrendered_YTD",
        "home_runs_surrendered_YTD", "flyouts_surrendered_YTD", "gamesPitchedYTD",
        "gamesStartedYTD", "ground2airOutsYTD", "hitBatsmenYTD", "hits9",
        "inningsPitchedYTD", "IBBYTD", "vsBatter_lineoutsYTD", "numberOfPitchesYTD",
        "vsBatter_obpYTD", "pitchesPerInningYTD", "vsBatter_popOutsYTD",
        "vsBatter_SOsYTD", "SO9", "whip", "top10_pitcher",
        "pitcher_strikeZoneTop", "pitcher_strikeZoneBottom"
    ]

    pitcherYTD_init = pitcher_ytd_data(master_schedule, PITCHER_YTD_PARQUET, MAX_WORKERS)
    pitcherYTD_shifted = shift_pitcher_ytd_stats_to_pregame(pitcherYTD_init, pitcher_stats_cols)

    cumulative_cols = [
        "hits_surrendered_YTD", "vsBatter_at_batsYTD", "walks_surrendered_YTD",
        "battersFacedYTD", "double_surrendered_YTD", "triples_surrendered_YTD",
        "home_runs_surrendered_YTD", "flyouts_surrendered_YTD", "gamesPitchedYTD",
        "gamesStartedYTD", "ground2airOutsYTD", "hitBatsmenYTD", "hits9",
        "inningsPitchedYTD", "IBBYTD", "vsBatter_lineoutsYTD", "numberOfPitchesYTD",
        "vsBatter_obpYTD", "pitchesPerInningYTD", "vsBatter_SOsYTD",
        "vsBatter_popOutsYTD", "SO9", "whip", "top10_pitcher"
    ]

    pitcherYTD_shifted[cumulative_cols] = (
        pitcherYTD_shifted[cumulative_cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # Verify first-game cumulative counts are zero
    count_only_cols = [c for c in cumulative_cols
                       if c not in ("hits9", "SO9", "whip", "vsBatter_obpYTD", "pitchesPerInningYTD")]
    first_game = pitcherYTD_shifted.groupby("pitcher_id").first()[count_only_cols]
    assert (first_game == 0).all().all(), "Non-zero values in first pitcher YTD count rows"
    print(f"Pitcher YTD: {pitcherYTD_shifted.shape}")

    # ── STEP 6 — Merge YTD into training data + rate features ───────────
    banner("STEP 6: Merge YTD + rate features → training parquet")

    Final_mlbStats["game_date"] = pd.to_datetime(Final_mlbStats["game_date"], errors="coerce").dt.date
    batterYTD_shifted["game_date"] = pd.to_datetime(batterYTD_shifted["game_date"], errors="coerce").dt.date
    pitcherYTD_shifted["game_date"] = pd.to_datetime(pitcherYTD_shifted["game_date"], errors="coerce").dt.date

    batter_keys = ["game_date", "game_id", "batter_id"]
    merge_step = merge_ytd_data(Final_mlbStats, batterYTD_shifted, batter_keys, "batterYTD_shifted")

    pitcher_keys = ["game_date", "game_id", "pitcher_id"]
    Final_merged = merge_ytd_data(merge_step, pitcherYTD_shifted, pitcher_keys, "pitcherYTD_shifted")

    merge_final = batter_rate_feat(Final_merged)
    merge_final = pitcher_rate_feat(merge_final)
    print(f"merge_final: {merge_final.shape}")

    # ── STEP 6b — Rolling window features ───────────────────────────────
    banner("STEP 6b: Rolling window features")
    rolling_feats = build_rolling_features(mlb_df)
    rolling_feats["game_date"] = pd.to_datetime(rolling_feats["game_date"], errors="coerce").dt.date

    rolling_merge = rolling_feats.rename(columns={"is_home": "is_batter_home"})
    rolling_merge = rolling_merge.drop_duplicates(subset=["game_date", "batter_id", "is_batter_home"])

    rolling_keys = ["game_date", "batter_id", "is_batter_home"]
    merge_final = merge_ytd_data(
        merge_final, rolling_merge.drop(columns=["game_id"]),
        rolling_keys, "rolling_feats"
    )
    print(f"After rolling merge: {merge_final.shape}")

    # Persist latest-per-batter rolling snapshot for Step 8.
    rolling_latest = (
        rolling_feats
        .sort_values(["batter_id", "game_date"])
        .groupby("batter_id", as_index=False).last()
        .drop(columns=["game_date", "game_id", "is_home"])
    )
    rolling_latest.to_parquet(ROLLING_LATEST, index=False)

    # ── Pitcher platoon-split rolling (vs LHB / vs RHB) ──
    pitcher_platoon = build_pitcher_platoon_rolling(mlb_df)
    pitcher_platoon["game_date"] = pd.to_datetime(
        pitcher_platoon["game_date"], errors="coerce"
    ).dt.date
    pp_merge = pitcher_platoon.drop_duplicates(subset=["game_id", "pitcher_id"])
    merge_final = merge_ytd_data(
        merge_final, pp_merge.drop(columns=["game_date"]),
        ["game_id", "pitcher_id"], "pitcher_platoon",
    )
    # Cold-start pitchers (<5 starts vs a hand) ride in as NaN; sklearn's
    # GradientBoosting won't accept NaN so fill with 0 to match the
    # batter-side rolling convention.
    for c in ("opp_p_hitrate_30g_vs_LHB", "opp_p_hitrate_30g_vs_RHB"):
        merge_final[c] = merge_final[c].fillna(0)
    print(f"After pitcher-platoon merge: {merge_final.shape}")

    # Persist latest-per-pitcher snapshot for Step 8.
    pitcher_platoon_latest = (
        pitcher_platoon
        .sort_values(["pitcher_id", "game_date"])
        .groupby("pitcher_id", as_index=False).last()
        .drop(columns=["game_date", "game_id"])
    )
    pitcher_platoon_latest.to_parquet(P_PLATOON_LATEST, index=False)

    # ── Bullpen-rescue context: rolling 30g hit rate allowed by each
    # team's bullpen (display-only — feeds the BTS Picks "weak bullpen"
    # flag). Uses the per-game team_id from pitcherYTD_init so in-season
    # trades resolve correctly. Persisted as latest-per-team for Step 8.
    bullpen = build_bullpen_hitrate_rolling(mlb_df, pitcherYTD_init)
    bullpen["game_date"] = pd.to_datetime(
        bullpen["game_date"], errors="coerce"
    ).dt.date
    bullpen_latest = (
        bullpen
        .sort_values(["team_id", "game_date", "game_id"])
        .groupby("team_id", as_index=False).last()
        .drop(columns=["game_date", "game_id"])
    )
    bullpen_latest.to_parquet(BULLPEN_LATEST, index=False)
    print(f"Bullpen latest snapshot: {bullpen_latest.shape}")

    # Merge per-game bullpen rate into the training frame, keyed on the
    # opposing team's pitcher_team_id. Missing the merge until 2026-05-04
    # was a regression: `bullpen_hitrate_30g` only joined onto the predict
    # frame in STEP 8, so the model never saw it during training. Renamed to
    # `opp_bullpen_hitrate_30g` here to make the perspective explicit and to
    # match the model-facing convention (`opp_p_*`, `opp_starter_*`).
    bullpen_per_game = bullpen.drop_duplicates(["game_id", "team_id"]).rename(
        columns={"team_id": "pitcher_team_id",
                 "bullpen_hitrate_30g": "opp_bullpen_hitrate_30g"}
    )
    merge_final = merge_final.merge(
        bullpen_per_game[["game_id", "pitcher_team_id", "opp_bullpen_hitrate_30g"]],
        on=["game_id", "pitcher_team_id"], how="left",
    )
    merge_final["opp_bullpen_hitrate_30g"] = (
        merge_final["opp_bullpen_hitrate_30g"].fillna(0)
    )

    # Opposing starter's 30-start rolling avg IP + the 10-start volatility
    # pair (hits_per_start_std_10, blowup_rate_10). Same merge pattern as
    # the pitcher_platoon_rolling features above (per-game keys), joined on
    # the batter's facing pitcher_id. All three columns flow into
    # mlb_ts.parquet via this merge and into mlbStats_predict.parquet via
    # the latest-per-pitcher snapshot persisted at the bottom of this block.
    starter_ip = build_starter_avg_ip(mlb_df)
    starter_ip_dedup = starter_ip.drop_duplicates(["game_id", "pitcher_id"])
    starter_cols = ["opp_starter_avg_ip", "hits_per_start_std_10", "blowup_rate_10"]
    merge_final = merge_final.merge(
        starter_ip_dedup[["game_id", "pitcher_id", *starter_cols]],
        on=["game_id", "pitcher_id"], how="left",
    )
    for col in starter_cols:
        merge_final[col] = merge_final[col].fillna(0)
    print(f"After bullpen + starter-IP merge: {merge_final.shape}")

    # Persist latest-per-pitcher starter snapshot for Step 8.
    starter_ip_latest = (
        starter_ip.sort_values(["pitcher_id", "game_date", "game_id"])
                  .groupby("pitcher_id", as_index=False).last()
                  [["pitcher_id", *starter_cols]]
    )
    starter_ip_latest.to_parquet(STARTER_IP_LATEST, index=False)
    print(f"Starter rolling latest snapshot: {starter_ip_latest.shape}")

    # ── STEP 6c — Umpire K-rate + ballpark factor ──────────────────────
    banner("STEP 6c: Umpire K-rate + ballpark factor")
    ump_krate = build_umpire_krate(mlb_df)
    park_factor = build_ballpark_factor(mlb_df)

    ump_krate_dedup = ump_krate.drop_duplicates(subset=["game_id", "plate_umpire_id"], keep="last")
    merge_final = merge_final.merge(ump_krate_dedup, on=["game_id", "plate_umpire_id"], how="left")
    merge_final["umpire_krate"] = merge_final["umpire_krate"].fillna(0.224)

    park_factor_dedup = park_factor.drop_duplicates(subset=["game_id", "venue"], keep="last")
    merge_final = merge_final.merge(park_factor_dedup, on=["game_id", "venue"], how="left")
    merge_final["park_hits_factor"] = merge_final["park_hits_factor"].fillna(1.0)

    # Persist latest-per-umpire and latest-per-venue snapshots for Step 8.
    ump_latest = ump_krate.sort_values("game_id").drop_duplicates("plate_umpire_id", keep="last")
    park_latest = park_factor.sort_values("game_id").drop_duplicates("venue", keep="last")
    ump_latest.to_parquet(UMP_LATEST, index=False)
    park_latest.to_parquet(PARK_LATEST, index=False)

    print(f"After umpire/park merge: {merge_final.shape}")

    # ── STEP 6d — Statcast rolling features ─────────────────────────────
    banner("STEP 6d: Statcast rolling features")
    sc_pitches = fetch_statcast_incremental(STATCAST_START, END_DATE_TOD, STATCAST_RAW)
    print(f"Statcast raw: {sc_pitches.shape}")

    sc_batter  = build_batter_statcast_rolling(sc_pitches)
    sc_pitcher = build_pitcher_statcast_rolling(sc_pitches)
    sc_batter.to_parquet(STATCAST_BATTER, index=False)
    sc_pitcher.to_parquet(STATCAST_PITCHER, index=False)
    print(f"Statcast batter rolling:  {sc_batter.shape}")
    print(f"Statcast pitcher rolling: {sc_pitcher.shape}")

    merge_final = merge_statcast_features(merge_final, sc_batter, sc_pitcher)
    print(f"After Statcast merge: {merge_final.shape}")
    # Note: sc_bat_latest / sc_pit_latest are derived from STATCAST_BATTER /
    # STATCAST_PITCHER inside run_predict_step() — no separate snapshot file.

    # ── STEP 7 — Save training parquet ──────────────────────────────────
    banner("STEP 7: Save training parquet")
    mlb_tensorflow_df = merge_final.copy()

    drop_cols = [
        "game_id", "season",
        # Team IDs — arbitrary integers the model treats as ordinal (spurious r=0.96 with strike zones)
        "batter_team_id", "pitcher_team_id",
        # Perfect inverse of is_batter_home
        "is_pitcher_home",
        # Strike zone: Top/Bottom pairs are r=0.998 correlated; keep Bottom (more variance)
        "batter_strikeZoneTop", "pitcher_strikeZoneTop",
        # hitsYTD is r=0.988 with at_batsYTD; avgYTD captures the ratio; drop at_batsYTD
        "at_batsYTD",
        # opsYTD = obpYTD + slgYTD; they're r=0.985; keep opsYTD, drop slgYTD
        "slgYTD",
        # batters_faced_per_game and pitches_per_game are r=0.995; keep pitches_per_game
        "batters_faced_per_game",
        # Weather/temporal/venue/lineup_delta cols audited 2026-05-04: object-dtype
        # cols (venue, weather_condition, wind_dir) crash train_models if the
        # selector picks them; the rest are float/int candidates that the
        # consensus selector evaluated but never picked. None are read by any
        # consumer of mlb_ts.parquet after the upstream park/umpire merges
        # complete. Dropped to skip wasted selector CPU and shrink the parquet.
        "temp_F", "wind_speed_mph", "wind_dir", "is_indoor", "weather_condition",
        "venue", "weekday", "is_weekend", "game_month", "lineup_delta",
        "plate_umpire_id",
    ]
    mlb_tensorflow_df = mlb_tensorflow_df.drop(columns=drop_cols, errors='ignore')
    mlb_tensorflow_df["game_date"] = pd.to_datetime(mlb_tensorflow_df["game_date"], errors="coerce")
    mlb_tensorflow_df.to_parquet(MLB_TS, index=False)
    print(f"Saved {MLB_TS.name}: {mlb_tensorflow_df.shape}")
    print(f"Date range: {mlb_tensorflow_df['game_date'].min().date()} → {mlb_tensorflow_df['game_date'].max().date()}")
    print(f"Columns: {mlb_tensorflow_df.shape[1]}")


# ======================================================================
#  STEP 8 — Today's prediction pipeline
# ======================================================================
def _fetch_game_states(date_str: str) -> dict[int, dict]:
    """Return `{game_id: {abstract, detailed, away_name, home_name}}` for
    every game on `date_str`. Used by `run_predict_step` to skip games
    that have already started or finished — picks for those games are
    stale (the batter may already have his PAs in the books) and would
    otherwise pollute the heatmap and BTS confidence calculation.

    Single statsapi call, no per-game fan-out.
    """
    import statsapi  # local import — only needed in predict_step
    out: dict[int, dict] = {}
    try:
        r = statsapi.get("schedule", {"sportId": 1, "date": date_str})
    except Exception as e:
        print(f"  [warn] could not fetch game states ({e}); not filtering by status.")
        return out
    for d in r.get("dates", []):
        for g in d.get("games", []):
            out[int(g["gamePk"])] = {
                "abstract": g["status"]["abstractGameState"],
                "detailed": g["status"]["detailedState"],
                "away_name": g["teams"]["away"]["team"]["name"],
                "home_name": g["teams"]["home"]["team"]["name"],
            }
    return out


# Full team name → 3-letter abbreviation for the "Skipping N games (...)"
# print line. Mirrored from py/bts_dashboard.py — kept here as a self-
# contained subset to avoid importing the dashboard module at pipeline time.
_TEAM_ABBREV_FOR_PRINT = {
    "Arizona Diamondbacks": "ARI",  "Atlanta Braves": "ATL",
    "Baltimore Orioles":   "BAL",  "Boston Red Sox": "BOS",
    "Chicago Cubs":        "CHC",  "Chicago White Sox": "CWS",
    "Cincinnati Reds":     "CIN",  "Cleveland Guardians": "CLE",
    "Colorado Rockies":    "COL",  "Detroit Tigers": "DET",
    "Houston Astros":      "HOU",  "Kansas City Royals": "KC",
    "Los Angeles Angels":  "LAA",  "Los Angeles Dodgers": "LAD",
    "Miami Marlins":       "MIA",  "Milwaukee Brewers": "MIL",
    "Minnesota Twins":     "MIN",  "New York Mets": "NYM",
    "New York Yankees":    "NYY",  "Oakland Athletics": "OAK",
    "Athletics":           "ATH",  "Philadelphia Phillies": "PHI",
    "Pittsburgh Pirates":  "PIT",  "San Diego Padres": "SD",
    "San Francisco Giants":"SF",   "Seattle Mariners": "SEA",
    "St. Louis Cardinals": "STL",  "Tampa Bay Rays": "TB",
    "Texas Rangers":       "TEX",  "Toronto Blue Jays": "TOR",
    "Washington Nationals":"WSH",
}


def _abbrev(team_name: str) -> str:
    """3-letter abbreviation, falling back to the first 3 chars uppercased."""
    return _TEAM_ABBREV_FOR_PRINT.get(team_name) or (
        team_name[:3].upper() if team_name else "???"
    )


def annotate_game_states(
    today_schedule: list[dict],
    states: dict[int, dict],
) -> list[dict]:
    """Attach `abstract_state` and `detailed_state` fields to every entry in
    `today_schedule`, in place. Prints the Preview/Live/Final breakdown so
    the user can see the slate at a glance. Games missing from `states`
    get None for both fields (rare — usually a transient API hiccup).

    Predictions are now generated for every game on the slate regardless
    of status: `hit_predictions.csv` is the day's complete record for
    `score_predictions.py`. The terminal display + heatmap consult
    `abstract_state` downstream and filter to Preview-only games.
    """
    counts = {"Preview": 0, "Live": 0, "Final": 0, "Unknown": 0}
    for g in today_schedule:
        gid = int(g["game_id"])
        info = states.get(gid)
        if info is None:
            g["abstract_state"] = None
            g["detailed_state"] = None
            counts["Unknown"] += 1
        else:
            g["abstract_state"] = info["abstract"]
            g["detailed_state"] = info["detailed"]
            counts[info["abstract"] if info["abstract"] in counts else "Unknown"] += 1

    parts = [f"{n} {label}" for label, n in counts.items() if n]
    print(f"Slate state: {', '.join(parts)} — predicting all {len(today_schedule)} games "
          f"(terminal + heatmap will filter to Preview)")
    return today_schedule


def run_predict_step(expected: bool = False) -> None:
    """Step 8: build today's prediction parquet from on-disk lookups.

    `expected=False` is the normal path — fetches today's actual lineups
    from boxscores via `today_mlb_data`. Fails gracefully (exit 2) when
    lineups haven't posted yet.

    `expected=True` is the early-morning path — synthesizes lineups from
    each team's most recent same-handed-starter game in `mlb_ts.parquet`,
    bypassing the lineup-fetch dependency. Output goes to
    `mlbStats_predict_expected.parquet` so it doesn't overwrite the real
    predict frame; later runs (after lineups post) will replace it via
    the normal path.

    Every game on today's slate is predicted, regardless of status —
    `hit_predictions.csv` is the day's complete record for
    `score_predictions.py`. `schedule_today.parquet` carries the
    `abstract_state` field so `predict_hits.py` can filter the terminal
    display + heatmap to Preview-only (actionable) games.
    """
    banner("STEP 8: Today prediction pipeline" + (" (EXPECTED)" if expected else ""))

    today_schedule = build_today_schedule(1, TODAY)
    print(f"Today schedule: {len(today_schedule)} games")

    if not today_schedule:
        print("WARNING: No final games found for today. Trying yesterday...")
        yesterday = TODAY - timedelta(days=1)
        today_schedule = build_today_schedule(1, yesterday)
        print(f"Yesterday schedule: {len(today_schedule)} games")

    if not today_schedule:
        print("No games found for today or yesterday. Skipping prediction parquet.")
        return

    # ── Annotate each game with its abstract/detailed state. All games
    # are kept in schedule_today.parquet (check_lineups + the display
    # layer still see them); the predict-frame builder below drops
    # Postponed / Cancelled so the model never scores games that
    # won't be played. ──
    states = _fetch_game_states(TODAY.strftime("%Y-%m-%d"))
    today_schedule = annotate_game_states(today_schedule, states)
    pd.DataFrame(today_schedule).to_parquet(SCHEDULE_TODAY, index=False)

    # Drop Postponed / Cancelled games from the schedule that feeds
    # today_mlb_data / synthesize_today_records. Delayed games are
    # KEPT — they're expected to be played later and lineups may
    # still post. If a delayed game never produces lineups, the
    # downstream boxscore fetch will skip it naturally.
    DEAD_STATES = {"Postponed", "Cancelled"}
    dead_games = [g for g in today_schedule
                  if g.get("detailed_state") in DEAD_STATES]
    if dead_games:
        labels = ", ".join(
            f"{_abbrev(g.get('away_name', ''))} @ "
            f"{_abbrev(g.get('home_name', ''))} ({g.get('detailed_state')})"
            for g in dead_games
        )
        print(f"  Skipping {len(dead_games)} game(s) — predict frame excludes: "
              f"{labels}")
        today_schedule = [g for g in today_schedule
                          if g.get("detailed_state") not in DEAD_STATES]
        if not today_schedule:
            print("  All scheduled games postponed/cancelled. "
                  "Skipping prediction parquet.")
            return

    if expected:
        # Synthesis path — does NOT call the boxscore fetcher.
        sys.path.insert(0, str(PROJECT_ROOT / "py"))
        from expected_lineups import (  # noqa: E402
            fetch_today_probables,
            synthesize_today_records,
            merge_synthesized_records,
        )
        probables = fetch_today_probables(TODAY.strftime("%Y-%m-%d"))
        print(f"Probables fetched for {len(probables)} games "
              f"({sum(1 for g in probables if g['home_starter_id'] and g['away_starter_id'])} with both starters)")
        mlb_ts_for_lookup = pd.read_parquet(
            MLB_TS, columns=["batter_id", "pitcher_id", "game_date",
                              "lineup", "bat_vs_hand",
                              "batter_strikeZoneBottom", "pitcher_strikeZoneBottom"],
        )
        with open(MLB_ROSTER) as _rf:
            roster = json.load(_rf)
        pa_records, meta_records = synthesize_today_records(
            probables, mlb_ts_for_lookup, roster,
        )
        if not meta_records:
            print("ERROR: synthesis produced 0 records — check schedule + roster.")
            sys.exit(2)
        mlb_today = merge_synthesized_records(
            pa_records, meta_records, MLB_DATA_TODAY_EXPECTED,
        )
    else:
        try:
            mlb_today = today_mlb_data(today_schedule, MLB_DATA_TODAY, MAX_WORKERS)
        except ValueError as e:
            if "missing lineup info" in str(e):
                print(f"\nERROR: {e}")
                print("Hint: lineups have not posted yet for any of today's games.")
                print("      For early-morning predictions before lineups post, run:")
                print("        python py/predict_hits.py --expected")
                print("      Otherwise, re-run with --predict-only once lineups are up.")
                sys.exit(2)
            raise

    base_pipes = [
        add_date_features,
        add_lineup_and_hand_matchups,
        add_weather_features,
    ]

    mlb_stats_today = (
        mlb_today.copy()
        .pipe(apply_pipelines, base_pipes)
        .pipe(add_home_flags_and_matchup)
    )
    mlb_stats_today = mlb_stats_today.sort_values(
        ["batter_id", "season", "game_date", "game_id"], ignore_index=True
    )

    # ── Load YTD parquets and reduce to latest-per-player ──
    batterYTD_init = pd.read_parquet(BATTER_YTD_PARQUET)
    pitcherYTD_init = pd.read_parquet(PITCHER_YTD_PARQUET)

    batterYTD_unshifted = (
        batterYTD_init
        .sort_values(["batter_id", "game_date", "game_id"], ignore_index=True)
        .groupby("batter_id", as_index=False).last()
        .drop(columns=["game_date", "game_id", "batter_strikeZoneTop", "batter_strikeZoneBottom"])
    )
    merge_t = merge_ytd_data(mlb_stats_today, batterYTD_unshifted, ["batter_id"], "batterYTD_unshifted")

    pitcherYTD_unshifted = (
        pitcherYTD_init
        .sort_values(["pitcher_id", "game_date", "game_id"], ignore_index=True)
        .groupby("pitcher_id", as_index=False).last()
        .drop(columns=["game_date", "game_id", "pitcher_strikeZoneTop", "pitcher_strikeZoneBottom"])
    )
    merge_t = merge_ytd_data(merge_t, pitcherYTD_unshifted, ["pitcher_id"], "pitcherYTD_unshifted")

    # ── Load persisted lookups (already collapsed to latest-per-key) ──
    hr_lookup = pd.read_parquet(HR_LOOKUP)
    streak_lookup = pd.read_parquet(STREAK_LOOKUP)
    matchup_lookup = pd.read_parquet(MATCHUP_LOOKUP)
    fam_lookup = pd.read_parquet(FAM_LOOKUP)
    last_game = pd.read_parquet(LAST_GAME_LOOKUP)
    rolling_latest = pd.read_parquet(ROLLING_LATEST)
    pitcher_platoon_latest = pd.read_parquet(P_PLATOON_LATEST)
    bullpen_latest = pd.read_parquet(BULLPEN_LATEST)
    ump_latest = pd.read_parquet(UMP_LATEST)
    park_latest = pd.read_parquet(PARK_LATEST)

    merge_t = merge_ytd_data(merge_t, hr_lookup, ["batter_id"], "hits_hr_lookup")
    merge_t = merge_ytd_data(merge_t, streak_lookup, ["batter_id"], "streak_lookup")
    merge_t = merge_ytd_data(merge_t, matchup_lookup, ["batter_pitcher_matchup"], "matchup_lookup")
    merge_t = merge_ytd_data(merge_t, fam_lookup, ["batter_pitcher_matchup"], "fam_lookup")

    # ── Compute batter_game_num ──
    today_final = merge_t.merge(last_game, on="batter_id", how="left")
    today_final["batter_game_num"] = today_final["prev_game_num"].fillna(0).astype(int) + 1
    today_final = today_final.drop(columns="prev_game_num")

    # ── Rolling features (latest per batter) ──
    merge_t2 = merge_ytd_data(today_final, rolling_latest, ["batter_id"], "rolling_latest")

    # ── Pitcher platoon-split rolling (latest per pitcher) ──
    merge_t2 = merge_ytd_data(
        merge_t2, pitcher_platoon_latest, ["pitcher_id"], "pitcher_platoon_latest"
    )

    # `merge_ytd_data` (scrapers.py:2605-2607) casts mismatched join keys to
    # StringDtype on both sides — `mlb_today.pitcher_id` is float64 when any
    # row is missing a confirmed starter, so the pitcherYTD merge upstream
    # turns pitcher_id into a string and every later merge_ytd_data carries
    # that forward. Statcast snapshots use Int64 and bullpen_latest uses
    # int32, so the direct merges below otherwise raise on dtype mismatch.
    # Restore Int64 (nullable) here to canonicalize before those joins.
    for col in ("batter_id", "pitcher_id", "pitcher_team_id"):
        merge_t2[col] = pd.to_numeric(merge_t2[col], errors="coerce").astype("Int64")

    # ── Bullpen rolling hit rate (latest per opposing team). Joined on
    # pitcher_team_id so each batter row sees the bullpen of the team
    # they're facing today. Renamed to `opp_bullpen_hitrate_30g` to match
    # the training-frame schema (the per-game version is merged into
    # `mlb_ts.parquet` in STEP 6b under the same name).
    bullpen_keyed = bullpen_latest.rename(columns={
        "team_id": "pitcher_team_id",
        "bullpen_hitrate_30g": "opp_bullpen_hitrate_30g",
    })
    bullpen_keyed["pitcher_team_id"] = bullpen_keyed["pitcher_team_id"].astype("Int64")
    merge_t2 = merge_t2.merge(bullpen_keyed, on="pitcher_team_id", how="left")
    merge_t2["opp_bullpen_hitrate_30g"] = (
        merge_t2["opp_bullpen_hitrate_30g"].fillna(0)
    )

    # ── Opposing starter latest rolling features (avg IP + volatility +
    # blowup rate). Loads the snapshot persisted in STEP 6b. Columns
    # present in the snapshot get merged in, then each gets fillna(0)
    # for cold-start pitchers (same "missing → 0" sentinel the training
    # frame uses for these columns).
    starter_ip_latest = pd.read_parquet(STARTER_IP_LATEST)
    starter_ip_latest["pitcher_id"] = starter_ip_latest["pitcher_id"].astype("Int64")
    merge_t2 = merge_t2.merge(starter_ip_latest, on="pitcher_id", how="left")
    for col in ("opp_starter_avg_ip", "hits_per_start_std_10", "blowup_rate_10"):
        if col in merge_t2.columns:
            merge_t2[col] = merge_t2[col].fillna(0)

    # ── Umpire K-rate and ballpark factor ──
    merge_t2 = merge_t2.merge(
        ump_latest[["plate_umpire_id", "umpire_krate"]], on="plate_umpire_id", how="left"
    )
    merge_t2["umpire_krate"] = merge_t2["umpire_krate"].fillna(0.224)
    merge_t2 = merge_t2.merge(
        park_latest[["venue", "park_hits_factor"]], on="venue", how="left"
    )
    merge_t2["park_hits_factor"] = merge_t2["park_hits_factor"].fillna(1.0)

    # ── Statcast snapshots (latest per player, derived from rolling parquets) ──
    sc_batter = pd.read_parquet(STATCAST_BATTER)
    sc_pitcher = pd.read_parquet(STATCAST_PITCHER)
    sc_bat_latest, sc_pit_latest = build_statcast_today_snapshots(sc_batter, sc_pitcher)

    merge_t2 = merge_t2.merge(sc_bat_latest, on="batter_id",  how="left")
    merge_t2 = merge_t2.merge(sc_pit_latest, on="pitcher_id", how="left")
    for col, default in LEAGUE_DEFAULTS_BATTER.items():
        merge_t2[col] = merge_t2[col].fillna(default)
    for col, default in LEAGUE_DEFAULTS_PITCHER.items():
        merge_t2[col] = merge_t2[col].fillna(default)

    # ── Rate features ──
    merge_t2 = batter_rate_feat(merge_t2)
    mlbToday = pitcher_rate_feat(merge_t2)

    # Mirror the STEP 7 drop_cols pruning so the prediction frame's schema
    # matches mlb_ts.parquet (the schema-sanity check below relies on this).
    mlbToday = mlbToday.drop(columns=[
        "temp_F", "wind_speed_mph", "wind_dir", "is_indoor", "weather_condition",
        "venue", "weekday", "is_weekend", "game_month", "lineup_delta",
        "plate_umpire_id",
    ], errors="ignore")

    out_path = MLB_PREDICT_EXPECTED if expected else MLB_PREDICT
    mlbToday.to_parquet(out_path, index=False)
    print(f"Saved {out_path.name}: {mlbToday.shape}")

    # Schema sanity check vs. the training parquet (used by predict_hits.py)
    train_cols = set(pd.read_parquet(MLB_TS).columns)
    today_cols = set(mlbToday.columns)
    missing_in_today = train_cols - today_cols
    if missing_in_today:
        print(f"WARNING: training columns missing from prediction frame: {sorted(missing_in_today)}")


# ======================================================================
#  STEP 9 — Roster lookup
# ======================================================================
def _current_team_map() -> dict:
    """{player_id: {"name","team_id","team_name"}} for every player active
    this season, taken from the MLB API's `currentTeam`.

    ONE call, ~0.2s, ~1.4k players. This is the ONLY source in the
    pipeline that is correct the day after a trade:

      * roster_master.json only ever ADDS players, so a cached entry
        keeps its old team forever.
      * pitcher_team_id / batter_team_id in the box-score parquets are
        derived from games actually played, so a player traded on
        Tuesday and starting on Thursday still reads as his old club.

    Returns {} on any failure; every caller treats empty as "no
    corrections available" and leaves existing data untouched, so a
    flaky API can never corrupt the cache or block the pipeline.
    """
    import statsapi  # local import — mirrors run_predict_step's usage
    try:
        teams = {str(t["id"]): t["name"]
                 for t in statsapi.get("teams", {"sportId": 1})["teams"]}
        data = statsapi.get("sports_players",
                            {"sportId": 1, "season": TODAY.year})
    except Exception as e:
        print(f"  [teams] live lookup unavailable ({e}) — "
              "team corrections skipped this run")
        return {}
    out: dict = {}
    for p in data.get("people", []):
        tid = (p.get("currentTeam") or {}).get("id")
        if tid is None:
            continue
        out[str(p["id"])] = {
            "name": p.get("fullName"),
            "team_id": str(tid),
            "team_name": teams.get(str(tid), "Unknown"),
        }
    return out


def _sync_roster_teams(cached: dict, ids: set, live: dict) -> int:
    """Overwrite stale team fields on EXISTING roster_master entries.

    `run_roster_step` only adds players it has never seen. This is the
    other half: for players on today's slate whose cached team disagrees
    with the API's currentTeam, rewrite team_id + team_name in place.
    Mutates `cached`; returns the number of corrections.
    """
    if not live:
        return 0
    fixes = []
    for pid in ids:
        cur, new = cached.get(pid), live.get(pid)
        if not cur or not new:
            continue
        if str(cur.get("team_id") or "") != new["team_id"]:
            fixes.append((cur.get("name") or f"id {pid}",
                          cur.get("team_name") or "?", new["team_name"]))
            cur["team_id"] = new["team_id"]
            cur["team_name"] = new["team_name"]
    if fixes:
        detail = ", ".join(f"{n}: {o} → {w}" for n, o, w in fixes[:6])
        more = f", +{len(fixes) - 6} more" if len(fixes) > 6 else ""
        print(f"[roster] Updated team for {len(fixes)} player(s) "
              f"({detail}{more})")
    else:
        print("[roster] team check: all slate players already current")
    return len(fixes)


def correct_slate_teams(expected: bool) -> None:
    """Rewrite stale pitcher_team_id / batter_team_id on the predict frame.

    Runs right after the frame is rebuilt. The frame inherits both ids
    from the YTD box-score parquets, which lag a trade until the player
    appears for his new club — that is what puts "Jameson Taillon (CHC)"
    on a Toronto start. The dashboard's pitcher suffix and the morning
    report's bullpen join both key off pitcher_team_id, so correcting it
    here fixes every downstream surface at once.

    Best effort: any failure leaves the frame exactly as built.
    """
    path = MLB_PREDICT_EXPECTED if expected else MLB_PREDICT
    if not path.exists():
        return
    live = _current_team_map()
    if not live:
        return
    try:
        df = pd.read_parquet(path)
        tmap = {int(k): int(v["team_id"]) for k, v in live.items()}
        total = 0
        for id_col, team_col in (("pitcher_id", "pitcher_team_id"),
                                 ("starter_id", "pitcher_team_id"),
                                 ("batter_id", "batter_team_id")):
            if id_col not in df.columns or team_col not in df.columns:
                continue
            fresh = df[id_col].map(tmap)
            changed = fresh.notna() & (fresh != df[team_col])
            n = int(changed.sum())
            if n:
                df.loc[changed, team_col] = fresh[changed]
                total += n
        if total:
            df.to_parquet(path, index=False)
            print(f"  [teams] corrected {total} stale team id(s) in "
                  f"{path.name}")
        else:
            print(f"  [teams] {path.name}: all team ids already current")
    except Exception as e:
        print(f"  [teams] predict-frame correction skipped ({e})")


def run_roster_step() -> None:
    """Step 9: INCREMENTAL roster_master.json refresh — fetches ONLY the
    player IDs not already cached. Most days this skips the API entirely
    (new call-ups are rare), saving ~5s vs the prior full-refetch.

    ID source priority:
      1. Today's slate (mlbStats_today + mlbStats_today_expected if
         present) — narrow set (~200 ids), the only ones the dashboard
         actually needs name lookups for today.
      2. Full mlbStats.parquet — used when the cache is EMPTY (bootstrap)
         OR no slate file exists yet (e.g. pre-slate-build invocation).

    Both batter_id and pitcher_id are collected (the dashboard renders
    both names). Existing entries are preserved — we only ADD new ones."""
    banner("STEP 9: Roster lookup")

    cached: dict = {}
    if MLB_ROSTER.exists():
        try:
            cached = json.loads(MLB_ROSTER.read_text())
        except Exception as e:
            print(f"  ({MLB_ROSTER.name} unreadable: {e}; rebuilding)")
            cached = {}

    src_paths: list[Path] = []
    if MLB_DATA_TODAY.exists():
        src_paths.append(MLB_DATA_TODAY)
    if MLB_DATA_TODAY_EXPECTED.exists():
        src_paths.append(MLB_DATA_TODAY_EXPECTED)
    if not cached or not src_paths:
        # Bootstrap (empty cache) or no slate yet — use full mlbStats
        # so we cover all historical players in one pass.
        src_paths = [MLB_DATA_CACHED]

    ids: set[str] = set()
    for p in src_paths:
        df = pd.read_parquet(p, columns=["batter_id", "pitcher_id"])
        for col in ("batter_id", "pitcher_id"):
            s = pd.to_numeric(df[col], errors="coerce").dropna().astype("int64")
            ids |= set(s.astype(str))

    missing = sorted(pid for pid in ids if pid not in cached)
    merged = dict(cached)

    if missing:
        print(f"[roster] {len(missing)} new players not in cache — fetching from API "
              f"(of {len(ids)} total slate IDs; {len(cached)} already cached)")
        merged.update(build_player_lookup(
            missing, seasons=list(range(START_YEAR, TODAY.year + 1)),
        ))
    else:
        print(f"[roster] all {len(ids)} slate players found in cache")

    # Adding new players is only half the job. A player already in the
    # cache who changes clubs keeps his old team forever unless we
    # explicitly overwrite it — the trade-deadline failure mode. One API
    # call covers every slate player, new and cached alike.
    n_fixed = _sync_roster_teams(merged, ids, _current_team_map())

    if not missing and not n_fixed:
        return                       # nothing changed — leave the file alone

    MLB_ROSTER.write_text(json.dumps(merged, indent=2))
    print(f"Saved {MLB_ROSTER.name}: {len(merged)} players "
          f"(+{len(missing)} new, {n_fixed} team correction(s))")


# ======================================================================
#  Validation summary
# ======================================================================
def print_validation_summary(predict_only: bool) -> None:
    banner("VALIDATION SUMMARY")

    if predict_only:
        # Only files (re)built in --predict-only mode
        files = [
            ("mlbStats_predict.parquet", MLB_PREDICT),
            ("mlbStats_today.parquet", MLB_DATA_TODAY),
            ("schedule_today.parquet", SCHEDULE_TODAY),
            ("roster_master.json", MLB_ROSTER),
        ]
    else:
        files = [
            ("schedule_cached.pkl", CACHED),
            ("mlbStats.parquet", MLB_DATA_CACHED),
            ("mlb_ts.parquet", MLB_TS),
            ("mlbStats_predict.parquet", MLB_PREDICT),
            ("mlbStats_today.parquet", MLB_DATA_TODAY),
            ("schedule_today.parquet", SCHEDULE_TODAY),
            ("mlbStats_batterYTD.parquet", BATTER_YTD_PARQUET),
            ("mlbStats_pitcherYTD.parquet", PITCHER_YTD_PARQUET),
            ("statcast_raw.parquet", STATCAST_RAW),
            ("statcast_batter_rolling.parquet", STATCAST_BATTER),
            ("statcast_pitcher_rolling.parquet", STATCAST_PITCHER),
            ("roster_master.json", MLB_ROSTER),
        ]

    for name, path in files:
        if path.exists():
            size_mb = path.stat().st_size / 1024 / 1024
            if path.suffix == ".parquet":
                df = pd.read_parquet(path)
                date_col = "game_date" if "game_date" in df.columns else None
                if date_col:
                    dates = pd.to_datetime(df[date_col])
                    print(f"  {name:40s} {df.shape[0]:>8,} rows × {df.shape[1]:>3} cols  "
                          f"({size_mb:6.1f} MB)  {dates.min().date()} → {dates.max().date()}")
                else:
                    print(f"  {name:40s} {df.shape[0]:>8,} rows × {df.shape[1]:>3} cols  ({size_mb:6.1f} MB)")
            elif path.suffix == ".pkl":
                import pickle
                with open(path, "rb") as f:
                    data = pickle.load(f)
                print(f"  {name:40s} {len(data):>8,} entries ({size_mb:6.1f} MB)")
            elif path.suffix == ".json":
                data = json.loads(path.read_text())
                print(f"  {name:40s} {len(data):>8,} entries ({size_mb:6.1f} MB)")
        else:
            print(f"  {name:40s} MISSING")


# ======================================================================
#  Entry point
# ======================================================================
# ── Orchestration helpers ────────────────────────────────────────────────

PY = sys.executable


def _step(name: str, cmd: list[str], timings: dict, *, capture: bool = False,
          quiet: bool = False, sink: list[str] | None = None) -> int:
    """Run a subprocess step. Catches errors so one failure doesn't kill
    the pipeline. Returns the exit code. Times the step into `timings`.

    `quiet` swallows the step's stdout on SUCCESS — used for scoring in
    the daily run, where the HTML morning report replaces the terminal
    dump. On a non-zero exit the captured output is printed anyway, so a
    quiet step can never fail invisibly.

    `sink`, when given, receives the combined stdout+stderr regardless of
    quiet — it lets a caller pull a failure reason out of a quiet step
    without re-running it.
    """
    print()
    banner(name)
    print(f"  $ {' '.join(cmd)}")
    t0 = time.time()
    try:
        grab = capture or quiet or sink is not None
        result = subprocess.run(
            cmd, cwd=str(PROJECT_ROOT), check=False,
            stdout=subprocess.PIPE if grab else None,
            stderr=subprocess.PIPE if grab else None,
            text=True,
        )
        rc = result.returncode
        if sink is not None:
            sink.append((result.stdout or "") + (result.stderr or ""))
        if grab and (not quiet or rc != 0):
            if result.stdout: print(result.stdout, end="")
            if result.stderr: print(result.stderr, end="", file=sys.stderr)
        elif quiet and rc == 0:
            print("  (output suppressed — see the HTML morning report)")
    except Exception as e:
        rc = 1
        print(f"  ERROR launching step: {e}", file=sys.stderr)
        traceback.print_exc()
    elapsed = time.time() - t0
    timings[name] = (elapsed, rc)
    status = "OK" if rc == 0 else f"FAIL (exit {rc})"
    print(f"  [step] {name} → {status} in {elapsed:.1f}s")
    return rc


def _python_step(name: str, script: Path, args: list[str], timings: dict,
                 *, quiet: bool = False, sink: list[str] | None = None) -> int:
    """Run a project python script via the venv's interpreter."""
    return _step(name, [PY, str(script), *args], timings,
                 quiet=quiet, sink=sink)


def _morning_report(timings: dict) -> None:
    """Step 10: render data/morning_report.html. BEST EFFORT — never
    raises, never changes the pipeline's outcome.

    The report is a pure VIEW over artifacts that are already durable by
    the time this runs: prediction_log_*.csv, the data/history/ snapshots
    and the retrained models are all committed at step 9. So a failure
    here costs nothing a re-run can't fix, and must not mask a successful
    data + scoring + retrain pass.

    Quiet convention, same as scoring: stdout is suppressed on success,
    but a failure prints the captured output AND a one-line warning —
    quiet-on-success never applies to failures.

    Passes --open so the finished report lands in the browser at the end
    of a daily run. NOTE for anyone scheduling this: an unattended/cron
    invocation will also launch a browser. Drop the flag below if that
    becomes a problem.
    """
    if not SCRIPT_MORNING_REPORT.exists():
        print(f"\n  ⚠ Morning report failed to generate: "
              f"{SCRIPT_MORNING_REPORT.name} not found in py/")
        return

    out: list[str] = []
    try:
        rc = _python_step("morning_report", SCRIPT_MORNING_REPORT,
                          ["--open"], timings, quiet=True, sink=out)
    except Exception as e:
        # _step already guards subprocess errors; this is the last-resort
        # net so an unexpected failure in the step machinery itself still
        # can't take the pipeline down.
        print(f"\n  ⚠ Morning report failed to generate: {e}")
        return

    if rc != 0:
        blob = "".join(out).strip().splitlines()
        reason = next((ln.strip() for ln in reversed(blob) if ln.strip()),
                      f"exit code {rc}")
        print(f"\n  ⚠ Morning report failed to generate: {reason}")
        print("    (pipeline continues — data, scoring and models are "
              "already saved)")
        return

    try:
        rel = MORNING_REPORT_HTML.relative_to(PROJECT_ROOT)
    except ValueError:
        rel = MORNING_REPORT_HTML
    if MORNING_REPORT_HTML.exists():
        print(f"  Morning report → {rel}")
    else:
        print(f"\n  ⚠ Morning report failed to generate: {rel} was not "
              "written despite a clean exit")


def _run_data_refresh(timings: dict) -> None:
    """In-process: full historical data refresh (Steps 1-7) + roster
    (Step 9). The today-slate build (Step 8) is intentionally NOT here —
    it runs later, via _run_slate_build, AFTER retrain so a missing-lineup
    slate failure can't block the day's retrain. Falls back gracefully on
    any exception so the rest of the chain can still run."""
    print()
    banner("STEP 1-7 — FULL DATA REFRESH")
    t0 = time.time()
    rc = 0
    try:
        run_full_refresh()
        run_roster_step()
    except Exception as e:
        rc = 1
        print(f"  ERROR in data refresh: {e}", file=sys.stderr)
        traceback.print_exc()
    timings["data_refresh"] = (time.time() - t0, rc)


def _run_slate_build(timings: dict) -> int:
    """Step 8: build today's prediction slate. NON-FATAL by design.

    When lineups haven't posted yet, today_mlb_data raises
    ValueError("No meta data available …") which run_predict_step turns
    into sys.exit(2) (a SystemExit). Neither that nor any other slate
    error should abort the pipeline — by the time this runs, retrain has
    already completed (the day's critical work). Both SystemExit and
    Exception are caught here and downgraded to a warning so the
    downstream landscape + summary steps still run. Returns the step's
    exit code (0 = slate built, non-zero = skipped/failed)."""
    print()
    banner("STEP 8 — BUILD TODAY'S SLATE")
    t0 = time.time()
    rc = 0
    try:
        run_predict_step(expected=False)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
        print(f"  WARNING: slate build skipped (exit {rc}) — lineups likely "
              f"have not posted yet. Continuing; retrain already completed.")
    except Exception as e:
        rc = 1
        print(f"  WARNING: slate build failed ({e}) — continuing. "
              f"Retrain already completed.", file=sys.stderr)
        traceback.print_exc()
    timings["slate_build"] = (time.time() - t0, rc)
    return rc


def _run_predict_frame(expected: bool, timings: dict) -> None:
    """In-process: rebuild today's prediction parquet (Step 8). Required
    before predict_hits.py / predict_hits_rebuild.py can read the slate."""
    label = "STEP 8 — REBUILD PREDICT FRAME" + (" (EXPECTED)" if expected else "")
    print()
    banner(label)
    t0 = time.time()
    rc = 0
    try:
        run_predict_step(expected=expected)
        # Overwrite team ids the box-score parquets got wrong (traded
        # players who haven't yet appeared for the new club). Must run
        # after the frame is written, before any inference reads it.
        correct_slate_teams(expected=expected)
        if not expected:
            run_roster_step()
    except Exception as e:
        rc = 1
        print(f"  ERROR rebuilding predict frame: {e}", file=sys.stderr)
        traceback.print_exc()
    timings["predict_frame" + ("_expected" if expected else "")] = (time.time() - t0, rc)


# Sub-script paths
PY_DIR = PROJECT_ROOT / "py"
SCRIPT_PREDICT_HITS         = PY_DIR / "predict_hits.py"
SCRIPT_PREDICT_HITS_REBUILD = PY_DIR / "predict_hits_rebuild.py"
# v1 (any-hit) parallel models — run alongside the current production /
# rebuild scripts. Outputs go to data/hit_predictions_v1.csv and
# data/hit_predictions_rebuild_v1.csv; nothing in the starter-only path
# is touched.
SCRIPT_PREDICT_HITS_V1         = PY_DIR / "predict_hits_v1.py"
SCRIPT_PREDICT_HITS_REBUILD_V1 = PY_DIR / "predict_hits_rebuild_v1.py"
# v2 models — same pattern. Each script writes TWO CSVs (starter +
# any-hit) per model family. Gated on artifact existence so the pipeline
# keeps working before v2 training has been run.
SCRIPT_PREDICT_HITS_V2         = PY_DIR / "predict_hits_v2.py"
SCRIPT_PREDICT_HITS_REBUILD_V2 = PY_DIR / "predict_hits_rebuild_v2.py"
# Phase 3 — multi-pathway Keras (batter + pitcher embeddings get their
# own matchup pathway before merging with stat pathways). Writes
# data/hit_predictions_phase3.csv.
SCRIPT_PREDICT_HITS_PHASE3     = PY_DIR / "predict_hits_phase3.py"
# Optuna-optimized any-hit models — one script runs BOTH the LGBM opt
# and the Phase 3 opt and writes two CSVs (hit_predictions_opt_anyhit,
# hit_predictions_phase3_opt). Gated on artifact existence so a fresh
# clone keeps working until the opt trainers have been run.
SCRIPT_PREDICT_HITS_OPT        = PY_DIR / "predict_hits_opt.py"
# 26-feature LGBM (4th active model). Gated on hit_model.opt_26.joblib;
# writes hit_predictions_opt_26.csv. Runs after the other inference
# scripts in the post-predict chain.
SCRIPT_PREDICT_HITS_OPT_26     = PY_DIR / "predict_hits_opt_26.py"
# 5th active model — v1 BA280 variant (single LGBM v1 architecture trained
# only on entering-BA >= .280 rows). Gated on hit_model.v1_anyhit_ba280.joblib;
# writes hit_predictions_v1_ba280.csv. Runs after the other inference scripts.
SCRIPT_PREDICT_HITS_V1_BA280   = PY_DIR / "predict_hits_v1_ba280.py"
# Shared slate-feature pre-builder. Computes ALL per-(batter, game_id)
# features ONCE and writes data/_slate_features.parquet so the inference
# scripts can skip the expensive snapshot computation (each one currently
# re-loads statcast_raw + mlbStats + pyd and recomputes every snapshot).
# Each inference builder reads the cache and falls back to its own
# computation on any mismatch / load failure, so this is purely a speedup.
SCRIPT_BUILD_SLATE_FEATURES    = PY_DIR / "build_slate_features.py"
SCRIPT_BTS_DASHBOARD        = PY_DIR / "bts_dashboard.py"
SCRIPT_PITCHER_LANDSCAPE    = PY_DIR / "pitcher_landscape.py"
SCRIPT_SCORE_PREDICTIONS    = PY_DIR / "score_predictions.py"
SCRIPT_MORNING_REPORT       = PY_DIR / "morning_report.py"
MORNING_REPORT_HTML         = PROJECT_ROOT / "data" / "morning_report.html"

# ── training scripts ──
# Ordered so the cheaper LGBM models come first; the heavier Keras
# rebuilds + Phase 3 follow. One sequential pass on retrain. Each
# script trains in-place; bundles overwrite their modeling/*.joblib /
# *.keras targets atomically.
MODELING_DIR = PROJECT_ROOT / "modeling"
TRAIN_SCRIPTS: tuple[tuple[str, Path], ...] = (
    # PARED-DOWN 4-MODEL SET. The first N_SEQUENTIAL_LGBM entries are the
    # fast LightGBM trainers (run sequentially); the rest are Keras models
    # (run in parallel). The other 8 legacy trainers (production_pa,
    # production_v1_anyhit, production_v2_*, rebuild_embedding_v2,
    # rebuild_embedding_v1_anyhit, rebuild_embedding_v2_starter,
    # train_phase3) are kept on disk for reference but are NOT in the
    # active retrain list. Re-add them here if needed.
    ("train_production_opt_anyhit", MODELING_DIR / "train_production_opt_anyhit.py"),
    ("train_production_opt_26",     MODELING_DIR / "train_production_opt_26.py"),
    ("train_phase3_opt",            MODELING_DIR / "train_phase3_opt.py"),
    ("rebuild_embedding_v2_anyhit", MODELING_DIR / "rebuild_embedding_v2_anyhit.py"),
)
# First N entries are fast LightGBM trainers run SEQUENTIALLY before the
# Keras models (the remainder) train in parallel.
N_SEQUENTIAL_LGBM = 2


def _retrain_all_models(timings: dict) -> None:
    """Retrain the production models. LGBM-OPT trains FIRST sequentially
    (fast, ~40s), then the two Keras models (Phase 3 + Rebuild v2) train
    IN PARALLEL via Popen — both are independent compute jobs and the
    Keras-stage wall-time becomes max(P3, v2) instead of sum.

    Per-process stdout/stderr is redirected to .retrain_<name>.log temp
    files (NOT subprocess.PIPE — Keras' verbose output would fill a 64KB
    pipe buffer and deadlock the child without a draining reader). The
    logs are read + replayed sequentially after both finish, then deleted,
    so the console output stays readable instead of interleaving two live
    training streams. A failure in either Keras process is reported but
    does NOT abort the other — they're launched independently."""
    print()
    banner(f"RETRAIN — {len(TRAIN_SCRIPTS)} models (LGBM sequential, Keras parallel)")
    if not TRAIN_SCRIPTS:
        return

    # Stage 1 — the fast LightGBM trainers (LGBM-OPT + LGBM-26),
    # sequentially, via the existing live-streaming path.
    for name0, script0 in TRAIN_SCRIPTS[:N_SEQUENTIAL_LGBM]:
        if script0.exists():
            _python_step(name0, script0, [], timings)
        else:
            print(f"  (skip {name0} — {script0.name} missing)")

    # Stage 2 — Phase 3 + Rebuild v2 concurrently.
    parallel = [(n, s) for (n, s) in TRAIN_SCRIPTS[N_SEQUENTIAL_LGBM:] if s.exists()]
    for n, s in TRAIN_SCRIPTS[N_SEQUENTIAL_LGBM:]:
        if not s.exists():
            print(f"  (skip {n} — {s.name} missing)")
    if not parallel:
        return

    print()
    banner(f"RETRAIN (parallel) — {' + '.join(n for n, _ in parallel)}")
    procs = []  # list of (name, script, Popen, log_fh, log_path, t0)
    for name, script in parallel:
        cmd = [PY, str(script)]
        log_path = PROJECT_ROOT / f".retrain_{name}.log"
        log_fh = open(log_path, "w", buffering=1)
        print(f"  $ {' '.join(cmd)}  → {log_path.name}")
        t0 = time.time()
        try:
            p = subprocess.Popen(
                cmd, cwd=str(PROJECT_ROOT),
                stdout=log_fh, stderr=subprocess.STDOUT, text=True,
            )
        except Exception as e:
            print(f"  ERROR launching {name}: {e}", file=sys.stderr)
            traceback.print_exc()
            log_fh.close()
            try: log_path.unlink()
            except OSError: pass
            timings[name] = (0.0, 1)
            continue
        procs.append((name, script, p, log_fh, log_path, t0))

    # Wait for ALL to finish before replaying any output (so we don't
    # block on the slow one while the fast one's logs sit unread).
    results = []
    for name, script, p, log_fh, log_path, t0 in procs:
        rc = p.wait()
        log_fh.close()
        elapsed = time.time() - t0
        timings[name] = (elapsed, rc)
        try:
            out = log_path.read_text()
        except OSError as e:
            out = f"(could not read {log_path.name}: {e})\n"
        results.append((name, rc, elapsed, out, log_path))

    # Replay logs sequentially under a banner per process. Cleanup last.
    for name, rc, elapsed, out, log_path in results:
        print()
        banner(f"{name} — captured output  ({elapsed:.1f}s, rc={rc})")
        print(out, end="" if out.endswith("\n") else "\n")
        status = "OK" if rc == 0 else f"FAIL (exit {rc})"
        print(f"  [step] {name} → {status} in {elapsed:.1f}s")
        try: log_path.unlink()
        except OSError: pass


def _should_run_scoring() -> bool:
    """True if at least one prediction_log_*.csv exists with rows,
    meaning there's something for score_predictions.py to score."""
    data_dir = PROJECT_ROOT / "data"
    if not data_dir.exists():
        return False
    for log in data_dir.glob("prediction_log*.csv"):
        try:
            # Cheap check: file exists and is non-trivial (> 1 line = has data).
            with open(log) as f:
                next(f)         # header
                next(f)         # at least one data row
            return True
        except (StopIteration, OSError):
            continue
    return False


def _pitcher_landscape(timings: dict, no_open: bool) -> None:
    """Render BOTH pitcher landscapes — data/statcast_trends.html (2D
    daily scan) and data/pitcher_landscape_3d.html (3D explorer).

    Only --expected reaches this. The landscapes are never rendered
    automatically: the default flow and --no-retrain leave them alone so
    a routine data/retrain run never opens a browser. Always regenerates
    (no skip-if-already-today check) — if you asked for --expected you
    asked for fresh landscapes."""
    args = ["--no-open"] if no_open else []
    _python_step("pitcher_landscape", SCRIPT_PITCHER_LANDSCAPE, args, timings)


def _post_predict_chain(expected: bool, no_open: bool, timings: dict,
                        *, console_picks: bool = False,
                        skip_dashboard: bool = False) -> None:
    """The downstream scripts that run AFTER the predict frame is rebuilt:
    predict_hits, predict_hits_rebuild, then bts_dashboard (combined Picks
    + H2H Context tabs).

    bts_dashboard is last because its Dash server BLOCKS until Ctrl-C.
    `--no-open` runs the dashboard in static-HTML-only mode and skips the
    Dash server.

    `console_picks=True` adds the dashboard's `--console-picks` flag so
    the Top-10 TGT-only consensus picks print to stdout before the
    Dash server (or static HTML) takes over. Used by --predict-only.

    `skip_dashboard=True` returns after the inference scripts WITHOUT
    invoking bts_dashboard at all — used by the default flow so it can
    insert other steps (landscape) between inference and the eventual
    dashboard launch.
    """
    extra = ["--expected"] if expected else []
    # `extra` flows to every predict_hits*.py invocation; only the
    # dashboard understands --console-picks, so it goes into a
    # dashboard-only arg list below.
    dash_extra = list(extra) + (["--console-picks"] if console_picks else [])

    # Shared feature pre-build — runs ONCE before any inference. Each
    # inference script's builder detects data/_slate_features.parquet and
    # uses it instead of recomputing snapshots. Failure here is NON-FATAL:
    # without the cache, the inference scripts fall back to their own
    # full builders (slower but correct).
    if SCRIPT_BUILD_SLATE_FEATURES.exists():
        _python_step("build_slate_features", SCRIPT_BUILD_SLATE_FEATURES,
                     extra, timings)
    else:
        print(f"  (skip build_slate_features — {SCRIPT_BUILD_SLATE_FEATURES.name} missing)")

    # PARED-DOWN 4-MODEL PREDICT FLOW:
    #   1. predict_hits_opt.py        → LGBM-OPT + P3-OPT (writes 2 CSVs)
    #   2. predict_hits_rebuild_v2.py → v2r_a (writes the any-hit CSV)
    #   3. predict_hits_opt_26.py     → LGBM-26 (writes hit_predictions_opt_26.csv)
    # The other 5 predict scripts (predict_hits[_rebuild][_v1], _v2,
    # _phase3) are kept on disk for reference but NOT invoked.

    opt_lgbm_model = PROJECT_ROOT / "modeling" / "hit_model.opt_anyhit.joblib"
    opt_p3_model   = PROJECT_ROOT / "modeling" / "phase3_opt_anyhit.keras"
    if opt_lgbm_model.exists() or opt_p3_model.exists():
        _python_step("predict_hits_opt", SCRIPT_PREDICT_HITS_OPT, extra, timings)
    else:
        print(f"  (skip predict_hits_opt — neither opt model built yet)")

    # Only the any-hit rebuild model remains (the starter model was
    # retired) — gate on it alone so the predict step still runs.
    v2_reb_anyhit   = PROJECT_ROOT / "modeling" / "rebuild_embedding_v2_anyhit.keras"
    if v2_reb_anyhit.exists():
        _python_step("predict_hits_rebuild_v2",
                     SCRIPT_PREDICT_HITS_REBUILD_V2, extra, timings)
    else:
        print(f"  (skip predict_hits_rebuild_v2 — missing: {v2_reb_anyhit.name})")

    # 4th model — 26-feature LGBM. Runs after the others; gated on its
    # bundle so a clone without it built keeps working.
    opt_26_model = PROJECT_ROOT / "modeling" / "hit_model.opt_26.joblib"
    if opt_26_model.exists():
        _python_step("predict_hits_opt_26", SCRIPT_PREDICT_HITS_OPT_26, extra, timings)
    else:
        print(f"  (skip predict_hits_opt_26 — {opt_26_model.name} not built yet)")

    # 5th model — v1 BA280 variant. Gated on its bundle so a clone without it
    # built keeps working (the other 4 models are unaffected).
    v1_ba280_model = PROJECT_ROOT / "modeling" / "hit_model.v1_anyhit_ba280.joblib"
    if v1_ba280_model.exists():
        _python_step("predict_hits_v1_ba280", SCRIPT_PREDICT_HITS_V1_BA280, extra, timings)
    else:
        print(f"  (skip predict_hits_v1_ba280 — {v1_ba280_model.name} not built yet)")

    if skip_dashboard:
        return
    if no_open:
        # Headless: write static HTMLs (bts_heatmap.html + h2h_context.html),
        # skip the Dash server.
        dash_args = list(dash_extra) + ["--no-serve", "--no-open"]
        _python_step("bts_dashboard (static)", SCRIPT_BTS_DASHBOARD, dash_args, timings)
    else:
        # Live: launch the Dash app. Blocks until Ctrl-C — must be LAST.
        # Uses Popen (not subprocess.run) so Ctrl-C is intercepted here for
        # an explicit terminate→kill shutdown of the child. Stdout/stderr
        # are inherited (no PIPE) so the dashboard's own logs flow through —
        # capturing them would also break the dashboard's in-process Timer
        # that opens the browser after the server starts. Browser-open is
        # OWNED BY the dashboard process (single Timer); we intentionally do
        # NOT call webbrowser.open() here, so there's no ERR_CONNECTION_REFUSED
        # tab from a too-early open racing the server bind.
        print()
        banner("BTS DASHBOARD — interactive Dash app (Ctrl-C to stop)")
        cmd = [PY, str(SCRIPT_BTS_DASHBOARD), *dash_extra]
        print(f"  $ {' '.join(cmd)}")
        timings["bts_dashboard"] = (None, None)  # blocking
        proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT))
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            print("\n  (BTS dashboard stopped)")


def _launch_interactive_dashboard(timings: dict, expected: bool,
                                  console_picks: bool = False) -> None:
    """Launch the interactive Dash server as a final BLOCKING step
    (until Ctrl-C). Same Popen + terminate→kill shutdown pattern that
    _post_predict_chain uses for the --expected / --predict-only live
    dashboard. Browser-open is owned by the dashboard process (single
    in-process Timer), so we intentionally do NOT call webbrowser.open
    here — that's what eliminates the ERR_CONNECTION_REFUSED race.

    `console_picks=True` adds the dashboard's --console-picks flag so the
    Top-10 TGT-only consensus picks print to stdout BEFORE the Dash
    server takes over (one invocation handles spec steps 14 + 15 in the
    default flow: picks print first, then server launches)."""
    dash_extra = ["--expected"] if expected else []
    if console_picks:
        dash_extra.append("--console-picks")
    print()
    banner("BTS DASHBOARD — interactive Dash app (Ctrl-C to stop)")
    cmd = [PY, str(SCRIPT_BTS_DASHBOARD), *dash_extra]
    print(f"  $ {' '.join(cmd)}")
    timings["bts_dashboard"] = (None, None)  # blocking
    proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT))
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        print("\n  (BTS dashboard stopped)")


def _print_summary(timings: dict, *, mode: str, dash_running: bool) -> None:
    print()
    banner(f"DONE — mode: {mode}")
    for name, (elapsed, rc) in timings.items():
        if elapsed is None:
            print(f"  {name:<32s}  (blocking — ran to user Ctrl-C)")
        else:
            status = "OK" if rc == 0 else f"FAIL ({rc})"
            print(f"  {name:<32s}  {elapsed:>6.1f}s  {status}")
    if dash_running:
        print("\n  H2H Dash had been running at http://127.0.0.1:8050")


# ── Main ─────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BTSmlb daily workflow — single entry point.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Modes are mutually exclusive at the semantic level (last one set
    # wins on the priority order below). We don't enforce with an
    # argparse group so existing scripts that pass multiple flags keep
    # working with predictable precedence.
    parser.add_argument("--expected", action="store_true",
        help="Morning slate prep — the only mode that produces browser "
             "output: both pitcher landscapes (statcast_trends.html + "
             "pitcher_landscape_3d.html) + all predict scripts with "
             "--expected + dashboard.")
    parser.add_argument("--predict-only", action="store_true",
        help="After lineups post: all predict scripts on real lineups + "
             "dashboard (opens browser).")
    parser.add_argument("--score", action="store_true",
        help="Standalone re-scoring: just score_predictions.py, nothing else.")
    parser.add_argument("--no-retrain", action="store_true",
        help="Default flow minus retrain. Data update + score. "
             "For days when you're in a hurry.")
    parser.add_argument("--retrain-only", action="store_true",
        help=f"Just retrain the {len(TRAIN_SCRIPTS)} production models — "
             "no data fetch, no scoring.")
    parser.add_argument("--no-open", action="store_true",
        help="Suppress browser auto-opens. With --expected / --predict-only "
             "swaps the Dash server for static-only HTML output.")
    # Retired: skipping the morning expected-lineup predictions IS the
    # default now. Still accepted (hidden, no-op) so muscle memory and any
    # old invocation don't die on "unrecognized argument".
    parser.add_argument("--no-expected", action="store_true",
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.no_expected:
        print("  (note: --no-expected is now the default and does nothing — "
              "use --expected to opt IN to the slate + dashboard)")

    # Mode resolution priority: standalone modes first, then morning
    # variants, then default. Each mode is self-contained.
    if args.retrain_only:
        mode = "retrain_only"
    elif args.score:
        mode = "score"
    elif args.expected:
        mode = "expected"
    elif args.predict_only:
        mode = "predict_only"
    elif args.no_retrain:
        mode = "no_retrain"
    else:
        mode = "default"

    timings: dict = {}
    dash_running = False

    # ── DEFAULT (no flags) — 10-step spec ──
    #   1-7  Data refresh (+ roster)
    #   8    Score yesterday's predictions (quiet — see step 10)
    #   9    Retrain 3 models (LGBM sequential, Keras parallel)
    #   10   Render data/morning_report.html + open it (never fatal)
    # Stops there. The morning expected-lineup slate, the dashboard and
    # the two pitcher landscapes are opt-in via --expected — nothing
    # BLOCKS the terminal. Step 10 does open a browser tab on success;
    # if this is ever scheduled unattended, drop the --open in
    # _morning_report.
    if mode == "default":
        _run_data_refresh(timings)                                  # 1-7
        if _should_run_scoring():                                   # 8
            # Quiet: the per-pick detail lives in the HTML morning report
            # now, not the terminal. prediction_log_*.csv and the
            # data/history/ snapshots are still written exactly as before
            # — only the console dump is suppressed, and only on success.
            _python_step("score_predictions", SCRIPT_SCORE_PREDICTIONS,
                         [], timings, quiet=True)
        else:
            print("  (skip score_predictions — no prediction_log_*.csv "
                  "with data yet)")
        _retrain_all_models(timings)                                # 9
        _morning_report(timings)                                    # 10
        print_validation_summary(predict_only=False)
        _print_summary(timings, mode=mode, dash_running=False)
        print(f"\nData updated, predictions scored, "
              f"{len(TRAIN_SCRIPTS)} models retrained.")
        print("Run `python run_pipeline.py --expected` for the morning "
              "slate + dashboard + landscapes.")
        return

    # ── --no-retrain ──
    #   Same as default but skip retrain. Slate build is still non-fatal
    #   (it moved out of _run_data_refresh into _run_slate_build). Like
    #   the default flow, renders nothing — use --expected for that.
    if mode == "no_retrain":
        _run_data_refresh(timings)
        if _should_run_scoring():
            _python_step("score_predictions", SCRIPT_SCORE_PREDICTIONS, [], timings)
        else:
            print("  (skip score_predictions — no prediction_log_*.csv "
                  "with data yet)")
        _run_slate_build(timings)
        print_validation_summary(predict_only=False)
        _print_summary(timings, mode=mode, dash_running=False)
        print("\nData updated and scored. Retrain skipped.")
        return

    # ── --retrain-only ──
    if mode == "retrain_only":
        _retrain_all_models(timings)
        _print_summary(timings, mode=mode, dash_running=False)
        return

    # ── --score ──
    if mode == "score":
        _python_step("score_predictions", SCRIPT_SCORE_PREDICTIONS, [], timings)
        _print_summary(timings, mode=mode, dash_running=False)
        return

    # ── --expected / --predict-only ──
    # Both require an earlier data refresh (predict frame inputs).
    if mode in ("expected", "predict_only"):
        missing = [p for p in PREDICT_ONLY_REQUIRED if not p.exists()]
        if missing:
            print(f"ERROR: --{mode.replace('_', '-')} requires a prior "
                  "full pipeline run.")
            print("Missing files:")
            for p in missing:
                print(f"  - {p.relative_to(PROJECT_ROOT)}")
            print("\nRun a full refresh first: python run_pipeline.py")
            sys.exit(1)

        # --expected: always render BOTH pitcher landscapes first
        # (statcast_trends.html + pitcher_landscape_3d.html). This is the
        # only path that produces them — nothing renders them
        # automatically.
        # --predict-only: skip landscapes (lineups already posted; user
        # is past the morning-planning phase).
        if mode == "expected":
            _pitcher_landscape(timings, no_open=args.no_open)

        _run_predict_frame(expected=(mode == "expected"), timings=timings)

        if not args.no_open:
            dash_running = True
        _post_predict_chain(expected=(mode == "expected"),
                            no_open=args.no_open, timings=timings,
                            console_picks=(mode == "predict_only"))

        print_validation_summary(predict_only=True)
        _print_summary(timings, mode=mode, dash_running=dash_running)

        if not dash_running:
            print("\nPredictions complete. Heatmap + H2H context written "
                  "to data/. Re-run without --no-open to launch the Dash app.")
        return


if __name__ == "__main__":
    main()
