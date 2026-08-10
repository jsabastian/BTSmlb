"""
Statcast integration for BTSmlb.

Pulls pitch-level Statcast data via pybaseball, caches it, and builds
rolling per-game features for batters and pitchers (30-game window,
shifted pre-game so no leakage).

Join keys are MLBAM IDs:
    game_pk  == mlbStats.game_id
    batter   == mlbStats.batter_id
    pitcher  == mlbStats.pitcher_id

All rolling features are computed with shift(1) before rolling so the
value attached to a game reflects only that player's prior games.
"""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, date
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from pybaseball import statcast, cache

cache.enable()

# ── Pitch-type taxonomy (Savant codes) ──
FASTBALL_CODES  = {"FF", "SI", "FC", "FT", "FA"}
BREAKING_CODES  = {"SL", "CU", "KC", "ST", "SV", "CS", "SC"}
OFFSPEED_CODES  = {"CH", "FS", "FO", "KN", "EP"}
FOURSEAM_CODES  = {"FF", "FA"}

# ── Zone definition (Savant) ──
#   zones 1-9  = in the strike zone
#   zones 11-14 = out of zone (corners of the larger box)
IN_ZONE_VALUES  = {1, 2, 3, 4, 5, 6, 7, 8, 9}
OUT_OF_ZONE_VALUES = {11, 12, 13, 14}

# ── Descriptions indicating a swing ──
SWING_DESCRIPTIONS = {
    "swinging_strike", "swinging_strike_blocked",
    "foul", "foul_tip", "foul_bunt", "missed_bunt",
    "hit_into_play", "hit_into_play_no_out",
    "hit_into_play_score",
}
WHIFF_DESCRIPTIONS = {"swinging_strike", "swinging_strike_blocked"}

# ── League-average fallbacks (MLB 2022-2024 rough averages) ──
# Applied when a player has no Statcast history (rookie call-ups, etc.).
LEAGUE_DEFAULTS_BATTER = {
    # Quality of contact
    "sc_ev_avg":            88.5,
    "sc_ev_max":            105.0,
    "sc_hardhit_rate":      0.36,
    "sc_barrel_rate":       0.075,
    "sc_xba":               0.245,
    "sc_xwoba":             0.315,
    "sc_xslg":              0.410,
    # Plate outcomes
    "sc_bb_rate":           0.085,
    # Plate discipline
    "sc_zone_rate":         0.49,
    "sc_swing_rate":        0.47,
    "sc_batter_whiff_rate": 0.25,
    "sc_batter_chase_rate": 0.30,
    "sc_zone_swing_rate":   0.68,
    "sc_fstrike_rate":      0.62,
    # Batted-ball trajectory
    "sc_gb_rate":           0.43,
    "sc_fb_rate":           0.36,
    "sc_ld_rate":           0.20,
    # Spray
    "sc_pull_rate":         0.38,
    "sc_oppo_rate":         0.25,
    # Batch 1 novel signals (added 2026-05-05)
    "sc_flareburner_rate":  0.23,   # launch_speed_angle == 4 (Flare/Burner)
    "sc_solid_rate":        0.06,   # launch_speed_angle == 5 (Solid)
    "sc_edge_rate":         0.49,   # pitches faced in Statcast zones 11-14
    "sc_firstpitch_swing":  0.32,   # first-pitch swing rate (batter aggression)
}
LEAGUE_DEFAULTS_PITCHER = {
    # Pitch mix and stuff
    "sc_fb_velo":           93.5,
    "sc_whiff_rate":        0.235,
    "sc_chase_rate":        0.295,
    "sc_xwoba_against":     0.315,
    "sc_fb_pct":            0.55,
    "sc_breaking_pct":      0.30,
    "sc_offspeed_pct":      0.15,
    # Zone / command
    "sc_p_zone_rate":       0.49,
    "sc_p_csw_rate":        0.30,
    "sc_p_fstrike_rate":    0.62,
    # Batted-ball profile allowed
    "sc_p_gb_rate":         0.43,
    "sc_p_fb_rate":         0.36,
    "sc_p_ld_rate":         0.20,
    # Spin
    "sc_p_spin_avg":        2280.0,
    "sc_p_spin_ff":         2300.0,
    "sc_p_spin_sl":         2420.0,
    # Batch 1 novel signals (added 2026-05-05)
    "sc_p_flareburner_rate": 0.23,   # batters' Flare/Burner rate against this pitcher
    "sc_p_solid_rate":       0.06,   # batters' Solid contact rate against this pitcher
    "sc_p_edge_rate":        0.47,   # share of pitches thrown in zones 11-14
    "sc_p_ch_velo":          85.8,   # CH/FS family avg velo
    "sc_p_sl_velo":          84.4,   # SL/ST/SV family avg velo
    "sc_p_cu_velo":          78.8,   # CU/KC family avg velo
    # Batch 2 (2026-05-05, pitcher-only): spray, LSA decomposition, popup.
    # Defaults set from empirical mean of pitcher_rolling (non-null computed
    # values across 2022-2026) to avoid biasing cold-start rookies.
    "sc_p_pull_rate":        0.43,   # batters' pull rate on BBE allowed
    "sc_p_straight_rate":    0.28,   # batters' middle-spray rate on BBE allowed
    "sc_p_oppo_rate":        0.28,   # batters' oppo rate on BBE allowed
    "sc_p_weak_rate":        0.04,   # launch_speed_angle == 1 (Weak) allowed
    "sc_p_topped_rate":      0.30,   # launch_speed_angle == 2 (Topped) allowed
    "sc_p_under_rate":       0.24,   # launch_speed_angle == 3 (Under) allowed
    "sc_p_popup_rate":       0.07,   # bb_type == "popup" allowed
}


# ======================================================================
#  1. Raw pitch-level pull with incremental append
# ======================================================================
def fetch_statcast_incremental(
    start_dt:   str,
    end_dt:     str,
    cache_path: Path,
    season_checkpoint: bool = True,
) -> pd.DataFrame:
    """
    Fetch Statcast pitch-level data between start_dt and end_dt.

    If `cache_path` already exists, skip dates that are already stored
    and append only the missing range.  Saves incrementally after each
    season when `season_checkpoint=True`.

    Returns the full cached DataFrame (existing + new).
    """
    cache_path = Path(cache_path)
    start = pd.to_datetime(start_dt).date()
    end   = pd.to_datetime(end_dt).date()

    existing = None
    if cache_path.exists():
        existing = pd.read_parquet(cache_path)
        existing["game_date"] = pd.to_datetime(existing["game_date"]).dt.date
        have_max = existing["game_date"].max()
        # Resume the day after the last cached date
        start = max(start, have_max + pd.Timedelta(days=1).to_pytimedelta())
        print(f"  [cache] existing {len(existing):,} rows, resume from {start}")

    if start > end:
        print(f"  [cache] nothing to fetch (start {start} > end {end})")
        return existing if existing is not None else pd.DataFrame()

    # Pull season-by-season so we can checkpoint
    chunks = []
    cur = start
    while cur <= end:
        season_end = date(cur.year, 12, 31)
        chunk_end  = min(season_end, end)
        print(f"  [fetch] {cur} → {chunk_end}")
        df = statcast(start_dt=str(cur), end_dt=str(chunk_end))
        if len(df) > 0:
            df["game_date"] = pd.to_datetime(df["game_date"]).dt.date
            chunks.append(df)
            print(f"    pulled {len(df):,} pitches")
        else:
            print("    no data")

        if season_checkpoint and chunks:
            # Save after each season boundary
            partial = pd.concat(chunks, ignore_index=True)
            combined = pd.concat([existing, partial], ignore_index=True) if existing is not None else partial
            combined = combined.drop_duplicates(subset=["game_pk", "at_bat_number", "pitch_number"], keep="last")
            combined.to_parquet(cache_path, index=False)
            print(f"    checkpoint saved: {len(combined):,} total rows")

        cur = date(cur.year + 1, 1, 1)

    if not chunks:
        return existing if existing is not None else pd.DataFrame()

    new = pd.concat(chunks, ignore_index=True)
    combined = pd.concat([existing, new], ignore_index=True) if existing is not None else new
    combined = combined.drop_duplicates(subset=["game_pk", "at_bat_number", "pitch_number"], keep="last")
    combined.to_parquet(cache_path, index=False)
    print(f"  [save] {len(combined):,} total rows → {cache_path.name}")
    return combined


# ======================================================================
#  2. Chase rate helper (pitch-level → per-game totals)
# ======================================================================
def _pitch_flags(pitches: pd.DataFrame) -> pd.DataFrame:
    """Add boolean flags used by both batter and pitcher rollups."""
    p = pitches.copy()

    # ── Discipline flags (all pitches) ──
    p["_is_swing"]          = p["description"].isin(SWING_DESCRIPTIONS)
    p["_is_whiff"]          = p["description"].isin(WHIFF_DESCRIPTIONS)
    p["_is_called_strike"]  = p["description"].eq("called_strike")
    p["_is_inz"]            = p["zone"].isin(IN_ZONE_VALUES)
    p["_is_ooz"]            = p["zone"].isin(OUT_OF_ZONE_VALUES)
    p["_is_chase"]          = p["_is_swing"] & p["_is_ooz"]
    p["_is_inz_swing"]      = p["_is_swing"] & p["_is_inz"]

    # ── PA-level flags ──
    events_str = p["events"].astype(str).str.strip()
    p["_is_pa_end"] = events_str.ne("") & events_str.ne("nan") & events_str.ne("None") & events_str.ne("<NA>")
    p["_is_walk"]   = events_str.isin(["walk", "intent_walk"])

    # ── First pitch of PA ──
    p["_is_first_pitch"]  = (p["balls"] == 0) & (p["strikes"] == 0)
    # Savant F-strike convention: first pitch with type != 'B' (foul / strike / in-play)
    p["_is_first_strike"] = p["_is_first_pitch"] & (p["type"].astype(str) != "B")

    # ── BBE (balls in play) — use `type == 'X'`, not description or launch_speed ──
    # launch_speed is populated on fouls too (~490K fouls in the raw data); `type == 'X'`
    # is the canonical Savant flag for true batted-ball-event rows.
    p["_is_bbe"]     = p["type"].astype(str).eq("X")
    p["_is_hardhit"] = p["_is_bbe"] & (p["launch_speed"] >= 95)
    # Savant barrel: launch_speed_angle == 6 is the Statcast "Barrel" flag
    p["_is_barrel"]  = p["_is_bbe"] & (p["launch_speed_angle"] == 6)

    # ── Batted-ball trajectory ──
    p["_is_gb"] = p["_is_bbe"] & (p["bb_type"].astype(str) == "ground_ball")
    p["_is_fb"] = p["_is_bbe"] & (p["bb_type"].astype(str) == "fly_ball")
    p["_is_ld"] = p["_is_bbe"] & (p["bb_type"].astype(str) == "line_drive")

    # ── Spray direction (batter pull / oppo) ──
    # Statcast coord system: home plate ≈ (125.42, 198.27), hc_y decreases outfield.
    # Raw spray angle: negative = LF, positive = RF.
    # Pull-adjusted angle: flip sign for LHB so pull side is always negative.
    hc_x = pd.to_numeric(p["hc_x"], errors="coerce").to_numpy()
    hc_y = pd.to_numeric(p["hc_y"], errors="coerce").to_numpy()
    stand = p["stand"].astype(str).to_numpy()
    with np.errstate(invalid="ignore"):
        raw_angle = np.degrees(np.arctan2(hc_x - 125.42, 198.27 - hc_y))
    pull_adj = np.where(stand == "R", raw_angle, -raw_angle)
    # ±15° thresholds: pull/oppo wedges outside the center 30° band
    p["_is_pull"]     = p["_is_bbe"] & (pull_adj < -15)
    p["_is_oppo"]     = p["_is_bbe"] & (pull_adj > 15)
    # Middle-third spray (Batch 2): BBE in the center 30° band.
    p["_is_straight"] = p["_is_bbe"] & (pull_adj >= -15) & (pull_adj <= 15)

    # ── Spin rate helpers (only relevant for pitcher builder) ──
    spin = pd.to_numeric(p["release_spin_rate"], errors="coerce")
    pt = p["pitch_type"].astype(str)
    p["_spin"]    = spin
    p["_spin_ff"] = spin.where(pt == "FF")
    p["_spin_sl"] = spin.where(pt == "SL")

    # ── Batch 1 (2026-05-05): novel signals ──
    # Statcast launch_speed_angle classifies BBE into 6 categories. Existing
    # `_is_barrel` covers cat 6; cats 4 (Flare/Burner) and 5 (Solid) are
    # separately predictive — Flare/Burner is the BABIP-lucky bloop tier and
    # Solid is "good but below barrel" contact.
    p["_is_lsa4"] = p["_is_bbe"] & (p["launch_speed_angle"] == 4)
    p["_is_lsa5"] = p["_is_bbe"] & (p["launch_speed_angle"] == 5)

    # ── Batch 2 (2026-05-05, pitcher-only): LSA decomposition + popup ──
    # Cats 1 (Weak), 2 (Topped), 3 (Under) complete the LSA breakdown; bb_type
    # == "popup" finishes the BBE trajectory mix (gb/fb/ld already exist).
    p["_is_lsa1"]  = p["_is_bbe"] & (p["launch_speed_angle"] == 1)
    p["_is_lsa2"]  = p["_is_bbe"] & (p["launch_speed_angle"] == 2)
    p["_is_lsa3"]  = p["_is_bbe"] & (p["launch_speed_angle"] == 3)
    p["_is_popup"] = p["_is_bbe"] & (p["bb_type"].astype(str) == "popup")

    # Edge zones — zones 11-14 are the just-outside-the-strike-zone subzones
    # (Statcast convention). Same set as `_is_ooz`; expressed separately for
    # clarity and to keep the consensus selector free to pick either signal.
    p["_is_edge"] = p["_is_ooz"]

    # First-pitch swing: aggressive batters (or pitchers nibbling first pitch).
    # Numerator = first-pitch swings; denominator = first pitches seen.
    p["_is_first_pitch_swing"] = p["_is_first_pitch"] & p["_is_swing"]

    # Per-pitch velo by pitch family — set NaN outside the family so SUM/COUNT
    # ratios across rolling windows naturally yield mean velo per family.
    velo = pd.to_numeric(p["release_speed"], errors="coerce")
    p["_velo_ch"] = velo.where(pt.isin({"CH", "FS"}))
    p["_velo_sl"] = velo.where(pt.isin({"SL", "ST", "SV"}))
    p["_velo_cu"] = velo.where(pt.isin({"CU", "KC"}))
    return p


# ======================================================================
#  3. Batter rolling features (30-game, shifted)
# ======================================================================
def build_batter_statcast_rolling(pitches: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """
    Per-batter, per-game rolling Statcast metrics (shifted pre-game):
        Contact quality: sc_ev_avg, sc_ev_max, sc_hardhit_rate, sc_barrel_rate,
                         sc_xba, sc_xwoba, sc_xslg
        PA outcomes:     sc_bb_rate
        Discipline:      sc_zone_rate, sc_swing_rate, sc_batter_whiff_rate,
                         sc_batter_chase_rate, sc_zone_swing_rate, sc_fstrike_rate
        Trajectory:      sc_gb_rate, sc_fb_rate, sc_ld_rate
        Spray:           sc_pull_rate, sc_oppo_rate

    Returns one row per (game_date, game_id, batter_id).
    """
    p = _pitch_flags(pitches)
    # Restrict EV / xStat fields to BBE rows only — same pattern as before.
    p["_ev_bbe"]    = np.where(p["_is_bbe"], p["launch_speed"], np.nan)
    p["_xba_bbe"]   = np.where(p["_is_bbe"], p["estimated_ba_using_speedangle"], np.nan)
    p["_xwoba_bbe"] = np.where(p["_is_bbe"], p["estimated_woba_using_speedangle"], np.nan)
    p["_xslg_bbe"]  = np.where(p["_is_bbe"], p["estimated_slg_using_speedangle"], np.nan)

    # Per game-batter aggregate (sums; ratios computed after rolling)
    bg = (
        p.groupby(["game_pk", "game_date", "batter"], as_index=False)
        .agg(
            # contact-quality counts
            bbe=("_is_bbe", "sum"),
            hardhits=("_is_hardhit", "sum"),
            barrels=("_is_barrel", "sum"),
            ev_sum=("_ev_bbe", "sum"),
            ev_max=("_ev_bbe", "max"),
            xba_sum=("_xba_bbe", "sum"),
            xwoba_sum=("_xwoba_bbe", "sum"),
            xslg_sum=("_xslg_bbe", "sum"),
            # PA-level
            pas=("_is_pa_end", "sum"),
            walks=("_is_walk", "sum"),
            # Discipline (over all pitches seen)
            pitches=("_is_swing", "size"),
            swings=("_is_swing", "sum"),
            whiffs=("_is_whiff", "sum"),
            inzone=("_is_inz", "sum"),
            ooz=("_is_ooz", "sum"),
            chases=("_is_chase", "sum"),
            inz_swings=("_is_inz_swing", "sum"),
            first_pitches=("_is_first_pitch", "sum"),
            first_strikes=("_is_first_strike", "sum"),
            # Trajectory counts
            gb=("_is_gb", "sum"),
            fb=("_is_fb", "sum"),
            ld=("_is_ld", "sum"),
            # Spray counts
            pull=("_is_pull", "sum"),
            oppo=("_is_oppo", "sum"),
            # Batch 1 novel signals
            flareburner=("_is_lsa4", "sum"),
            solid_contact=("_is_lsa5", "sum"),
            edge_pitches=("_is_edge", "sum"),
            fp_swings=("_is_first_pitch_swing", "sum"),
        )
    )
    bg["game_date"] = pd.to_datetime(bg["game_date"])
    bg = bg.sort_values(["batter", "game_date", "game_pk"]).reset_index(drop=True)

    # Rolling sums shifted pre-game (min_periods=5 so early-career players get defaults)
    def _roll_sum(series):
        return series.shift(1).rolling(window, min_periods=5).sum()

    def _roll_max(series):
        return series.shift(1).rolling(window, min_periods=5).max()

    g = bg.groupby("batter", group_keys=False)
    sum_cols = [
        "bbe", "hardhits", "barrels", "ev_sum", "xba_sum", "xwoba_sum", "xslg_sum",
        "pas", "walks",
        "pitches", "swings", "whiffs", "inzone", "ooz", "chases", "inz_swings",
        "first_pitches", "first_strikes",
        "gb", "fb", "ld", "pull", "oppo",
        # Batch 1 novel signals
        "flareburner", "solid_contact", "edge_pitches", "fp_swings",
    ]
    for c in sum_cols:
        bg[f"{c}_r"] = g[c].transform(_roll_sum)
    bg["ev_max_r"] = g["ev_max"].transform(_roll_max)

    # Safe denominators (replace 0 with NaN → result NaN → league-avg fill downstream)
    bbe_s       = bg["bbe_r"].replace(0, np.nan)
    pas_s       = bg["pas_r"].replace(0, np.nan)
    pit_s       = bg["pitches_r"].replace(0, np.nan)
    sw_s        = bg["swings_r"].replace(0, np.nan)
    inz_s       = bg["inzone_r"].replace(0, np.nan)
    ooz_s       = bg["ooz_r"].replace(0, np.nan)
    fp_s        = bg["first_pitches_r"].replace(0, np.nan)

    # Contact quality (existing)
    bg["sc_ev_avg"]            = bg["ev_sum_r"]    / bbe_s
    bg["sc_ev_max"]            = bg["ev_max_r"]
    bg["sc_hardhit_rate"]      = bg["hardhits_r"]  / bbe_s
    bg["sc_barrel_rate"]       = bg["barrels_r"]   / bbe_s
    bg["sc_xba"]               = bg["xba_sum_r"]   / bbe_s
    bg["sc_xwoba"]             = bg["xwoba_sum_r"] / bbe_s
    bg["sc_xslg"]              = bg["xslg_sum_r"]  / bbe_s
    # PA outcomes
    bg["sc_bb_rate"]           = bg["walks_r"]     / pas_s
    # Discipline
    bg["sc_zone_rate"]         = bg["inzone_r"]    / pit_s
    bg["sc_swing_rate"]        = bg["swings_r"]    / pit_s
    bg["sc_batter_whiff_rate"] = bg["whiffs_r"]    / sw_s
    bg["sc_batter_chase_rate"] = bg["chases_r"]    / ooz_s
    bg["sc_zone_swing_rate"]   = bg["inz_swings_r"]/ inz_s
    bg["sc_fstrike_rate"]      = bg["first_strikes_r"] / fp_s
    # Trajectory
    bg["sc_gb_rate"]           = bg["gb_r"]        / bbe_s
    bg["sc_fb_rate"]           = bg["fb_r"]        / bbe_s
    bg["sc_ld_rate"]           = bg["ld_r"]        / bbe_s
    # Spray
    bg["sc_pull_rate"]         = bg["pull_r"]      / bbe_s
    bg["sc_oppo_rate"]         = bg["oppo_r"]      / bbe_s
    # Batch 1 novel signals — Flare/Burner & Solid against BBE; edge & first-
    # pitch swing against pitches/first-pitches respectively.
    bg["sc_flareburner_rate"]  = bg["flareburner_r"]   / bbe_s
    bg["sc_solid_rate"]        = bg["solid_contact_r"] / bbe_s
    bg["sc_edge_rate"]         = bg["edge_pitches_r"]  / pit_s
    bg["sc_firstpitch_swing"]  = bg["fp_swings_r"]     / fp_s

    feature_cols = list(LEAGUE_DEFAULTS_BATTER.keys())
    out = bg[["game_date", "game_pk", "batter", *feature_cols]].rename(
        columns={"game_pk": "game_id", "batter": "batter_id"}
    )
    out["game_date"] = out["game_date"].dt.date
    return out


# ======================================================================
#  4. Pitcher rolling features (30-game, shifted)
# ======================================================================
def build_pitcher_statcast_rolling(pitches: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """
    Per-pitcher, per-game rolling Statcast metrics (shifted pre-game):
        Pitch mix / stuff: sc_fb_velo, sc_whiff_rate, sc_chase_rate,
                           sc_xwoba_against, sc_fb_pct, sc_breaking_pct,
                           sc_offspeed_pct
        Zone / command:    sc_p_zone_rate, sc_p_csw_rate, sc_p_fstrike_rate
        BB profile:        sc_p_gb_rate, sc_p_fb_rate, sc_p_ld_rate
        Spin:              sc_p_spin_avg, sc_p_spin_ff, sc_p_spin_sl

    Returns one row per (game_date, game_id, pitcher_id).
    """
    p = _pitch_flags(pitches)
    p["_is_fb_pitch"]  = p["pitch_type"].isin(FASTBALL_CODES)
    p["_is_break"]     = p["pitch_type"].isin(BREAKING_CODES)
    p["_is_offsp"]     = p["pitch_type"].isin(OFFSPEED_CODES)
    p["_is_4sm"]       = p["pitch_type"].isin(FOURSEAM_CODES)
    p["_is_ff_pitch"]  = p["pitch_type"].astype(str).eq("FF")
    p["_is_sl_pitch"]  = p["pitch_type"].astype(str).eq("SL")
    p["_4sm_velo"]     = np.where(p["_is_4sm"], p["release_speed"], np.nan)

    pg = (
        p.groupby(["game_pk", "game_date", "pitcher"], as_index=False)
        .agg(
            pitches=("pitch_type", "size"),
            # Pitch-mix counts (existing)
            n_fb=("_is_fb_pitch", "sum"),
            n_break=("_is_break", "sum"),
            n_offsp=("_is_offsp", "sum"),
            n_4sm=("_is_4sm", "sum"),
            velo_4sm_sum=("_4sm_velo", "sum"),
            # Discipline (existing)
            n_swings=("_is_swing", "sum"),
            n_whiffs=("_is_whiff", "sum"),
            n_ooz=("_is_ooz", "sum"),
            n_chases=("_is_chase", "sum"),
            xwoba_sum=("estimated_woba_using_speedangle", "sum"),
            xwoba_n=("estimated_woba_using_speedangle", "count"),
            # Zone / command (new)
            n_inzone=("_is_inz", "sum"),
            n_called_strikes=("_is_called_strike", "sum"),
            n_pa=("_is_pa_end", "sum"),
            n_first_pitches=("_is_first_pitch", "sum"),
            n_first_strikes=("_is_first_strike", "sum"),
            # BB profile allowed (new)
            n_bbe=("_is_bbe", "sum"),
            n_gb=("_is_gb", "sum"),
            n_fb_bbe=("_is_fb", "sum"),
            n_ld=("_is_ld", "sum"),
            # Spin (new)
            spin_sum=("_spin", "sum"),
            spin_n=("_spin", "count"),
            spin_ff_sum=("_spin_ff", "sum"),
            spin_ff_n=("_spin_ff", "count"),
            spin_sl_sum=("_spin_sl", "sum"),
            spin_sl_n=("_spin_sl", "count"),
            # Batch 1 novel signals (added 2026-05-05)
            n_lsa4=("_is_lsa4", "sum"),
            n_lsa5=("_is_lsa5", "sum"),
            n_edge=("_is_edge", "sum"),
            velo_ch_sum=("_velo_ch", "sum"),
            velo_ch_n=("_velo_ch", "count"),
            velo_sl_sum=("_velo_sl", "sum"),
            velo_sl_n=("_velo_sl", "count"),
            velo_cu_sum=("_velo_cu", "sum"),
            velo_cu_n=("_velo_cu", "count"),
            # Batch 2 (pitcher-only) — spray, LSA 1/2/3, popup
            n_pull=("_is_pull",     "sum"),
            n_straight=("_is_straight", "sum"),
            n_oppo=("_is_oppo",     "sum"),
            n_lsa1=("_is_lsa1",     "sum"),
            n_lsa2=("_is_lsa2",     "sum"),
            n_lsa3=("_is_lsa3",     "sum"),
            n_popup=("_is_popup",   "sum"),
        )
    )
    pg["game_date"] = pd.to_datetime(pg["game_date"])
    pg = pg.sort_values(["pitcher", "game_date", "game_pk"]).reset_index(drop=True)

    def _roll_sum(series):
        return series.shift(1).rolling(window, min_periods=5).sum()

    g = pg.groupby("pitcher", group_keys=False)
    sum_cols = [
        "pitches", "n_fb", "n_break", "n_offsp", "n_4sm", "velo_4sm_sum",
        "n_swings", "n_whiffs", "n_ooz", "n_chases", "xwoba_sum", "xwoba_n",
        "n_inzone", "n_called_strikes", "n_pa", "n_first_pitches", "n_first_strikes",
        "n_bbe", "n_gb", "n_fb_bbe", "n_ld",
        "spin_sum", "spin_n", "spin_ff_sum", "spin_ff_n", "spin_sl_sum", "spin_sl_n",
        # Batch 1 novel signals
        "n_lsa4", "n_lsa5", "n_edge",
        "velo_ch_sum", "velo_ch_n",
        "velo_sl_sum", "velo_sl_n",
        "velo_cu_sum", "velo_cu_n",
        # Batch 2 (pitcher-only)
        "n_pull", "n_straight", "n_oppo",
        "n_lsa1", "n_lsa2", "n_lsa3", "n_popup",
    ]
    for col in sum_cols:
        pg[f"{col}_r"] = g[col].transform(_roll_sum)

    pit_s   = pg["pitches_r"].replace(0, np.nan)
    sw_s    = pg["n_swings_r"].replace(0, np.nan)
    ooz_s   = pg["n_ooz_r"].replace(0, np.nan)
    n4sm_s  = pg["n_4sm_r"].replace(0, np.nan)
    xwoba_s = pg["xwoba_n_r"].replace(0, np.nan)
    pa_s    = pg["n_pa_r"].replace(0, np.nan)
    bbe_s   = pg["n_bbe_r"].replace(0, np.nan)
    spin_s  = pg["spin_n_r"].replace(0, np.nan)
    spinff_s = pg["spin_ff_n_r"].replace(0, np.nan)
    spinsl_s = pg["spin_sl_n_r"].replace(0, np.nan)

    # Pitch-mix / stuff (existing)
    pg["sc_fb_velo"]       = pg["velo_4sm_sum_r"] / n4sm_s
    pg["sc_whiff_rate"]    = pg["n_whiffs_r"]     / sw_s
    pg["sc_chase_rate"]    = pg["n_chases_r"]     / ooz_s
    pg["sc_xwoba_against"] = pg["xwoba_sum_r"]    / xwoba_s
    pg["sc_fb_pct"]        = pg["n_fb_r"]         / pit_s
    pg["sc_breaking_pct"]  = pg["n_break_r"]      / pit_s
    pg["sc_offspeed_pct"]  = pg["n_offsp_r"]      / pit_s
    # Zone / command (new)
    pg["sc_p_zone_rate"]     = pg["n_inzone_r"]         / pit_s
    pg["sc_p_csw_rate"]      = (pg["n_called_strikes_r"] + pg["n_whiffs_r"]) / pit_s
    pg["sc_p_fstrike_rate"]  = pg["n_first_strikes_r"]  / pg["n_first_pitches_r"].replace(0, np.nan)
    # BB profile allowed (new)
    pg["sc_p_gb_rate"]       = pg["n_gb_r"]      / bbe_s
    pg["sc_p_fb_rate"]       = pg["n_fb_bbe_r"]  / bbe_s
    pg["sc_p_ld_rate"]       = pg["n_ld_r"]      / bbe_s
    # Spin (new)
    pg["sc_p_spin_avg"]      = pg["spin_sum_r"]    / spin_s
    pg["sc_p_spin_ff"]       = pg["spin_ff_sum_r"] / spinff_s
    pg["sc_p_spin_sl"]       = pg["spin_sl_sum_r"] / spinsl_s
    # Batch 1 novel signals — Flare/Burner & Solid against BBE; edge against
    # all pitches; per-family velo as sum/count for natural mean.
    pg["sc_p_flareburner_rate"] = pg["n_lsa4_r"]  / bbe_s
    pg["sc_p_solid_rate"]       = pg["n_lsa5_r"]  / bbe_s
    pg["sc_p_edge_rate"]        = pg["n_edge_r"]  / pit_s
    velo_ch_n_s = pg["velo_ch_n_r"].replace(0, np.nan)
    velo_sl_n_s = pg["velo_sl_n_r"].replace(0, np.nan)
    velo_cu_n_s = pg["velo_cu_n_r"].replace(0, np.nan)
    pg["sc_p_ch_velo"]          = pg["velo_ch_sum_r"] / velo_ch_n_s
    pg["sc_p_sl_velo"]          = pg["velo_sl_sum_r"] / velo_sl_n_s
    pg["sc_p_cu_velo"]          = pg["velo_cu_sum_r"] / velo_cu_n_s

    # Batch 2 (pitcher-only) — spray and LSA decomposition allowed; popup share.
    pg["sc_p_pull_rate"]        = pg["n_pull_r"]     / bbe_s
    pg["sc_p_straight_rate"]    = pg["n_straight_r"] / bbe_s
    pg["sc_p_oppo_rate"]        = pg["n_oppo_r"]     / bbe_s
    pg["sc_p_weak_rate"]        = pg["n_lsa1_r"]     / bbe_s
    pg["sc_p_topped_rate"]      = pg["n_lsa2_r"]     / bbe_s
    pg["sc_p_under_rate"]       = pg["n_lsa3_r"]     / bbe_s
    pg["sc_p_popup_rate"]       = pg["n_popup_r"]    / bbe_s

    feature_cols = list(LEAGUE_DEFAULTS_PITCHER.keys())
    out = pg[["game_date", "game_pk", "pitcher", *feature_cols]].rename(
        columns={"game_pk": "game_id", "pitcher": "pitcher_id"}
    )
    out["game_date"] = out["game_date"].dt.date
    return out


# ======================================================================
#  5. Merge Statcast features into the main training frame
# ======================================================================
def merge_statcast_features(
    merge_final:     pd.DataFrame,
    batter_rolling:  pd.DataFrame,
    pitcher_rolling: pd.DataFrame,
) -> pd.DataFrame:
    """
    Left-merge Statcast features onto merge_final by (game_date, game_id, batter_id)
    and (game_date, game_id, pitcher_id).  Fills missing values with
    league-average defaults.
    """
    df = merge_final.copy()
    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce").dt.date

    br = batter_rolling.copy()
    br["game_date"] = pd.to_datetime(br["game_date"], errors="coerce").dt.date
    br = br.drop_duplicates(subset=["game_date", "game_id", "batter_id"], keep="last")

    pr = pitcher_rolling.copy()
    pr["game_date"] = pd.to_datetime(pr["game_date"], errors="coerce").dt.date
    pr = pr.drop_duplicates(subset=["game_date", "game_id", "pitcher_id"], keep="last")

    df = df.merge(br, on=["game_date", "game_id", "batter_id"], how="left")
    df = df.merge(pr, on=["game_date", "game_id", "pitcher_id"], how="left")

    for col, default in LEAGUE_DEFAULTS_BATTER.items():
        df[col] = df[col].fillna(default)
    for col, default in LEAGUE_DEFAULTS_PITCHER.items():
        df[col] = df[col].fillna(default)
    return df


# ======================================================================
#  6. Latest-per-player snapshots for the today-prediction path
# ======================================================================
def build_statcast_today_snapshots(
    batter_rolling:  pd.DataFrame,
    pitcher_rolling: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return (batter_latest, pitcher_latest) — the most recent Statcast
    rolling values per player, for merging into today's prediction frame.
    """
    bat_cols = list(LEAGUE_DEFAULTS_BATTER.keys())
    pit_cols = list(LEAGUE_DEFAULTS_PITCHER.keys())

    bl = (
        batter_rolling
        .sort_values(["batter_id", "game_date", "game_id"])
        .groupby("batter_id", as_index=False)
        .last()[["batter_id", *bat_cols]]
    )
    pl = (
        pitcher_rolling
        .sort_values(["pitcher_id", "game_date", "game_id"])
        .groupby("pitcher_id", as_index=False)
        .last()[["pitcher_id", *pit_cols]]
    )
    return bl, pl
