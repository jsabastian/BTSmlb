#!/usr/bin/env python3
"""
build_slate_features.py — compute the slate's per-(batter, game_id) feature
frame ONCE and write it to data/_slate_features.parquet so the 3 inference
scripts can skip the expensive snapshot computation.

The output is the UNION of features needed by predict_hits_opt (which
delegates to predict_hits_v2.build_features for LGBM-OPT and to
predict_hits_phase3.build_slate_features for P3-OPT) and
predict_hits_rebuild_v2. Each consumer applies its OWN qualification
filter, cat-encoding, and park-factor interaction on top — those are
script-specific and intentionally NOT done here.

Schema written:
  __target_date  (datetime64[ns])  — slate date this frame is for
  __expected     (bool)            — built from synthesized lineups?
  __built_at_ts  (int)             — epoch seconds when this was written
  ...all slate columns (batter_id, game_id, game_date, starter_id,
     batter_team_id, pitcher_team_id, lineup, is_home, plate_umpire_id,
     venue, season, same_hand, is_day_game, batter_team_abbr, opp_team_id,
     home_team, away_team, bat_side, starter_hand, day_night) — bat_side
     / starter_hand / day_night are kept as RAW STRINGS so each script
     can apply its own cat-encoding.
  ...all snapshot columns merged via merge_asof (PA-window rolling for
     batter [12/20/50/100/150 PA] and pitcher [50/100/150 PA] xwoba/ev/
     k/hit, plus p_xwoba_25pa, p_z_contact_allowed_100pa, batter pitch-
     type splits, pitcher putaway, bullpen aggregates, TTO splits,
     zone discipline (batter walk_rate / team_ba_7d / pitcher contact_rate
     RETIRED — redundant / near-zero gain),
     platoon BA/OPS with opp_hand resolved, season PA totals b_pa_26 /
     p_pa_26).
  ...shared interactions that don't depend on per-script lookups:
     p_z_contact_100pa_x_same_hand,
     b_zone_swing_x_p_zone_rate, b_chase_x_p_chase_induced,
     b_ba_vs_opp_x_p_ba_vs_opp.
     (p_k_150pa_x_same_hand RETIRED with the rolling K-rate features;
     b_k_*pa / p_k_*pa and their deltas are no longer computed at all.)
     (RETIRED in the clean lineup ablation: p_tto_decay_x_lineup,
     protection_ba, protection_ops, surrounding_ba,
     b_walk_rate_50pa_x_protection_ba — no longer computed or written.
     The raw `lineup` column is still passed through but is not a model
     feature for any of the 3 active models.)

NOT included (per-script):
  - park_hits_factor (each bundle/sidecar carries its own park_lookup)
  - p_xwoba_150pa_x_park (depends on park_hits_factor)
  - cat-encoded bat_side/starter_hand/day_night
  - qualified-batter filter (v2 uses BBE-qualified; rebuild + phase3
    use career-PA-250)

Consumers use the helper `try_load_shared_slate(target_date, expected)`
below to validate + load the cache; on any mismatch / failure they fall
back to their existing builder so predictions never silently drift.

Usage:
    python py/build_slate_features.py                       # real lineups
    python py/build_slate_features.py --expected            # synth lineups
    python py/build_slate_features.py --date 2026-05-30     # explicit date
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "py"))

from feature_helpers import (
    compute_rolling_window_features,
    compute_p_z_contact_snapshot,
    compute_bullpen_aggregates,
    compute_batter_pitchtype_features,
    compute_pitcher_putaway,
    compute_pitcher_xwoba_25pa,
    compute_pitcher_tto_snapshot,
    compute_batter_tto_snapshot,
    compute_batter_zone_discipline,
    compute_pitcher_zone_attack,
    compute_batter_platoon_splits,
    compute_pitcher_platoon_splits,
    compute_season_pa_totals,
)

SHARED_PATH = DATA / "_slate_features.parquet"

TODAY_PATH          = DATA / "mlbStats_today.parquet"
TODAY_PATH_EXPECTED = DATA / "mlbStats_today_expected.parquet"
HIST_ML_PATH        = DATA / "mlbStats.parquet"
STATCAST_PATH       = DATA / "statcast_raw.parquet"
PYD_PATH            = DATA / "mlbStats_pitcherYTD.parquet"
BATTER_YTD_PATH     = DATA / "mlbStats_batterYTD.parquet"

# ── PA-snapshot cache ─────────────────────────────────────────────────
# "The cache" is the DIRECTORY below (not a single file): each snapshot
# frame has its own schema and is stored as a separate parquet, plus a
# _meta.json that records the statcast_raw row count + max(game_date)
# used to derive them. Validity is checked against the live statcast
# parquet so the cache auto-invalidates whenever new statcast rows land.
PA_CACHE_DIR  = DATA / "_pa_snapshot_cache"
PA_CACHE_META = PA_CACHE_DIR / "_meta.json"
PA_CACHE_VERSION = 4  # v2 deltas; v3 dropped bat_walk/team_ba/pit_contact;
                      # v4 dropped rolling K-rate (b_k_*/p_k_* + deltas)

# Each entry maps a local-variable name (in build()) to a filename
# under PA_CACHE_DIR. ml-derived snapshots (bat_platoon_snap,
# pit_platoon_snap) and pyd-derived ones (bullpen_snap) are cached
# alongside the rest — the statcast_raw row count + max(game_date)
# acts as the user-specified proxy (ml + sc refresh together in the
# data step) for whether they need to be rebuilt.
PA_CACHE_FRAMES = [
    "bat_feat", "pit_feat",
    "p_z_snap", "p_xwoba25_snap", "bat_pt_snap", "pit_putaway_snap",
    "bullpen_snap",
    "p_tto_snap", "b_tto_snap", "b_zone_snap", "p_zone_snap",
    "bat_platoon_snap", "pit_platoon_snap",
    "bat_pa_tot", "pit_pa_tot",
    "team_by_game",
]


def _statcast_max_date(statcast_path: Path) -> str:
    """Read ONLY the game_date column and return its max as YYYY-MM-DD."""
    s = pd.read_parquet(statcast_path, columns=["game_date"])["game_date"]
    return pd.to_datetime(s).max().strftime("%Y-%m-%d")


def _pa_cache_valid(statcast_path: Path) -> bool:
    """True iff every cached frame exists AND _meta.json matches the
    current statcast_raw row count + max(game_date). All checks are
    cheap (parquet metadata + one-column read) — no full statcast load."""
    if not PA_CACHE_DIR.exists() or not PA_CACHE_META.exists():
        return False
    for name in PA_CACHE_FRAMES:
        if not (PA_CACHE_DIR / f"{name}.parquet").exists():
            return False
    try:
        meta = json.loads(PA_CACHE_META.read_text())
    except Exception:
        return False
    # Schema/version gate: a cache written by an older code version (e.g.
    # before the same-window deltas were added) must be rebuilt even if the
    # statcast row count / max-date are unchanged.
    if meta.get("version") != PA_CACHE_VERSION:
        return False
    try:
        cur_rows = pq.ParquetFile(statcast_path).metadata.num_rows
    except Exception:
        return False
    if meta.get("statcast_row_count") != cur_rows:
        return False
    try:
        cur_max = _statcast_max_date(statcast_path)
    except Exception:
        return False
    if meta.get("statcast_max_date") != cur_max:
        return False
    return True


def _load_pa_cache() -> dict[str, pd.DataFrame]:
    """Load every cached snapshot frame from PA_CACHE_DIR."""
    return {n: pd.read_parquet(PA_CACHE_DIR / f"{n}.parquet")
            for n in PA_CACHE_FRAMES}


def _save_pa_cache(frames: dict[str, pd.DataFrame],
                   statcast_path: Path) -> None:
    """Write all snapshot frames + _meta.json atomically. Strategy:
    write each frame to NAME.parquet.tmp, write _meta.json.tmp last,
    then rename every .tmp → final name. If the process dies mid-write,
    no .tmp files are ever consumed by _pa_cache_valid()."""
    PA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cur_rows = pq.ParquetFile(statcast_path).metadata.num_rows
    cur_max  = _statcast_max_date(statcast_path)
    meta = {
        "statcast_row_count": int(cur_rows),
        "statcast_max_date":  cur_max,
        "computed_at":        int(time.time()),
        "version":            PA_CACHE_VERSION,
    }
    tmp_files: list[tuple[Path, Path]] = []
    for name, df in frames.items():
        final = PA_CACHE_DIR / f"{name}.parquet"
        tmp   = PA_CACHE_DIR / f"{name}.parquet.tmp"
        df.to_parquet(tmp, index=False)
        tmp_files.append((tmp, final))
    meta_tmp = PA_CACHE_DIR / "_meta.json.tmp"
    meta_tmp.write_text(json.dumps(meta, indent=2))
    # Atomic renames: data frames first, then meta last so a partial
    # rename can never make the cache appear valid.
    for tmp, final in tmp_files:
        os.replace(tmp, final)
    os.replace(meta_tmp, PA_CACHE_META)


# Union of batter windows across the 3 consumers (v2: 12/50/100;
# phase3: 12/20/50/150; rebuild: 12/50/100). Pitcher windows are
# identical across all three.
BATTER_WINDOWS  = [12, 20, 50, 100, 150]
PITCHER_WINDOWS = [50, 100, 150]
HIT_EVENTS_PA = {"single", "double", "triple", "home_run"}
K_EVENTS_PA   = {"strikeout", "strikeout_double_play"}


def _rolling_features(pa: pd.DataFrame, entity_col: str,
                      windows: list[int], prefix: str) -> pd.DataFrame:
    # Delegates to feature_helpers.compute_rolling_window_features, which
    # now also emits same-window {stat}_{N}pa_delta columns alongside the
    # absolute {stat}_{N}pa values, so the shared slate carries deltas for
    # every batter window [12/20/50/100/150] and pitcher window [50/100/150].
    return compute_rolling_window_features(pa, entity_col, windows, prefix)


def build(target_date: pd.Timestamp, today_path: Path,
          expected: bool, force_rebuild: bool = False) -> pd.DataFrame:
    print(f"[build_slate_features] target_date={target_date.date()} "
          f"expected={expected}")

    # today_path is ALWAYS loaded fresh — slate-dependent, never cached.
    today = pd.read_parquet(today_path)
    today["game_date"] = pd.to_datetime(today["game_date"])
    today = today[today["game_date"] == target_date].copy()
    if today.empty:
        raise SystemExit(
            f"No rows in {today_path.name} for {target_date.date()}")
    print(f"[slate] {len(today):,} batter-game rows")

    # ── PA-snapshot cache: every frame in STEP C + team_by_game is
    # slate-INDEPENDENT and only changes when statcast_raw grows. On a
    # hit we skip loading statcast/ml/pyd AND skip ~30s of snapshot
    # computation.
    pyd_starter_needed = True  # always need pyd_starter for bullpen-merge
    if not force_rebuild and _pa_cache_valid(STATCAST_PATH):
        print("[cache] PA-snapshot cache hit — loading snapshots "
              "(skips statcast_raw load + ~30s of snapshot computation)")
        cached = _load_pa_cache()
        bat_feat         = cached["bat_feat"]
        pit_feat         = cached["pit_feat"]
        p_z_snap         = cached["p_z_snap"]
        p_xwoba25_snap   = cached["p_xwoba25_snap"]
        bat_pt_snap      = cached["bat_pt_snap"]
        pit_putaway_snap = cached["pit_putaway_snap"]
        bullpen_snap     = cached["bullpen_snap"]
        p_tto_snap       = cached["p_tto_snap"]
        b_tto_snap       = cached["b_tto_snap"]
        b_zone_snap      = cached["b_zone_snap"]
        p_zone_snap      = cached["p_zone_snap"]
        bat_platoon_snap = cached["bat_platoon_snap"]
        pit_platoon_snap = cached["pit_platoon_snap"]
        bat_pa_tot       = cached["bat_pa_tot"]
        pit_pa_tot       = cached["pit_pa_tot"]
        team_by_game     = cached["team_by_game"]
        # pyd is normally only needed for bullpen_snap (cached) and to
        # derive pyd_starter (opp_team_id per starter). The latter is
        # slate-dependent in the sense of "needed every run" but tiny —
        # load only the two columns we use.
        pyd = pd.read_parquet(PYD_PATH, columns=["pitcher_id", "pitcher_team_id"])
    else:
        print("[cache] PA-snapshot cache miss (or stale) — rebuilding")
        print(f"[load] {today_path.name} + mlbStats + statcast_raw + pitcherYTD")
        ml = pd.read_parquet(HIST_ML_PATH)
        ml["game_date"] = pd.to_datetime(ml["game_date"])
        sc = pd.read_parquet(STATCAST_PATH)
        sc["game_date"] = pd.to_datetime(sc["game_date"])
        pyd = pd.read_parquet(PYD_PATH)
        if "game_date" in pyd.columns:
            pyd["game_date"] = pd.to_datetime(pyd["game_date"])

        pa_mask = sc["events"].notna() & sc["woba_denom"].notna()
        pa = sc.loc[pa_mask].drop_duplicates(
            subset=["game_pk", "at_bat_number"], keep="last").copy()
        pa["xwoba_pa"] = pa["estimated_woba_using_speedangle"].astype("float64").fillna(
            pa["woba_value"].astype("float64"))
        pa["is_k"]   = pa["events"].isin(K_EVENTS_PA).astype("float64")
        pa["is_hit"] = pa["events"].isin(HIT_EVENTS_PA).astype("float64")
        pa["ev"]     = pa["launch_speed"].astype("float64")

        print("[features] PA-window snapshots (batter + pitcher)")
        bat_feat = _rolling_features(pa, "batter",  BATTER_WINDOWS,  "b")
        pit_feat = _rolling_features(pa, "pitcher", PITCHER_WINDOWS, "p")
        bat_feat["batter"]  = bat_feat["batter"].astype("int64")
        pit_feat["pitcher"] = pit_feat["pitcher"].astype("int64")

        print("[features] snapshot helpers")
        p_z_snap         = compute_p_z_contact_snapshot(sc)
        p_xwoba25_snap   = compute_pitcher_xwoba_25pa(sc)
        bat_pt_snap      = compute_batter_pitchtype_features(sc, window=100)
        pit_putaway_snap = compute_pitcher_putaway(sc, primary_window=250, putaway_window=50)
        bullpen_snap     = compute_bullpen_aggregates(sc, ml, pyd, window=50)
        p_tto_snap       = compute_pitcher_tto_snapshot(sc, window=150)
        b_tto_snap       = compute_batter_tto_snapshot(sc, window=50)
        b_zone_snap      = compute_batter_zone_discipline(sc, window=50)
        p_zone_snap      = compute_pitcher_zone_attack(sc, window=50)
        bat_platoon_snap = compute_batter_platoon_splits(ml, min_ab=15)
        pit_platoon_snap = compute_pitcher_platoon_splits(ml, min_ab=15)
        bat_pa_tot, pit_pa_tot = compute_season_pa_totals(sc, season=2026)

        # team_by_game is slate-independent — derive once, cache it too.
        team_by_game = (
            sc[["game_pk", "home_team", "away_team"]]
            .drop_duplicates("game_pk")
            .rename(columns={"game_pk": "game_id"})
        )
        team_by_game["game_id"] = team_by_game["game_id"].astype("int64")

        # Persist all 16 frames + _meta.json atomically.
        _save_pa_cache({
            "bat_feat": bat_feat, "pit_feat": pit_feat,
            "p_z_snap": p_z_snap, "p_xwoba25_snap": p_xwoba25_snap,
            "bat_pt_snap": bat_pt_snap, "pit_putaway_snap": pit_putaway_snap,
            "bullpen_snap": bullpen_snap,
            "p_tto_snap": p_tto_snap, "b_tto_snap": b_tto_snap,
            "b_zone_snap": b_zone_snap, "p_zone_snap": p_zone_snap,
            "bat_platoon_snap": bat_platoon_snap,
            "pit_platoon_snap": pit_platoon_snap,
            "bat_pa_tot": bat_pa_tot, "pit_pa_tot": pit_pa_tot,
            "team_by_game": team_by_game,
        }, STATCAST_PATH)
        print(f"[cache] wrote PA-snapshot cache → {PA_CACHE_DIR.name}/")

    # ── Derive slate fields (NOT cat-encoded; raw strings preserved) ──
    today["starter_id"] = np.where(
        today["is_home"] == 1, today["away_starter_id"], today["home_starter_id"]
    ).astype("int64")
    today["batter_id"]   = today["batter_id"].astype("int64")
    today["starter_hand"] = today["pitcher_hand"]
    today["same_hand"]    = (today["bat_side"] == today["starter_hand"]).astype("int8")
    today["is_day_game"]  = (today["day_night"].astype(str) == "day").astype("int8")
    today["season"]       = today["game_date"].dt.year.astype(int)

    # opposing pitcher_team_id (for bullpen merge)
    pyd_starter = (
        pyd[["pitcher_id", "pitcher_team_id"]]
        .drop_duplicates("pitcher_id", keep="last")
        .rename(columns={"pitcher_id": "starter_id",
                         "pitcher_team_id": "opp_team_id"})
    )
    pyd_starter["starter_id"]  = pyd_starter["starter_id"].astype("int64")
    pyd_starter["opp_team_id"] = pd.to_numeric(
        pyd_starter["opp_team_id"], errors="coerce").astype("Int64")
    today = today.merge(pyd_starter, on="starter_id", how="left")

    # batter team abbr (for team_ba_7d merge) — team_by_game derived
    # above (either from cache or from this run's statcast load).
    today["game_id"] = today["game_id"].astype("int64")
    today = today.merge(team_by_game, on="game_id", how="left")
    today["batter_team_abbr"] = np.where(
        today["is_home"] == 1, today["home_team"], today["away_team"])

    # ── Platoon merges (need season key, BEFORE cat-encoding) ──
    today = today.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
    today = pd.merge_asof(
        today, bat_platoon_snap, on="game_date", by=["batter_id", "season"],
        direction="backward", allow_exact_matches=False)
    today = today.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
    today = pd.merge_asof(
        today, pit_platoon_snap.rename(columns={"pitcher_id": "starter_id"}),
        on="game_date", by=["starter_id", "season"],
        direction="backward", allow_exact_matches=False)

    # opp_hand resolution from RAW string sides
    today["b_ba_vs_opp_hand"]  = np.where(
        today["starter_hand"].astype(str) == "L",
        today["b_ba_vs_lhp"], today["b_ba_vs_rhp"])
    today["b_ops_vs_opp_hand"] = np.where(
        today["starter_hand"].astype(str) == "L",
        today["b_ops_vs_lhp"], today["b_ops_vs_rhp"])
    today["p_ba_vs_opp_hand"]  = np.where(
        today["bat_side"].astype(str) == "L",
        today["p_ba_vs_lhb"], today["p_ba_vs_rhb"])
    today["p_ops_vs_opp_hand"] = np.where(
        today["bat_side"].astype(str) == "L",
        today["p_ops_vs_lhb"], today["p_ops_vs_rhb"])

    # ── Snapshot merges ──
    today = today.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
    today = pd.merge_asof(today, bat_feat.rename(columns={"batter": "batter_id"}),
                          on="game_date", by="batter_id",
                          direction="backward", allow_exact_matches=False)
    today = today.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
    today = pd.merge_asof(today, pit_feat.rename(columns={"pitcher": "starter_id"}),
                          on="game_date", by="starter_id",
                          direction="backward", allow_exact_matches=False)
    today = pd.merge_asof(today, p_z_snap.rename(columns={"pitcher": "starter_id"}),
                          on="game_date", by="starter_id",
                          direction="backward", allow_exact_matches=False)
    today = pd.merge_asof(today,
        p_xwoba25_snap.rename(columns={"pitcher_id": "starter_id"}),
        on="game_date", by="starter_id",
        direction="backward", allow_exact_matches=False)
    today = today.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
    today = pd.merge_asof(today, bat_pt_snap, on="game_date", by="batter_id",
                          direction="backward", allow_exact_matches=False)
    today = today.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
    today = pd.merge_asof(today,
        pit_putaway_snap.rename(columns={"pitcher_id": "starter_id"}),
        on="game_date", by="starter_id",
        direction="backward", allow_exact_matches=False)

    # Bullpen — split rows w/ vs w/o opp_team_id (NaN can't merge_asof by-key)
    bullpen_snap = bullpen_snap.rename(columns={"pitcher_team_id": "opp_team_id"})
    bullpen_snap["opp_team_id"] = bullpen_snap["opp_team_id"].astype("Int64")
    today_with = today.dropna(subset=["opp_team_id"]).copy()
    today_no   = today[today["opp_team_id"].isna()].copy()
    if not today_with.empty:
        today_with = today_with.sort_values(
            ["game_date", "opp_team_id"]).reset_index(drop=True)
        today_with = pd.merge_asof(
            today_with, bullpen_snap, on="game_date", by="opp_team_id",
            direction="backward", allow_exact_matches=False)
    for col in ("p_bullpen_xwoba_50pa", "p_bullpen_hitrate_50pa",
                "p_bullpen_krate_50pa"):
        if col not in today_no.columns:
            today_no[col] = np.nan
    today = pd.concat([today_with, today_no], ignore_index=True)

    # v2 / Group B (b_walk_rate_50pa / p_contact_rate_50pa / team_ba_7d)
    # RETIRED — snapshots no longer computed, cached, or merged.

    # TTO + zone
    today = today.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
    today = pd.merge_asof(
        today, p_tto_snap.rename(columns={"pitcher_id": "starter_id"}),
        on="game_date", by="starter_id",
        direction="backward", allow_exact_matches=False)
    today = pd.merge_asof(
        today, p_zone_snap.rename(columns={"pitcher_id": "starter_id"}),
        on="game_date", by="starter_id",
        direction="backward", allow_exact_matches=False)
    today = today.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
    today = pd.merge_asof(
        today, b_tto_snap, on="game_date", by="batter_id",
        direction="backward", allow_exact_matches=False)
    today = pd.merge_asof(
        today, b_zone_snap, on="game_date", by="batter_id",
        direction="backward", allow_exact_matches=False)

    # season PA totals (b_pa_26 / p_pa_26)
    today = today.merge(bat_pa_tot, on="batter_id", how="left")
    today = today.merge(pit_pa_tot.rename(columns={"pitcher_id": "starter_id"}),
                        on="starter_id", how="left")

    # ── Shared interactions (NO park dependency) ──
    # (p_k_150pa_x_same_hand RETIRED with the rolling K-rate features.)
    today["p_z_contact_100pa_x_same_hand"] = (
        today["p_z_contact_allowed_100pa"] * today["same_hand"])
    # p_tto_decay_x_lineup retired — clean lineup ablation.
    today["b_zone_swing_x_p_zone_rate"] = (
        today["b_zone_swing_rate_50pa"] * today["p_zone_rate_50pa"])
    today["b_chase_x_p_chase_induced"] = (
        today["b_chase_rate_50pa"] * today["p_chase_induced_50pa"])
    today["b_ba_vs_opp_x_p_ba_vs_opp"] = (
        today["b_ba_vs_opp_hand"] * today["p_ba_vs_opp_hand"])

    # ── Lineup protection RETIRED — the clean lineup ablation drops
    # protection_ba / protection_ops / surrounding_ba and the
    # b_walk_rate_50pa_x_protection_ba interaction, so the shared frame
    # no longer carries them (and BATTER_YTD_PATH is no longer read here).

    # Metadata for fast-path validation by consumers
    today["__target_date"] = pd.to_datetime(target_date)
    today["__expected"]    = bool(expected)
    today["__built_at_ts"] = int(time.time())

    return today


def try_load_shared_slate(
    target_date: pd.Timestamp, expected: bool,
    path: Path = SHARED_PATH,
) -> pd.DataFrame | None:
    """Return the cached shared slate frame iff it exists AND its
    __target_date / __expected match. Any failure → None so the caller
    falls back to its own builder. Defensive by design: a stale or
    schema-divergent cache must never silently feed inference."""
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        if df.empty:
            return None
        td  = pd.to_datetime(df["__target_date"].iloc[0])
        exp = bool(df["__expected"].iloc[0])
        if td != pd.to_datetime(target_date) or exp != bool(expected):
            return None
        return df
    except Exception as e:
        print(f"[shared-slate] load failed ({e}); falling back to full build")
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=None,
                    help="Slate date (YYYY-MM-DD). Defaults to today's slate.")
    ap.add_argument("--expected", action="store_true",
                    help="Read from mlbStats_today_expected.parquet.")
    ap.add_argument("--force-rebuild", action="store_true",
                    help="Ignore any existing PA-snapshot cache, recompute "
                         "every snapshot, and overwrite the cache dir.")
    args = ap.parse_args()

    today_path = TODAY_PATH_EXPECTED if args.expected else TODAY_PATH
    if not today_path.exists():
        print(f"[error] {today_path.name} not found", file=sys.stderr)
        return 1

    meta = pd.read_parquet(today_path, columns=["game_date"])
    meta["game_date"] = pd.to_datetime(meta["game_date"])
    target_date = pd.to_datetime(args.date) if args.date else meta["game_date"].max()

    t0 = time.time()
    frame = build(target_date, today_path, args.expected,
                  force_rebuild=args.force_rebuild)
    elapsed = time.time() - t0

    # Atomic write — write to a temp sibling, then rename.
    tmp = SHARED_PATH.with_suffix(".parquet.tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(SHARED_PATH)
    print(f"[save] {SHARED_PATH.name}  {frame.shape}  "
          f"({elapsed:.1f}s build)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
