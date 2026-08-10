"""
train_production_v1_ba280.py — v1 ANY-HIT training, BA280-FILTERED variant.

Exact clone of train_production_v1_anyhit.py (same single-LightGBM
architecture, same 77 features, same params, same BBE filter, same
2026-05-14 cutoff, same got_hit_any target) with ONE change: the training
rows are additionally filtered to batter-games whose season-to-date batting
average ENTERING the game (leak-free avgYTD from mlb_ts.parquet) is >= .280.

Parallel artifact — the production v1 model (modeling/hit_model.v1_anyhit.joblib)
and every other existing model/log are untouched.

The v1 model is a single LGBMClassifier — there is NO weighted ensemble and
NO isotonic calibration anywhere in the v1 lineage, so this variant is a
single LGBMClassifier too (matching real v1).

Differences from train_production_pa.py:
  - Target: got_hit_any (binary, ≥1 hit by the batter in the game from
    ANY pitcher — starter or bullpen). Matches BTS scoring.
  - Loss:   binary logloss via LGBMClassifier.
  - Features: existing 41 + Tier 1 (A, B, C) = 52 total.
  - Row filter: entering-game BA (avgYTD) >= 0.280 (this variant only).

Tier 1 / Feature A — bullpen aggregate (per opposing team, 50 PA window):
    p_bullpen_xwoba_50pa
    p_bullpen_hitrate_50pa
    p_bullpen_krate_50pa

Tier 1 / Feature B — batter vs pitch-type (per batter, 100 PA window):
    b_ba_vs_fastball_100pa,   b_xwoba_vs_fastball_100pa
    b_ba_vs_breaking_100pa,   b_xwoba_vs_breaking_100pa
    b_ba_vs_offspeed_100pa,   b_xwoba_vs_offspeed_100pa

Tier 1 / Feature C — pitcher put-away (per starter, 50 PA window):
    p_putaway_primary_50pa
    p_putaway_secondary_50pa

Filter: per-season BBE qualification (same as production) + entering BA >= .280.
Train cutoff: 2026-05-14 (sees through 2026-05-13).

Save:
    modeling/hit_model.v1_anyhit_ba280.joblib
    data/production_v1_ba280_feature_importance.csv
    data/production_v1_ba280_metrics.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELING = ROOT / "modeling"
sys.path.insert(0, str(ROOT / "py"))
from bbe_filter import compute_bbe_qualified, BBE_PER_TEAM_GAME
from feature_helpers import (
    compute_p_z_contact_snapshot,
    compute_bullpen_aggregates,
    compute_batter_pitchtype_features,
    compute_pitcher_putaway,
    compute_batter_walk_rate,
    compute_pitcher_tto_snapshot,
    compute_batter_tto_snapshot,
    compute_batter_zone_discipline,
    compute_pitcher_zone_attack,
    compute_batter_platoon_splits,
    compute_pitcher_platoon_splits,
)
# RESTORED feature families that v1's 77-feature set still needs but which
# were retired from feature_helpers (see py/_v1_retired_features.py).
from _v1_retired_features import (
    compute_pitcher_l3_ba,
    compute_lineup_protection,
)

HIT_EVENTS_ML = {"Single", "Double", "Triple", "Home Run"}
K_EVENTS_ML = {"Strikeout", "Strikeout Double Play"}
HIT_EVENTS_PA = {"single", "double", "triple", "home_run"}
K_EVENTS_PA = {"strikeout", "strikeout_double_play"}
NON_PA_EVENTS_ML = {
    "Caught Stealing 2B", "Caught Stealing 3B", "Caught Stealing Home",
    "Pickoff 1B", "Pickoff 2B", "Pickoff 3B",
    "Pickoff Caught Stealing 2B", "Pickoff Caught Stealing 3B",
    "Pickoff Caught Stealing Home", "Pickoff Error 1B", "Pickoff Error 3B",
    "Runner Out", "Stolen Base 2B", "Stolen Base 3B",
    "Wild Pitch", "Balk", "Game Advisory",
}

BATTER_WINDOWS = [12, 50, 100, 250]
PITCHER_WINDOWS = [50, 100, 250]

CONTEXT_FEATURES = [
    "bat_side", "starter_hand", "same_hand",
    "lineup", "is_home", "day_night", "is_day_game", "series_game_number",
    "park_hits_factor", "umpire_krate",
]
BATTER_FEATURES = [
    f"b_{stat}_{N}pa" for N in BATTER_WINDOWS for stat in ("xwoba", "ev", "k", "hit")
]
PITCHER_FEATURES = [
    f"p_{stat}_{N}pa" for N in PITCHER_WINDOWS for stat in ("xwoba", "ev", "k", "hit")
]
INTERACTION_FEATURES = [
    "p_k_250pa_x_same_hand",
    "p_xwoba_250pa_x_park",
]
DISCIPLINE_FEATURES = [
    "p_z_contact_allowed_100pa",
    "p_z_contact_100pa_x_same_hand",
]
# Tier 1 additions — kept regardless of individual signal (per spec).
BULLPEN_FEATURES = [
    "p_bullpen_xwoba_50pa",
    "p_bullpen_hitrate_50pa",
    "p_bullpen_krate_50pa",
]
PITCHTYPE_FEATURES = [
    "b_ba_vs_fastball_100pa",   "b_xwoba_vs_fastball_100pa",
    "b_ba_vs_breaking_100pa",   "b_xwoba_vs_breaking_100pa",
    "b_ba_vs_offspeed_100pa",   "b_xwoba_vs_offspeed_100pa",
]
PUTAWAY_FEATURES = [
    "p_putaway_primary_50pa",
    "p_putaway_secondary_50pa",
]
LINEUP_PROTECTION_FEATURES = [
    "protection_ba", "protection_ops", "surrounding_ba",
    "b_walk_rate_50pa_x_protection_ba",
]
PITCHER_L3_FEATURES = ["p_l3_ba"]
# TTO + zone discipline — see train_production_v2_anyhit.py.
TTO_FEATURES = [
    "p_ba_tto1_150pa", "p_ba_tto3_150pa", "p_tto_decay",
    "b_ba_tto1_50pa",  "b_ba_tto3_50pa",  "b_tto_improvement",
    "p_tto_decay_x_lineup",
]
ZONE_FEATURES = [
    "b_zone_swing_rate_50pa", "b_zone_contact_rate_50pa",
    "b_chase_rate_50pa",
    "p_zone_rate_50pa", "p_chase_induced_50pa",
    "b_zone_swing_x_p_zone_rate", "b_chase_x_p_chase_induced",
]
# Platoon splits — see train_production_v2_anyhit.py.
PLATOON_FEATURES = [
    "b_ba_vs_opp_hand", "b_ops_vs_opp_hand",
    "p_ba_vs_opp_hand", "p_ops_vs_opp_hand",
    "b_ba_vs_opp_x_p_ba_vs_opp",
]
FEATURE_COLS = (
    CONTEXT_FEATURES + BATTER_FEATURES + PITCHER_FEATURES
    + INTERACTION_FEATURES + DISCIPLINE_FEATURES
    + BULLPEN_FEATURES + PITCHTYPE_FEATURES + PUTAWAY_FEATURES
    + LINEUP_PROTECTION_FEATURES + PITCHER_L3_FEATURES
    + TTO_FEATURES + ZONE_FEATURES + PLATOON_FEATURES
)
# 57 previously, + 7 TTO + 7 zone = 71, + 1 is_day_game = 72, + 5 platoon = 77.
assert len(FEATURE_COLS) == 77, len(FEATURE_COLS)

TRAIN_CUTOFF = "2026-05-14"


# ---------------------------------------------------------------------------
print("[load] mlbStats + statcast_raw + mlbStats_pitcherYTD")
ml = pd.read_parquet(DATA / "mlbStats.parquet")
sc = pd.read_parquet(DATA / "statcast_raw.parquet")
pyd = pd.read_parquet(DATA / "mlbStats_pitcherYTD.parquet")
ml["game_date"] = pd.to_datetime(ml["game_date"])
sc["game_date"] = pd.to_datetime(sc["game_date"])
if "game_date" in pyd.columns:
    pyd["game_date"] = pd.to_datetime(pyd["game_date"])


# ---------------------------------------------------------------------------
print("[filter] computing per-season BBE qualification (2.1 BBE / team-game)")
qualified_seasons, games_per_season = compute_bbe_qualified(DATA / "statcast_raw.parquet")
for s in sorted(qualified_seasons):
    print(f"  {s}: {len(qualified_seasons[s])} batters qualified  "
          f"({games_per_season[s]} max team-games, threshold "
          f"{BBE_PER_TEAM_GAME * games_per_season[s]:.0f} BBE)")


# ---------------------------------------------------------------------------
# Park / umpire factors from TRAIN events only
print("[context] building park_hits_factor and umpire_krate from train data")
pa_rows_ml = ml.loc[~ml["event"].isin(NON_PA_EVENTS_ML)]
train_pa = pa_rows_ml.loc[pa_rows_ml["game_date"] < TRAIN_CUTOFF].copy()
train_pa["is_hit"] = train_pa["event"].isin(HIT_EVENTS_ML).astype("int8")
train_pa["is_k"] = train_pa["event"].isin(K_EVENTS_ML).astype("int8")
league_hit_rate = float(train_pa["is_hit"].mean())
print(f"[context] league hit rate: {league_hit_rate:.4f}")

park_tab = train_pa.groupby("venue").agg(
    hit_rate=("is_hit", "mean"), n=("is_hit", "size")
).reset_index()
park_tab["park_hits_factor"] = park_tab["hit_rate"] / league_hit_rate
park_tab = park_tab.loc[park_tab["n"] >= 1000].reset_index(drop=True)
park_lookup = dict(zip(park_tab["venue"], park_tab["park_hits_factor"]))
print(f"[context] park factors: {len(park_lookup)} venues")

ump_tab = train_pa.groupby("plate_umpire_id").agg(
    k_rate=("is_k", "mean"), n=("is_k", "size")
).reset_index()
ump_tab = ump_tab.loc[ump_tab["n"] >= 500].reset_index(drop=True)
ump_lookup = {int(row.plate_umpire_id): float(row.k_rate) for row in ump_tab.itertuples()}
print(f"[context] umpire K-rates: {len(ump_lookup)} umps")


# ---------------------------------------------------------------------------
# PA-level reduction of statcast_raw (used by the legacy PA-window features
# and by the Tier 1 builders, which do their own reduction internally).
print("[pa-reduce] reducing statcast_raw to PA level")
pa_mask = sc["events"].notna() & sc["woba_denom"].notna()
pa = sc.loc[pa_mask].drop_duplicates(subset=["game_pk", "at_bat_number"], keep="last").copy()
pa["xwoba_pa"] = pa["estimated_woba_using_speedangle"].astype("float64")
pa["xwoba_pa"] = pa["xwoba_pa"].fillna(pa["woba_value"].astype("float64"))
pa["is_k"] = pa["events"].isin(K_EVENTS_PA).astype("float64")
pa["is_hit"] = pa["events"].isin(HIT_EVENTS_PA).astype("float64")
pa["ev"] = pa["launch_speed"].astype("float64")


def rolling_features(df, entity_col, windows, prefix):
    df = df.sort_values([entity_col, "game_date", "at_bat_number"]).reset_index(drop=True)
    g = df.groupby(entity_col, sort=False)
    out = df[[entity_col, "game_date"]].copy()
    for N in windows:
        mp = max(5, N // 5)
        out[f"{prefix}_xwoba_{N}pa"] = g["xwoba_pa"].transform(
            lambda s: s.rolling(N, min_periods=mp).mean()
        )
        out[f"{prefix}_ev_{N}pa"] = g["ev"].transform(
            lambda s: s.rolling(N, min_periods=mp).mean()
        )
        out[f"{prefix}_k_{N}pa"] = g["is_k"].transform(
            lambda s: s.rolling(N, min_periods=mp).mean()
        )
        out[f"{prefix}_hit_{N}pa"] = g["is_hit"].transform(
            lambda s: s.rolling(N, min_periods=mp).mean()
        )
    out = out.groupby([entity_col, "game_date"], as_index=False).tail(1)
    return out.sort_values(["game_date", entity_col]).reset_index(drop=True)


bat_feat = rolling_features(pa, "batter", BATTER_WINDOWS, "b")
pit_feat = rolling_features(pa, "pitcher", PITCHER_WINDOWS, "p")
bat_feat["batter"] = bat_feat["batter"].astype("int64")
pit_feat["pitcher"] = pit_feat["pitcher"].astype("int64")

print("[features] computing p_z_contact_allowed_100pa")
p_z_snap = compute_p_z_contact_snapshot(sc)
print("[features] computing p_l3_ba (last-3-starts BA allowed)")
p_l3_snap = compute_pitcher_l3_ba(ml)
print("[features] TTO — pitcher (150 PA), batter (50 PA)")
p_tto_snap = compute_pitcher_tto_snapshot(sc, window=150)
b_tto_snap = compute_batter_tto_snapshot(sc, window=50)
print("[features] zone discipline — batter + pitcher (50 PA)")
b_zone_snap = compute_batter_zone_discipline(sc, window=50)
p_zone_snap = compute_pitcher_zone_attack(sc, window=50)
print("[features] platoon splits — batter vs LHP/RHP, pitcher vs LHB/RHB (min 15 AB)")
bat_platoon_snap = compute_batter_platoon_splits(ml, min_ab=15)
pit_platoon_snap = compute_pitcher_platoon_splits(ml, min_ab=15)

# Tier 1 / Feature B — batter vs pitch-type
print("[features] Tier 1 / B — batter vs pitch-type splits (100 PA)")
bat_pt_snap = compute_batter_pitchtype_features(sc, window=100)

# Tier 1 / Feature C — pitcher put-away on primary/secondary
print("[features] Tier 1 / C — pitcher put-away on primary/secondary (50 PA)")
pit_putaway_snap = compute_pitcher_putaway(sc, primary_window=250, putaway_window=50)

# Tier 1 / Feature A — bullpen aggregates (per opposing-pitcher_team_id)
print("[features] Tier 1 / A — bullpen aggregates (50 PA, per opposing team)")
bullpen_snap = compute_bullpen_aggregates(sc, ml, pyd, window=50)


# ---------------------------------------------------------------------------
# Target + context aggregation. v1 target = got_hit_any (≥1 hit in game).
print("[target] computing got_hit_any per batter-game")
ml["starter_id"] = np.where(
    ml["is_home"] == 1, ml["away_starter_id"], ml["home_starter_id"]
)
ml["is_vs_starter"] = ml["pitcher_id"] == ml["starter_id"]
ml["is_hit"] = ml["event"].isin(HIT_EVENTS_ML)

starter_hand_lookup = (
    ml.loc[ml["is_vs_starter"], ["starter_id", "pitcher_hand"]]
    .dropna().drop_duplicates(subset=["starter_id"])
    .rename(columns={"pitcher_hand": "starter_hand"})
)
agg = ml.groupby(["game_id", "game_date", "batter_id"], sort=False).agg(
    hits_any=("is_hit", "sum"),
    is_home=("is_home", "first"),
    bat_side=("bat_side", "first"),
    lineup=("lineup", "first"),
    series_game_number=("series_game_number", "first"),
    day_night=("day_night", "first"),
    starter_id=("starter_id", "first"),
    venue=("venue", "first"),
    plate_umpire_id=("plate_umpire_id", "first"),
).reset_index()
agg["got_hit_any"] = (agg["hits_any"] >= 1).astype("int8")
agg = agg.merge(starter_hand_lookup, on="starter_id", how="left")
agg["same_hand"] = (agg["bat_side"] == agg["starter_hand"]).astype("int8")
# is_day_game from raw day_night string, before cat-encoding overwrites it.
agg["is_day_game"] = (agg["day_night"] == "day").astype("int8")
# Season for platoon-split merge before cat-encoding.
agg["season"] = agg["game_date"].dt.year.astype(int)
# Platoon splits — merged BEFORE cat-encoding so opp_hand can be
# resolved from L/R string values.
agg = agg.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
agg = pd.merge_asof(
    agg, bat_platoon_snap, on="game_date",
    by=["batter_id", "season"],
    direction="backward", allow_exact_matches=False,
)
agg = agg.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
agg = pd.merge_asof(
    agg, pit_platoon_snap.rename(columns={"pitcher_id": "starter_id"}),
    on="game_date", by=["starter_id", "season"],
    direction="backward", allow_exact_matches=False,
)
agg["b_ba_vs_opp_hand"]  = np.where(
    agg["starter_hand"] == "L", agg["b_ba_vs_lhp"],  agg["b_ba_vs_rhp"])
agg["b_ops_vs_opp_hand"] = np.where(
    agg["starter_hand"] == "L", agg["b_ops_vs_lhp"], agg["b_ops_vs_rhp"])
agg["p_ba_vs_opp_hand"]  = np.where(
    agg["bat_side"] == "L",     agg["p_ba_vs_lhb"],  agg["p_ba_vs_rhb"])
agg["p_ops_vs_opp_hand"] = np.where(
    agg["bat_side"] == "L",     agg["p_ops_vs_lhb"], agg["p_ops_vs_rhb"])
for col in ("bat_side", "starter_hand", "day_night"):
    agg[col] = agg[col].astype("category").cat.codes.astype("int16")
agg["batter_id"] = agg["batter_id"].astype("int64")
agg["starter_id"] = agg["starter_id"].astype("int64")

# Per-season BBE filter (season already assigned above)
qualified_pairs = {(b, s) for s, batters in qualified_seasons.items() for b in batters}
n_before = len(agg)
keys = list(zip(agg["batter_id"].astype(int), agg["season"]))
mask = pd.Series([k in qualified_pairs for k in keys], index=agg.index)
agg = agg.loc[mask].reset_index(drop=True)
print(f"[filter] batter-games: {n_before:,} -> {len(agg):,}")

# Opposing pitcher_team_id per batter-game — needed for bullpen merge.
# Resolved through the starter row in mlbStats_pitcherYTD (one entry per
# (game_id, pitcher_id) with pitcher_team_id).
pyd_starter = (
    pyd[["game_id", "pitcher_id", "pitcher_team_id"]]
    .rename(columns={"pitcher_id": "starter_id",
                     "pitcher_team_id": "opp_team_id"})
    .drop_duplicates(["game_id", "starter_id"], keep="last")
)
agg = agg.merge(pyd_starter, on=["game_id", "starter_id"], how="left")
agg["opp_team_id"] = pd.to_numeric(agg["opp_team_id"], errors="coerce").astype("Int64")

# Merge PA-window features
agg = agg.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
agg = pd.merge_asof(
    agg, bat_feat.rename(columns={"batter": "batter_id"}),
    on="game_date", by="batter_id",
    direction="backward", allow_exact_matches=False,
)
agg = agg.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
agg = pd.merge_asof(
    agg, pit_feat.rename(columns={"pitcher": "starter_id"}),
    on="game_date", by="starter_id",
    direction="backward", allow_exact_matches=False,
)

# Context lookups
agg["park_hits_factor"] = agg["venue"].map(park_lookup)
agg["umpire_krate"] = agg["plate_umpire_id"].astype("Int64").map(ump_lookup)

# Plate-discipline (pitcher zone-contact-allowed)
agg = agg.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
agg = pd.merge_asof(
    agg, p_z_snap.rename(columns={"pitcher": "starter_id"}),
    on="game_date", by="starter_id",
    direction="backward", allow_exact_matches=False,
)
# Pitcher last-3-starts BA-allowed
agg = pd.merge_asof(
    agg, p_l3_snap.rename(columns={"pitcher_id": "starter_id"}),
    on="game_date", by="starter_id",
    direction="backward", allow_exact_matches=False,
)

# Tier 1 / B — batter vs pitch-type
agg = agg.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
agg = pd.merge_asof(
    agg, bat_pt_snap, on="game_date", by="batter_id",
    direction="backward", allow_exact_matches=False,
)

# Tier 1 / C — pitcher put-away (starter)
agg = agg.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
agg = pd.merge_asof(
    agg, pit_putaway_snap.rename(columns={"pitcher_id": "starter_id"}),
    on="game_date", by="starter_id",
    direction="backward", allow_exact_matches=False,
)

# Tier 1 / A — bullpen aggregates by opposing team
# Drop rows without opp_team_id so merge_asof has a valid `by` key, then
# re-attach after merge.
bullpen_snap = bullpen_snap.rename(columns={"pitcher_team_id": "opp_team_id"})
bullpen_snap["opp_team_id"] = bullpen_snap["opp_team_id"].astype("Int64")
agg_with_team = agg.dropna(subset=["opp_team_id"]).copy()
agg_no_team   = agg[agg["opp_team_id"].isna()].copy()
agg_with_team = agg_with_team.sort_values(["game_date", "opp_team_id"]).reset_index(drop=True)
agg_with_team = pd.merge_asof(
    agg_with_team, bullpen_snap,
    on="game_date", by="opp_team_id",
    direction="backward", allow_exact_matches=False,
)
# Fill in NaN bullpen cols on the no-opp-team subset, then concat back.
for col in BULLPEN_FEATURES:
    if col not in agg_no_team.columns:
        agg_no_team[col] = np.nan
agg = pd.concat([agg_with_team, agg_no_team], ignore_index=True)

# TTO + zone discipline merges
agg = agg.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
agg = pd.merge_asof(
    agg, p_tto_snap.rename(columns={"pitcher_id": "starter_id"}),
    on="game_date", by="starter_id",
    direction="backward", allow_exact_matches=False,
)
agg = pd.merge_asof(
    agg, p_zone_snap.rename(columns={"pitcher_id": "starter_id"}),
    on="game_date", by="starter_id",
    direction="backward", allow_exact_matches=False,
)
agg = agg.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
agg = pd.merge_asof(
    agg, b_tto_snap, on="game_date", by="batter_id",
    direction="backward", allow_exact_matches=False,
)
agg = pd.merge_asof(
    agg, b_zone_snap, on="game_date", by="batter_id",
    direction="backward", allow_exact_matches=False,
)

# Interactions and platoon variants — after all base columns are populated.
agg["p_k_250pa_x_same_hand"] = agg["p_k_250pa"] * agg["same_hand"]
agg["p_xwoba_250pa_x_park"] = agg["p_xwoba_250pa"] * agg["park_hits_factor"]
agg["p_z_contact_100pa_x_same_hand"] = agg["p_z_contact_allowed_100pa"] * agg["same_hand"]

# TTO + zone interactions
agg["p_tto_decay_x_lineup"] = (
    agg["p_tto_decay"] * (agg["lineup"] <= 3).astype("float64")
)
agg["b_zone_swing_x_p_zone_rate"] = (
    agg["b_zone_swing_rate_50pa"] * agg["p_zone_rate_50pa"]
)
agg["b_chase_x_p_chase_induced"] = (
    agg["b_chase_rate_50pa"] * agg["p_chase_induced_50pa"]
)
# Platoon-split interaction
agg["b_ba_vs_opp_x_p_ba_vs_opp"] = (
    agg["b_ba_vs_opp_hand"] * agg["p_ba_vs_opp_hand"]
)

# Lineup protection (added across all models). v1 doesn't carry
# b_walk_rate_50pa as a standalone feature; computed here only for
# the interaction term.
print("[features] lineup protection (on-deck + surrounding YTD BA/OPS)")
batter_ytd_df = pd.read_parquet(
    DATA / "mlbStats_batterYTD.parquet",
    columns=["batter_id", "game_id", "game_date", "avgYTD", "opsYTD"],
)
batter_ytd_df["game_date"] = pd.to_datetime(batter_ytd_df["game_date"])
protection_df = compute_lineup_protection(
    agg[["game_id", "game_date", "batter_id", "lineup"]],
    batter_ytd_df,
)
agg = agg.merge(protection_df, on=["game_id", "batter_id"], how="left")

walk_snap = compute_batter_walk_rate(sc, window=50)
agg = agg.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
agg = pd.merge_asof(
    agg, walk_snap, on="game_date", by="batter_id",
    direction="backward", allow_exact_matches=False,
)
agg["b_walk_rate_50pa_x_protection_ba"] = (
    agg["b_walk_rate_50pa"] * agg["protection_ba"]
)


# ---------------------------------------------------------------------------
n_pre_cutoff = len(agg)
agg = agg.loc[agg["game_date"] < TRAIN_CUTOFF].reset_index(drop=True)
print(f"[cutoff] applied train cutoff {TRAIN_CUTOFF}: "
      f"{n_pre_cutoff:,} -> {len(agg):,} rows")


# ---------------------------------------------------------------------------
# BA280 ROW FILTER (the ONLY substantive difference from v1_anyhit).
# Keep batter-games whose season-to-date BA ENTERING the game is >= .280.
# Source: avgYTD in mlb_ts.parquet — confirmed leak-free (reflects only games
# strictly before the current one; corr with current-game hits ≈ 0.06 vs 0.25
# with the previous game). mlb_ts has no game_id, so we key by
# (batter_id, game_date); batter_game_num==0 rows are season-summary totals
# and are dropped, and we keep one entering value per (batter, date) to avoid
# doubleheader row explosion. Rows without an entering BA (season openers /
# batters missing from mlb_ts) fail the >= threshold and are excluded.
BA_MIN = 0.280
print(f"[ba280] loading entering-game BA (avgYTD) from mlb_ts.parquet")
mlb_ts = pd.read_parquet(
    DATA / "mlb_ts.parquet",
    columns=["batter_id", "game_date", "batter_game_num", "avgYTD"],
)
mlb_ts["game_date"] = pd.to_datetime(mlb_ts["game_date"])
mlb_ts["batter_id"] = mlb_ts["batter_id"].astype("int64")
entering_ba = (
    mlb_ts[mlb_ts["batter_game_num"] >= 1]
    .sort_values(["batter_id", "game_date", "batter_game_num"])
    .drop_duplicates(["batter_id", "game_date"], keep="first")
    [["batter_id", "game_date", "avgYTD"]]
)
agg["batter_id"] = agg["batter_id"].astype("int64")
agg = agg.merge(entering_ba, on=["batter_id", "game_date"], how="left")
n_pre_ba = len(agg)
n_have_ba = int(agg["avgYTD"].notna().sum())
agg = agg.loc[agg["avgYTD"] >= BA_MIN].reset_index(drop=True)
print(f"[ba280] entering-BA present on {n_have_ba:,}/{n_pre_ba:,} rows; "
      f"filter avgYTD >= {BA_MIN}: {n_pre_ba:,} -> {len(agg):,} rows "
      f"({100*len(agg)/n_pre_ba:.1f}% kept)")


# ---------------------------------------------------------------------------
# Train / val split — same 8-day val window as the existing prod script.
train_df = agg.copy()
unique_dates = np.sort(train_df["game_date"].unique())
val_dates = set(unique_dates[-8:].astype("datetime64[ns]"))
val_mask = train_df["game_date"].isin(val_dates).values
fit_mask = ~val_mask
print(f"[split] fit={int(fit_mask.sum()):,}, val={int(val_mask.sum()):,} "
      f"(val window {pd.Timestamp(unique_dates[-8]).date()} -> "
      f"{pd.Timestamp(unique_dates[-1]).date()})")

X = train_df[FEATURE_COLS]
y = train_df["got_hit_any"].astype("int8").values


# ---------------------------------------------------------------------------
# Fit LightGBM (binary classification — any-hit)
print("[train] fitting LightGBM binary classifier (any-hit)")
model = lgb.LGBMClassifier(
    objective="binary",
    n_estimators=2000,
    learning_rate=0.03,
    num_leaves=63,
    min_data_in_leaf=200,
    feature_fraction=0.9,
    bagging_fraction=0.9,
    bagging_freq=5,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)
model.fit(
    X.loc[fit_mask], y[fit_mask],
    eval_set=[(X.loc[val_mask], y[val_mask])],
    eval_metric="binary_logloss",
    callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
)
print(f"[train] best_iteration={model.best_iteration_}")

# Val metrics
val_prob = model.predict_proba(X.loc[val_mask], num_iteration=model.best_iteration_)[:, 1]
val_logloss = log_loss(y[val_mask], val_prob)
val_auc = roc_auc_score(y[val_mask], val_prob)
val_aucpr = average_precision_score(y[val_mask], val_prob)
val_base = float(y[val_mask].mean())
print(f"[train] val log-loss = {val_logloss:.4f}  ROC-AUC = {val_auc:.4f}  "
      f"AUC-PR = {val_aucpr:.4f}  base = {val_base:.4f}")


# ---------------------------------------------------------------------------
# STEP 5 head-to-head: score the UNFILTERED Production v1 baseline on the
# SAME BA280-filtered val rows (a subset of v1's own last-8-days val window,
# so no leakage) for an apples-to-apples ROC-AUC / AUC-PR comparison.
BASELINE_PATH = MODELING / "hit_model.v1_anyhit.joblib"
base_val_auc = base_val_aucpr = None
if BASELINE_PATH.exists():
    base_bundle = joblib.load(BASELINE_PATH)
    base_model = base_bundle["model"]
    base_med = base_bundle["imputer_medians"]
    Xv = X.loc[val_mask].copy()
    for c in FEATURE_COLS:
        Xv[c] = pd.to_numeric(Xv[c], errors="coerce").fillna(base_med.get(c))
    base_prob = base_model.predict_proba(
        Xv.values, num_iteration=base_bundle.get("best_iteration"))[:, 1]
    base_val_auc = float(roc_auc_score(y[val_mask], base_prob))
    base_val_aucpr = float(average_precision_score(y[val_mask], base_prob))
    print(f"[compare] SAME BA280 val rows (n={int(val_mask.sum()):,}, "
          f"base rate {val_base:.3f}):")
    print(f"[compare]   Production v1  (baseline): ROC-AUC {base_val_auc:.4f}  "
          f"AUC-PR {base_val_aucpr:.4f}")
    print(f"[compare]   Production v1 BA280       : ROC-AUC {val_auc:.4f}  "
          f"AUC-PR {val_aucpr:.4f}")
else:
    print(f"[compare] baseline {BASELINE_PATH.name} not found — "
          f"skipping head-to-head")


# ---------------------------------------------------------------------------
imputer = SimpleImputer(strategy="median").fit(X)


# ---------------------------------------------------------------------------
imp = pd.DataFrame({
    "feature": FEATURE_COLS,
    "gain": model.booster_.feature_importance(importance_type="gain"),
    "split": model.booster_.feature_importance(importance_type="split"),
}).sort_values("gain", ascending=False).reset_index(drop=True)
imp["rank"] = range(1, len(imp) + 1)
print("\n[importance] top 20 (gain)")
print(imp[["rank", "feature", "gain", "split"]].head(20).to_string(index=False))

tier1_ranks = imp[imp["feature"].isin(
    BULLPEN_FEATURES + PITCHTYPE_FEATURES + PUTAWAY_FEATURES
)][["rank", "feature", "gain"]]
print("\n[importance] Tier 1 feature ranks")
print(tier1_ranks.to_string(index=False))


# ---------------------------------------------------------------------------
print("\n[save] persisting model + lookups to hit_model.v1_anyhit_ba280.joblib")
joblib.dump(
    {
        "model": model,
        "feature_cols": FEATURE_COLS,
        "context_features": CONTEXT_FEATURES,
        "batter_features": BATTER_FEATURES,
        "pitcher_features": PITCHER_FEATURES,
        "bullpen_features": BULLPEN_FEATURES,
        "pitchtype_features": PITCHTYPE_FEATURES,
        "putaway_features": PUTAWAY_FEATURES,
        "park_lookup": park_lookup,
        "umpire_lookup": ump_lookup,
        "filter_type": "bbe_per_season",
        "bbe_per_team_game": BBE_PER_TEAM_GAME,
        "ba280_filter_min": BA_MIN,
        "entering_ba_source": "mlb_ts.parquet::avgYTD (leak-free entering-game BA)",
        "qualified_batter_seasons": {
            int(s): [int(b) for b in batters]
            for s, batters in qualified_seasons.items()
        },
        "bbe_games_per_season": {int(s): int(g) for s, g in games_per_season.items()},
        "imputer_medians": dict(zip(FEATURE_COLS, imputer.statistics_.tolist())),
        "best_iteration": int(model.best_iteration_),
        "val_logloss": float(val_logloss),
        "val_auc": float(val_auc),
        "val_aucpr": float(val_aucpr),
        "val_base_rate": val_base,
        "baseline_v1_val_auc_same_rows": base_val_auc,
        "baseline_v1_val_aucpr_same_rows": base_val_aucpr,
        "metadata": {
            "experiment": "production_v1_anyhit_ba280",
            "target": "got_hit_any (binary, >= 1 hit any pitcher)",
            "loss": "binary_logloss",
            "philosophy": "v1_anyhit (single LGBM, 77 feats, BBE) + entering-BA >= .280 row filter",
            "n_features": len(FEATURE_COLS),
            "ba280_filter_min": BA_MIN,
            "training_universe": "2022-2026",
            "training_through": str(train_df["game_date"].max().date()),
            "val_window_start": str(pd.Timestamp(unique_dates[-8]).date()),
            "val_window_end": str(pd.Timestamp(unique_dates[-1]).date()),
            "league_hit_rate_train": league_hit_rate,
        },
    },
    MODELING / "hit_model.v1_anyhit_ba280.joblib",
)
imp.to_csv(DATA / "production_v1_ba280_feature_importance.csv", index=False)
with open(DATA / "production_v1_ba280_metrics.json", "w") as f:
    json.dump({
        "best_iteration": int(model.best_iteration_),
        "val_logloss": float(val_logloss),
        "val_auc": float(val_auc),
        "val_aucpr": float(val_aucpr),
        "val_base_rate": val_base,
        "baseline_v1_val_auc_same_rows": base_val_auc,
        "baseline_v1_val_aucpr_same_rows": base_val_aucpr,
        "n_features": len(FEATURE_COLS),
        "n_train_rows": int(fit_mask.sum()),
        "n_val_rows": int(val_mask.sum()),
        "ba280_filter_min": BA_MIN,
        "tier1_feature_ranks": tier1_ranks.set_index("feature")["rank"].to_dict(),
        "top20_features_by_gain": imp.head(20)[["feature", "gain"]].values.tolist(),
    }, f, indent=2)

print(f"[save] -> modeling/hit_model.v1_anyhit_ba280.joblib")
print(f"[save] -> data/production_v1_ba280_feature_importance.csv")
print(f"[save] -> data/production_v1_ba280_metrics.json")
