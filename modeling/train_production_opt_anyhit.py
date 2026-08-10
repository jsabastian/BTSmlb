"""
train_production_opt_anyhit.py — Optuna-optimized LightGBM any-hit
trainer over the current 79-feature set. The LightGBM hyperparameters
come from the optimize_lgbm_v2.py study (data/optuna_lgbm_v2_best.json —
best trial #185, avg per-day top-5 hit rate 0.7276 over 5-fold
time-series CV, re-tuned on these 79 features). The prior params (trial
#131 from the May optimize_lgbm.py study, tuned on the old 76-feature
set) are retained as a rollback-reference comment at the model block.

The v2_anyhit artifact at modeling/hit_model.v2_anyhit.joblib is
untouched.

Save:
    modeling/hit_model.opt_anyhit.joblib                 (NEW — does not overwrite v2)
    data/production_opt_anyhit_feature_importance.csv
    data/production_opt_anyhit_metrics.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
# DATA / MODELING are env-overridable so a one-off experiment (e.g. a
# start-date data ablation) can point at FILTERED data + a scratch output
# dir without touching the production data/ or modeling/ artifacts. Normal
# runs (env unset) resolve to the real dirs.
DATA = Path(os.environ.get("BTS_DATA_DIR") or (ROOT / "data"))
MODELING = Path(os.environ.get("BTS_MODELING_DIR") or (ROOT / "modeling"))
sys.path.insert(0, str(ROOT / "py"))
from bbe_filter import compute_bbe_qualified, BBE_PER_TEAM_GAME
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

# Recency-only batter windows. 250 PA dropped on the batter side (per
# the recency-vs-baseline experiment) — Kurtz/Bichette/Turner analysis
# showed 250 PA anchored "coasting on reputation" picks too heavily.
# Pitcher side: the 250 PA window was replaced with 150 PA (more
# responsive to current form while still steadier than the 50/100 PA
# windows).
BATTER_WINDOWS = [12, 50, 100]
PITCHER_WINDOWS = [50, 100, 150]

CONTEXT_FEATURES = [
    "bat_side", "starter_hand", "same_hand",
    "is_home", "day_night", "is_day_game", "series_game_number",
    "park_hits_factor", "umpire_krate",
]
BATTER_FEATURES = [
    f"b_{stat}_{N}pa" for N in BATTER_WINDOWS for stat in ("xwoba", "ev", "hit")
]
PITCHER_FEATURES = [
    f"p_{stat}_{N}pa" for N in PITCHER_WINDOWS for stat in ("xwoba", "ev", "hit")
]
# Same-window trend deltas (current N-window − the N PAs before it; see
# feature_helpers.compute_rolling_window_features). One delta per
# (window, stat), emitted alongside each absolute rolling feature above.
BATTER_DELTA_FEATURES = [
    f"b_{stat}_{N}pa_delta" for N in BATTER_WINDOWS for stat in ("xwoba", "ev", "hit")
]
PITCHER_DELTA_FEATURES = [
    f"p_{stat}_{N}pa_delta" for N in PITCHER_WINDOWS for stat in ("xwoba", "ev", "hit")
]
# p_k_150pa_x_same_hand RETIRED with the rolling K-rate features.
INTERACTION_FEATURES = ["p_xwoba_150pa_x_park"]
DISCIPLINE_FEATURES = ["p_z_contact_allowed_100pa", "p_z_contact_100pa_x_same_hand"]
BULLPEN_FEATURES = [
    "p_bullpen_xwoba_50pa", "p_bullpen_hitrate_50pa", "p_bullpen_krate_50pa",
]
PITCHTYPE_FEATURES = [
    "b_ba_vs_fastball_100pa",   "b_xwoba_vs_fastball_100pa",
    "b_ba_vs_breaking_100pa",   "b_xwoba_vs_breaking_100pa",
    "b_ba_vs_offspeed_100pa",   "b_xwoba_vs_offspeed_100pa",
]
PUTAWAY_FEATURES = [
    "p_putaway_primary_50pa", "p_putaway_secondary_50pa",
]
# v2 / Group B context — RETIRED. b_walk_rate_50pa (redundant with
# xwOBA), p_contact_rate_50pa (redundant with p_k + xwOBA), and
# team_ba_7d (near-zero gain) were removed from all 3 active models.
V2_CONTEXT_FEATURES: list[str] = []
V2_NEW_FEATURES = V2_CONTEXT_FEATURES
# LINEUP_PROTECTION_FEATURES retired — lineup-derived features removed
# in the clean lineup ablation (protection_ba / protection_ops /
# surrounding_ba / b_walk_rate_50pa_x_protection_ba dropped).
PITCHER_XWOBA25_FEATURES = ["p_xwoba_25pa", "p_xwoba_25pa_delta"]

# TTO (Times-Through-Order) — captures pitcher fade and batter
# adjustment across multiple looks within a single game.
# (p_tto_decay_x_lineup retired with the lineup ablation.)
TTO_FEATURES = [
    "p_ba_tto1_150pa", "p_ba_tto3_150pa", "p_tto_decay",
    "b_ba_tto1_50pa",  "b_ba_tto3_50pa",  "b_tto_improvement",
]
# Zone discipline — strike-zone swing/contact/chase rates +
# pitcher zone-attack rates. Interactions capture combined
# aggressive-batter × zone-attacking-pitcher and undisciplined-
# batter × chase-inducing-pitcher matchups.
ZONE_FEATURES = [
    "b_zone_swing_rate_50pa", "b_zone_contact_rate_50pa",
    "b_chase_rate_50pa",
    "p_zone_rate_50pa", "p_chase_induced_50pa",
    "b_zone_swing_x_p_zone_rate", "b_chase_x_p_chase_induced",
]
# Platoon splits — season-to-date BA + OPS resolved to the hand the
# batter is facing today (and the hand the pitcher is facing today),
# plus a cross-side interaction. NaN cells (< 15 same-hand ABs) get
# filled with the imputer's league median, which approximates the
# league-average split.
PLATOON_FEATURES = [
    "b_ba_vs_opp_hand", "b_ops_vs_opp_hand",
    "p_ba_vs_opp_hand", "p_ops_vs_opp_hand",
    "b_ba_vs_opp_x_p_ba_vs_opp",
]

FEATURE_COLS = (
    CONTEXT_FEATURES + BATTER_FEATURES + PITCHER_FEATURES
    + BATTER_DELTA_FEATURES + PITCHER_DELTA_FEATURES
    + INTERACTION_FEATURES + DISCIPLINE_FEATURES
    + BULLPEN_FEATURES + PITCHTYPE_FEATURES + PUTAWAY_FEATURES
    + V2_NEW_FEATURES
    + PITCHER_XWOBA25_FEATURES
    + TTO_FEATURES + ZONE_FEATURES + PLATOON_FEATURES
)
# 92 − rolling K-rate removal: 6 batter (b_k_{12,50,100}pa + deltas) +
# 6 pitcher (p_k_{50,100,150}pa + deltas) + 1 (p_k_150pa_x_same_hand) = 79.
assert len(FEATURE_COLS) == 79, len(FEATURE_COLS)

# Rolling train cutoff = today, so training includes through yesterday's
# completed games (the filter is game_date < TRAIN_CUTOFF). The val window
# below auto-rolls to the most recent 8 game-dates of data. Env-overridable
# so hyperparameter sweeps (e.g. modeling/optimize_lgbm_v2.py) can pin a
# fixed cutoff to extend/reproduce a specific CV window. Unset -> today.
TRAIN_CUTOFF = os.environ.get("BTS_TRAIN_CUTOFF") or pd.Timestamp.today().normalize().strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
print("[load] mlbStats + statcast_raw + mlbStats_pitcherYTD")
ml = pd.read_parquet(DATA / "mlbStats.parquet")
sc = pd.read_parquet(DATA / "statcast_raw.parquet")
pyd = pd.read_parquet(DATA / "mlbStats_pitcherYTD.parquet")
ml["game_date"] = pd.to_datetime(ml["game_date"])
sc["game_date"] = pd.to_datetime(sc["game_date"])
if "game_date" in pyd.columns:
    pyd["game_date"] = pd.to_datetime(pyd["game_date"])


print("[filter] computing per-season BBE qualification (2.1 BBE / team-game)")
qualified_seasons, games_per_season = compute_bbe_qualified(DATA / "statcast_raw.parquet")
for s in sorted(qualified_seasons):
    print(f"  {s}: {len(qualified_seasons[s])} batters qualified  "
          f"({games_per_season[s]} max team-games, threshold "
          f"{BBE_PER_TEAM_GAME * games_per_season[s]:.0f} BBE)")


# ---------------------------------------------------------------------------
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
# PA-level reduction
print("[pa-reduce] reducing statcast_raw to PA level")
pa_mask = sc["events"].notna() & sc["woba_denom"].notna()
pa = sc.loc[pa_mask].drop_duplicates(subset=["game_pk", "at_bat_number"], keep="last").copy()
pa["xwoba_pa"] = pa["estimated_woba_using_speedangle"].astype("float64")
pa["xwoba_pa"] = pa["xwoba_pa"].fillna(pa["woba_value"].astype("float64"))
pa["is_k"] = pa["events"].isin(K_EVENTS_PA).astype("float64")
pa["is_hit"] = pa["events"].isin(HIT_EVENTS_PA).astype("float64")
pa["ev"] = pa["launch_speed"].astype("float64")


def rolling_features(df, entity_col, windows, prefix):
    # Delegates to feature_helpers.compute_rolling_window_features,
    # which now also emits same-window {stat}_{N}pa_delta columns
    # alongside the absolute {stat}_{N}pa values.
    return compute_rolling_window_features(df, entity_col, windows, prefix)


bat_feat = rolling_features(pa, "batter", BATTER_WINDOWS, "b")
pit_feat = rolling_features(pa, "pitcher", PITCHER_WINDOWS, "p")
bat_feat["batter"] = bat_feat["batter"].astype("int64")
pit_feat["pitcher"] = pit_feat["pitcher"].astype("int64")

print("[features] p_z_contact_allowed_100pa")
p_z_snap = compute_p_z_contact_snapshot(sc)
print("[features] p_xwoba_25pa (rolling 25 PA xwOBA allowed)")
p_xwoba25_snap = compute_pitcher_xwoba_25pa(sc)
print("[features] Tier 1 / B — batter vs pitch-type splits (100 PA)")
bat_pt_snap = compute_batter_pitchtype_features(sc, window=100)
print("[features] Tier 1 / C — pitcher put-away (50 PA)")
pit_putaway_snap = compute_pitcher_putaway(sc, primary_window=250, putaway_window=50)
print("[features] Tier 1 / A — bullpen aggregates (50 PA)")
bullpen_snap = compute_bullpen_aggregates(sc, ml, pyd, window=50)
# v2 / Group B (b_walk_rate_50pa / team_ba_7d / p_contact_rate_50pa)
# RETIRED — snapshots no longer computed or merged.
print("[features] TTO — pitcher (150 PA), batter (50 PA)")
p_tto_snap = compute_pitcher_tto_snapshot(sc, window=150)
b_tto_snap = compute_batter_tto_snapshot(sc, window=50)
print("[features] zone discipline — batter + pitcher (50 PA)")
b_zone_snap = compute_batter_zone_discipline(sc, window=50)
p_zone_snap = compute_pitcher_zone_attack(sc, window=50)
print("[features] platoon splits — batter vs LHP/RHP, pitcher vs LHB/RHB (min 15 AB)")
bat_platoon_snap = compute_batter_platoon_splits(ml, min_ab=15)
pit_platoon_snap = compute_pitcher_platoon_splits(ml, min_ab=15)


# ---------------------------------------------------------------------------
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
# Season needed for platoon-split merge (by=[entity, season]) before
# cat-encoding overwrites bat_side / starter_hand strings.
agg["season"] = agg["game_date"].dt.year.astype(int)
# Platoon splits — season-to-date BA/OPS by opposing hand. Merged
# BEFORE cat-encoding so opp_hand can be resolved from the raw L/R
# string values.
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
# Resolve "vs opp_hand" view from the still-string bat_side /
# starter_hand. Use np.where so NaN propagates correctly.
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

# Per-season BBE filter (season already assigned above for platoon merges)
qualified_pairs = {(b, s) for s, batters in qualified_seasons.items() for b in batters}
n_before = len(agg)
keys = list(zip(agg["batter_id"].astype(int), agg["season"]))
mask = pd.Series([k in qualified_pairs for k in keys], index=agg.index)
agg = agg.loc[mask].reset_index(drop=True)
print(f"[filter] batter-games: {n_before:,} -> {len(agg):,}")

# Opposing pitcher_team_id per batter-game (for bullpen merge)
pyd_starter = (
    pyd[["game_id", "pitcher_id", "pitcher_team_id"]]
    .rename(columns={"pitcher_id": "starter_id",
                     "pitcher_team_id": "opp_team_id"})
    .drop_duplicates(["game_id", "starter_id"], keep="last")
)
agg = agg.merge(pyd_starter, on=["game_id", "starter_id"], how="left")
agg["opp_team_id"] = pd.to_numeric(agg["opp_team_id"], errors="coerce").astype("Int64")

# Batter team_abbr per batter-game (for team_ba_7d merge). Derived from
# statcast per-game home_team/away_team + the batter-game is_home flag.
team_by_game = (
    sc[["game_pk", "home_team", "away_team"]]
    .drop_duplicates("game_pk")
    .rename(columns={"game_pk": "game_id"})
)
team_by_game["game_id"] = team_by_game["game_id"].astype("int64")
agg["game_id"] = agg["game_id"].astype("int64")
agg = agg.merge(team_by_game, on="game_id", how="left")
agg["batter_team_abbr"] = np.where(
    agg["is_home"] == 1, agg["home_team"], agg["away_team"]
)


# ---------------------------------------------------------------------------
# Merge feature snapshots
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

agg["park_hits_factor"] = agg["venue"].map(park_lookup)
agg["umpire_krate"] = agg["plate_umpire_id"].astype("Int64").map(ump_lookup)

agg = agg.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
agg = pd.merge_asof(
    agg, p_z_snap.rename(columns={"pitcher": "starter_id"}),
    on="game_date", by="starter_id",
    direction="backward", allow_exact_matches=False,
)
agg = pd.merge_asof(
    agg, p_xwoba25_snap.rename(columns={"pitcher_id": "starter_id"}),
    on="game_date", by="starter_id",
    direction="backward", allow_exact_matches=False,
)

agg = agg.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
agg = pd.merge_asof(
    agg, bat_pt_snap, on="game_date", by="batter_id",
    direction="backward", allow_exact_matches=False,
)

agg = agg.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
agg = pd.merge_asof(
    agg, pit_putaway_snap.rename(columns={"pitcher_id": "starter_id"}),
    on="game_date", by="starter_id",
    direction="backward", allow_exact_matches=False,
)

# v2 / Group B (b_walk_rate_50pa / p_contact_rate_50pa / team_ba_7d)
# RETIRED — their merges are removed (no longer model features).

# Bullpen merge by opposing team
bullpen_snap = bullpen_snap.rename(columns={"pitcher_team_id": "opp_team_id"})
bullpen_snap["opp_team_id"] = bullpen_snap["opp_team_id"].astype("Int64")
agg_with = agg.dropna(subset=["opp_team_id"]).copy()
agg_no   = agg[agg["opp_team_id"].isna()].copy()
agg_with = agg_with.sort_values(["game_date", "opp_team_id"]).reset_index(drop=True)
agg_with = pd.merge_asof(
    agg_with, bullpen_snap, on="game_date", by="opp_team_id",
    direction="backward", allow_exact_matches=False,
)
for col in BULLPEN_FEATURES:
    if col not in agg_no.columns:
        agg_no[col] = np.nan
agg = pd.concat([agg_with, agg_no], ignore_index=True)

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

# Interactions and ratios — must come AFTER all base columns populated.
# (p_k_150pa_x_same_hand RETIRED with the rolling K-rate features.)
agg["p_xwoba_150pa_x_park"] = agg["p_xwoba_150pa"] * agg["park_hits_factor"]
agg["p_z_contact_100pa_x_same_hand"] = agg["p_z_contact_allowed_100pa"] * agg["same_hand"]

# TTO + zone interactions (p_tto_decay_x_lineup retired — lineup ablation)
agg["b_zone_swing_x_p_zone_rate"] = (
    agg["b_zone_swing_rate_50pa"] * agg["p_zone_rate_50pa"]
)
agg["b_chase_x_p_chase_induced"] = (
    agg["b_chase_rate_50pa"] * agg["p_chase_induced_50pa"]
)

# Platoon-split interaction: batter's split BA × pitcher's split BA-allowed
# against the same opposing hand. Captures "Gonzales bad vs LHP AND Corbin
# decent vs RHB" as a combined signal.
agg["b_ba_vs_opp_x_p_ba_vs_opp"] = (
    agg["b_ba_vs_opp_hand"] * agg["p_ba_vs_opp_hand"]
)

# (momentum ratios removed — they depended on b_*_250pa.)
# Lineup protection retired — the clean lineup ablation drops
# protection_ba / protection_ops / surrounding_ba and the
# b_walk_rate_50pa_x_protection_ba interaction.


# ---------------------------------------------------------------------------
n_pre_cutoff = len(agg)
agg = agg.loc[agg["game_date"] < TRAIN_CUTOFF].reset_index(drop=True)
print(f"[cutoff] applied train cutoff {TRAIN_CUTOFF}: "
      f"{n_pre_cutoff:,} -> {len(agg):,} rows")


# ---------------------------------------------------------------------------
# Sweep checkpoint — when SWEEP_PREP_ONLY=1 is set in the environment,
# dump the fully-merged training frame (+ feature lists) to SWEEP_PREP_PATH
# and exit BEFORE fitting. This lets feature/hyperparameter sweeps (e.g.
# modeling/sweep_forward_selection.py) reuse the exact leak-free data prep
# instead of duplicating it. Normal runs (env var unset) skip this block
# and train as usual.
import os as _os, pickle as _pkl
if _os.environ.get("SWEEP_PREP_ONLY") == "1":
    _sweep_path = _os.environ["SWEEP_PREP_PATH"]
    with open(_sweep_path, "wb") as _f:
        _pkl.dump({
            "agg": agg,
            "FEATURE_COLS": FEATURE_COLS,
            "CONTEXT_FEATURES": CONTEXT_FEATURES,
            "BATTER_FEATURES": BATTER_FEATURES,
            "PITCHER_FEATURES": PITCHER_FEATURES,
            "BULLPEN_FEATURES": BULLPEN_FEATURES,
            "PITCHTYPE_FEATURES": PITCHTYPE_FEATURES,
            "PUTAWAY_FEATURES": PUTAWAY_FEATURES,
            "V2_CONTEXT_FEATURES": V2_CONTEXT_FEATURES,
            "TRAIN_CUTOFF": TRAIN_CUTOFF,
            "park_lookup": park_lookup,
            "ump_lookup": ump_lookup,
            "league_hit_rate": league_hit_rate,
        }, _f)
    print(f"[SWEEP_PREP_ONLY] dumped frame ({len(agg):,} rows × "
          f"{len(FEATURE_COLS)} feats) → {_sweep_path}; exit before train")
    sys.exit(0)


# ---------------------------------------------------------------------------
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


print("[train] fitting LightGBM binary classifier (any-hit, OPTUNA-optimized)")
# Hyperparameters from data/optuna_lgbm_v2_best.json (best trial #185,
# avg per-day top-5 hit rate 0.7276 over 5-fold time-series CV, re-tuned
# on the CURRENT 79-feature set). subsample_freq=5 is required for
# `subsample` < 1.0 to take effect under LightGBM's bagging semantics.
#
# Trial #131 (May study, 76-feat set) — rollback reference:
#     n_estimators=458,
#     max_depth=3,
#     learning_rate=0.033169576736978804,
#     num_leaves=94,
#     min_child_samples=63,
#     subsample=0.9748934480008654,
#     subsample_freq=5,
#     colsample_bytree=0.5229578911593888,
#     reg_alpha=2.30505864103305e-06,
#     reg_lambda=0.0019423849729638535,
#     min_split_gain=0.013146016606275499,
model = lgb.LGBMClassifier(
    objective="binary",
    n_estimators=397,
    max_depth=3,
    learning_rate=0.036560462432708996,
    num_leaves=74,
    min_child_samples=78,
    subsample=0.7161213229638881,
    subsample_freq=5,
    colsample_bytree=0.6849129997306447,
    reg_alpha=0.13015073417461712,
    reg_lambda=1.725376946401288e-05,
    min_split_gain=0.12838351978947765,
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

val_prob = model.predict_proba(X.loc[val_mask], num_iteration=model.best_iteration_)[:, 1]
val_logloss = log_loss(y[val_mask], val_prob)
val_auc = roc_auc_score(y[val_mask], val_prob)
val_base = float(y[val_mask].mean())
print(f"[train] val log-loss = {val_logloss:.4f}  AUC = {val_auc:.4f}  base = {val_base:.4f}")


imputer = SimpleImputer(strategy="median").fit(X)


imp = pd.DataFrame({
    "feature": FEATURE_COLS,
    "gain": model.booster_.feature_importance(importance_type="gain"),
    "split": model.booster_.feature_importance(importance_type="split"),
}).sort_values("gain", ascending=False).reset_index(drop=True)
imp["rank"] = range(1, len(imp) + 1)
print("\n[importance] top 20 (gain)")
print(imp[["rank", "feature", "gain", "split"]].head(20).to_string(index=False))

v2_ranks = imp[imp["feature"].isin(V2_NEW_FEATURES)][["rank", "feature", "gain"]]
print("\n[importance] v2 feature ranks (7 new features)")
print(v2_ranks.to_string(index=False))


print("\n[save] persisting model + lookups to hit_model.opt_anyhit.joblib")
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
        "v2_context_features": V2_CONTEXT_FEATURES,
        "park_lookup": park_lookup,
        "umpire_lookup": ump_lookup,
        "filter_type": "bbe_per_season",
        "bbe_per_team_game": BBE_PER_TEAM_GAME,
        "qualified_batter_seasons": {
            int(s): [int(b) for b in batters]
            for s, batters in qualified_seasons.items()
        },
        "bbe_games_per_season": {int(s): int(g) for s, g in games_per_season.items()},
        "imputer_medians": dict(zip(FEATURE_COLS, imputer.statistics_.tolist())),
        "best_iteration": int(model.best_iteration_),
        "val_logloss": float(val_logloss),
        "val_auc": float(val_auc),
        "val_base_rate": val_base,
        "metadata": {
            "experiment": "production_opt_anyhit",
            "target": "got_hit_any (binary, >= 1 hit any pitcher)",
            "loss": "binary_logloss",
            "philosophy": "v2_anyhit data prep + Optuna-tuned LightGBM hyperparameters (trial #185 of optuna_lgbm_v2 study, re-tuned on the current 79-feature set, avg top-5 hit rate 0.7276 over 5-fold time-series CV)",
            "n_features": len(FEATURE_COLS),
            "training_universe": "2022-2026",
            "training_through": str(train_df["game_date"].max().date()),
            "val_window_start": str(pd.Timestamp(unique_dates[-8]).date()),
            "val_window_end": str(pd.Timestamp(unique_dates[-1]).date()),
            "league_hit_rate_train": league_hit_rate,
            "optuna_study": "optuna_lgbm_v2_best.json",
            "optuna_best_trial": 185,
            "optuna_avg_top5_cv": 0.7276,
        },
    },
    MODELING / "hit_model.opt_anyhit.joblib",
)
imp.to_csv(DATA / "production_opt_anyhit_feature_importance.csv", index=False)
with open(DATA / "production_opt_anyhit_metrics.json", "w") as f:
    json.dump({
        "best_iteration": int(model.best_iteration_),
        "val_logloss": float(val_logloss),
        "val_auc": float(val_auc),
        "val_base_rate": val_base,
        "n_features": len(FEATURE_COLS),
        "n_train_rows": int(fit_mask.sum()),
        "n_val_rows": int(val_mask.sum()),
        "v2_feature_ranks": v2_ranks.set_index("feature")["rank"].to_dict(),
    }, f, indent=2)

print(f"[save] -> modeling/hit_model.opt_anyhit.joblib")
print(f"[save] -> data/production_opt_anyhit_feature_importance.csv")
print(f"[save] -> data/production_opt_anyhit_metrics.json")
