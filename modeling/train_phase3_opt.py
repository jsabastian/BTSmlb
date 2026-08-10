"""
train_phase3_opt.py — Optuna-optimized Phase 3 any-hit trainer.

Identical data prep + 84 features (27 recency + 37 pitcher + 20 context)
to train_phase3.py EXCEPT the 6 lineup-derived features are removed
(clean lineup ablation), same-window rolling deltas were added, the
v2/Group-B context features team_ba_7d + b_walk_rate_50pa were retired,
and the rolling K-rate features (b_k_*pa / p_k_*pa + deltas) and the
p_k_150pa_x_same_hand interaction were retired; the ONLY other difference
is the architecture +
training knobs, which come from the optimize_phase3.py study
(data/optuna_phase3_best.json — best trial #54, avg per-day top-5 hit
rate 0.9645 over 5-fold time-series CV).

  Optuna-optimized architecture
    recency_feats  → Dense(64) → BN → ReLU       (was 32)
    pitcher_feats  → Dense(16) → BN → ReLU       (was 32)
    context_feats  → Dense( 8) → BN → ReLU       (was 16)
    concat
      → Dense(32) → Dropout(0.4285)              (was 64 / 0.3)
      → Dense(16) → Dropout(0.2234)              (was 32 / 0.2)
      → Dense(1, sigmoid)
    optimizer: Adam(lr=0.000935)                 (was 1e-3)
    batch_size: 512                              (was 1024)
    use_batch_norm: True

The vanilla phase3_anyhit.keras artifact is untouched.

Saves:
    modeling/phase3_opt_anyhit.keras                       (NEW — does not overwrite)
    data/phase3_opt_anyhit_qualified.json                  (park, medians, feature lists)
    data/phase3_opt_anyhit_metrics.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, roc_auc_score

import keras
from keras import layers, models, optimizers, callbacks

ROOT = Path(__file__).resolve().parent.parent
# env-overridable for one-off experiments (filtered data + scratch output);
# normal runs (env unset) resolve to the real data/ and modeling/ dirs.
DATA = Path(os.environ.get("BTS_DATA_DIR") or (ROOT / "data"))
MODELING = Path(os.environ.get("BTS_MODELING_DIR") or (ROOT / "modeling"))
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
    load_h2h_career,
)

HIT_EVENTS_PA = {"single", "double", "triple", "home_run"}
K_EVENTS_PA = {"strikeout", "strikeout_double_play"}
HIT_EVENTS_ML = {"Single", "Double", "Triple", "Home Run"}
NON_PA_EVENTS_ML = {
    "Caught Stealing 2B", "Caught Stealing 3B", "Caught Stealing Home",
    "Pickoff 1B", "Pickoff 2B", "Pickoff 3B",
    "Pickoff Caught Stealing 2B", "Pickoff Caught Stealing 3B",
    "Pickoff Caught Stealing Home", "Pickoff Error 1B", "Pickoff Error 3B",
    "Runner Out", "Stolen Base 2B", "Stolen Base 3B",
    "Wild Pitch", "Balk", "Game Advisory",
}

BATTER_WINDOWS = [12, 20, 50, 150]   # Recency cascade. 50 PA = primary
                                     # weight; 150 PA replaces 100 PA for
                                     # a wider mid-term view that's still
                                     # less anchored than 250 PA.
PITCHER_WINDOWS = [50, 100, 150]
# Rolling train cutoff = today, so training includes through yesterday's
# completed games (the filter is game_date < TRAIN_CUTOFF). The inner val
# window below auto-rolls to the most recent 8 game-dates of data.
# Env-overridable to pin a fixed cutoff for reproducing a specific run.
TRAIN_CUTOFF = os.environ.get("BTS_TRAIN_CUTOFF") or pd.Timestamp.today().normalize().strftime("%Y-%m-%d")


# ── Feature lists for the three numeric pathways ─────────────────────
RECENCY_FEATURES = [
    f"b_{stat}_{N}pa"
    for N in BATTER_WINDOWS
    for stat in ("xwoba", "ev", "hit")
]
# 4 windows × 3 stats = 12 recency features (b_k retired)
# Same-window batter trend deltas (current N-window − the N PAs before
# it; see feature_helpers.compute_rolling_window_features). One per
# (window, stat) → 4 windows × 3 stats = 12. Goes in RECENCY alongside
# the absolute recency features.
BATTER_DELTA_FEATURES = [
    f"b_{stat}_{N}pa_delta"
    for N in BATTER_WINDOWS
    for stat in ("xwoba", "ev", "hit")
]
# Batter zone-discipline goes in RECENCY (per the spec). 3 features.
BATTER_ZONE_FEATURES = [
    "b_zone_swing_rate_50pa", "b_zone_contact_rate_50pa",
    "b_chase_rate_50pa",
]
RECENCY_FEATURES = RECENCY_FEATURES + BATTER_DELTA_FEATURES + BATTER_ZONE_FEATURES
# Total: 12 + 12 delta + 3 = 27 recency

PITCHER_WINDOW_FEATURES = [
    f"p_{stat}_{N}pa"
    for N in PITCHER_WINDOWS
    for stat in ("xwoba", "ev", "hit")
]
# 3 windows × 3 stats = 9 (p_k retired)
# Same-window pitcher trend deltas (one per (window, stat) → 9). Goes in
# PITCHER alongside the absolute pitcher window features.
PITCHER_DELTA_FEATURES = [
    f"p_{stat}_{N}pa_delta"
    for N in PITCHER_WINDOWS
    for stat in ("xwoba", "ev", "hit")
]
PITCHER_LANDSCAPE_FEATURES = [
    "p_xwoba_50_vs_slate",
    "p_xwoba_100_vs_slate",
    "p_xwoba_150_vs_slate",
]
PITCHER_DISCIPLINE_FEATURES = ["p_z_contact_allowed_100pa"]
# p_k_150pa_x_same_hand RETIRED with the rolling K-rate features.
PITCHER_INTERACTION_FEATURES = [
    "p_xwoba_150pa_x_park",
]
BULLPEN_FEATURES = [
    "p_bullpen_xwoba_50pa", "p_bullpen_hitrate_50pa", "p_bullpen_krate_50pa",
]
PUTAWAY_FEATURES = [
    "p_putaway_primary_50pa", "p_putaway_secondary_50pa",
]
PITCHER_XWOBA25_FEATURES = ["p_xwoba_25pa", "p_xwoba_25pa_delta"]
# Pitcher TTO + zone-attack go in PITCHER (per the spec). 5 features.
PITCHER_TTO_FEATURES = [
    "p_ba_tto1_150pa", "p_ba_tto3_150pa", "p_tto_decay",
]
PITCHER_ZONE_FEATURES = [
    "p_zone_rate_50pa", "p_chase_induced_50pa",
]
# Pitcher platoon splits (resolved vs opp_hand) → PITCHER pathway. 2 features.
PITCHER_PLATOON_FEATURES = [
    "p_ba_vs_opp_hand", "p_ops_vs_opp_hand",
]
PITCHER_FEATURES = (
    PITCHER_WINDOW_FEATURES + PITCHER_DELTA_FEATURES
    + PITCHER_DISCIPLINE_FEATURES
    + PITCHER_LANDSCAPE_FEATURES + BULLPEN_FEATURES
    + PITCHER_INTERACTION_FEATURES + PUTAWAY_FEATURES
    + PITCHER_XWOBA25_FEATURES
    + PITCHER_TTO_FEATURES + PITCHER_ZONE_FEATURES
    + PITCHER_PLATOON_FEATURES
)
# 9 window + 9 delta + 1 disc + 3 landscape + 3 bullpen + 1 interaction
# + 2 putaway + 2 (xwoba25 + delta) + 3 tto + 2 zone + 2 platoon = 37
# (was 44; −3 p_k window, −3 p_k delta, −1 p_k_150pa_x_same_hand)

PITCHTYPE_FEATURES = [
    "b_ba_vs_fastball_100pa",   "b_xwoba_vs_fastball_100pa",
    "b_ba_vs_breaking_100pa",   "b_xwoba_vs_breaking_100pa",
    "b_ba_vs_offspeed_100pa",   "b_xwoba_vs_offspeed_100pa",
]
H2H_FEATURES = ["h2h_ba", "h2h_abs"]
# LINEUP_PROTECTION_FEATURES retired — clean lineup ablation drops
# protection_ba / protection_ops / surrounding_ba and the
# b_walk_rate_50pa_x_protection_ba interaction.
# Batter-side TTO + cross-side interactions go in CONTEXT (per spec).
BATTER_TTO_FEATURES = [
    "b_ba_tto1_50pa", "b_ba_tto3_50pa", "b_tto_improvement",
]
# p_tto_decay_x_lineup retired with the lineup ablation.
TTO_ZONE_INTERACTIONS = [
    "b_zone_swing_x_p_zone_rate",
    "b_chase_x_p_chase_induced",
]
# Batter platoon splits + the platoon interaction → CONTEXT pathway.
# 2 batter splits + 1 interaction = 3 features.
BATTER_PLATOON_FEATURES = [
    "b_ba_vs_opp_hand", "b_ops_vs_opp_hand",
]
PLATOON_INTERACTIONS = ["b_ba_vs_opp_x_p_ba_vs_opp"]
CONTEXT_FEATURES = (
    # team_ba_7d + b_walk_rate_50pa RETIRED (redundant / near-zero gain).
    ["park_hits_factor", "same_hand",
     "is_home", "is_day_game"]
    + PITCHTYPE_FEATURES + H2H_FEATURES
    + BATTER_TTO_FEATURES + TTO_ZONE_INTERACTIONS
    + BATTER_PLATOON_FEATURES + PLATOON_INTERACTIONS
)
# 4 + 6 + 2 + 3 + 2 + 2 + 1 = 20 (was 22; team_ba_7d + b_walk_rate_50pa
# retired here. Earlier ablation dropped lineup + 4 protection +
# p_tto_decay_x_lineup to go 28 → 22.)

ALL_NUMERIC_FEATURES = RECENCY_FEATURES + PITCHER_FEATURES + CONTEXT_FEATURES
N_RECENCY = len(RECENCY_FEATURES)
N_PITCHER = len(PITCHER_FEATURES)
N_CONTEXT = len(CONTEXT_FEATURES)


# ─────────────────────────────────────────────────────────────────────
print("[load] mlbStats + statcast_raw + mlbStats_pitcherYTD")
ml = pd.read_parquet(DATA / "mlbStats.parquet")
sc = pd.read_parquet(DATA / "statcast_raw.parquet")
pyd = pd.read_parquet(DATA / "mlbStats_pitcherYTD.parquet")
ml["game_date"] = pd.to_datetime(ml["game_date"])
sc["game_date"] = pd.to_datetime(sc["game_date"])
if "game_date" in pyd.columns:
    pyd["game_date"] = pd.to_datetime(pyd["game_date"])


# Park factor from train-only PAs (regular season events).
print("[context] computing park_hits_factor from train-only PAs")
train_ml_pa = ml.loc[
    (ml["game_date"] < TRAIN_CUTOFF) & ~ml["event"].isin(NON_PA_EVENTS_ML)
].copy()
train_ml_pa["is_hit"] = train_ml_pa["event"].isin(HIT_EVENTS_ML).astype("int8")
league_hr = float(train_ml_pa["is_hit"].mean())
park_tab = train_ml_pa.groupby("venue").agg(
    hr=("is_hit", "mean"), n=("is_hit", "size")
).reset_index()
park_tab["pf"] = park_tab["hr"] / league_hr
park_lookup = dict(zip(
    park_tab.loc[park_tab["n"] >= 1000, "venue"],
    park_tab.loc[park_tab["n"] >= 1000, "pf"],
))
print(f"[context] {len(park_lookup)} venues with park factor")


# ── PA-level reduction and rolling windows ───────────────────────────
pa_mask = sc["events"].notna() & sc["woba_denom"].notna()
pa = sc.loc[pa_mask].drop_duplicates(subset=["game_pk", "at_bat_number"], keep="last").copy()
pa["xwoba_pa"] = pa["estimated_woba_using_speedangle"].astype("float64").fillna(
    pa["woba_value"].astype("float64")
)
pa["is_k"] = pa["events"].isin(K_EVENTS_PA).astype("float64")
pa["is_hit"] = pa["events"].isin(HIT_EVENTS_PA).astype("float64")
pa["ev"] = pa["launch_speed"].astype("float64")


def rolling_features(df, entity_col, windows, prefix):
    # Delegates to feature_helpers.compute_rolling_window_features,
    # which now also emits same-window {stat}_{N}pa_delta columns
    # alongside the absolute {stat}_{N}pa values.
    return compute_rolling_window_features(df, entity_col, windows, prefix)


print("[features] PA-window snapshots")
bat_feat = rolling_features(pa, "batter", BATTER_WINDOWS, "b")
pit_feat = rolling_features(pa, "pitcher", PITCHER_WINDOWS, "p")
bat_feat["batter"] = bat_feat["batter"].astype("int64")
pit_feat["pitcher"] = pit_feat["pitcher"].astype("int64")

print("[features] z-contact + pitch-type + put-away + bullpen + p_xwoba_25pa")
p_z_snap = compute_p_z_contact_snapshot(sc)
p_xwoba25_snap = compute_pitcher_xwoba_25pa(sc)
bat_pt_snap = compute_batter_pitchtype_features(sc, window=100)
pit_putaway_snap = compute_pitcher_putaway(sc, primary_window=250, putaway_window=50)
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


# ── Target frame ─────────────────────────────────────────────────────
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
).reset_index()
agg["got_hit_any"] = (agg["hits_any"] >= 1).astype("int8")
agg = agg.merge(starter_hand_lookup, on="starter_id", how="left")
agg["same_hand"] = (agg["bat_side"] == agg["starter_hand"]).astype("int8")
agg["batter_id"] = agg["batter_id"].astype("int64")
agg["starter_id"] = agg["starter_id"].astype("int64")
agg["park_hits_factor"] = agg["venue"].map(park_lookup)
agg["lineup"] = pd.to_numeric(agg["lineup"], errors="coerce")

# Opposing team_id (for the bullpen merge)
pyd_starter = (
    pyd[["game_id", "pitcher_id", "pitcher_team_id"]]
    .rename(columns={"pitcher_id": "starter_id",
                     "pitcher_team_id": "opp_team_id"})
    .drop_duplicates(["game_id", "starter_id"], keep="last")
)
agg = agg.merge(pyd_starter, on=["game_id", "starter_id"], how="left")
agg["opp_team_id"] = pd.to_numeric(agg["opp_team_id"], errors="coerce").astype("Int64")

# Batter team (for team_ba_7d merge) — derived per (game_pk) from
# statcast home/away + is_home. mlbStats game_id == statcast game_pk.
game_teams = (
    sc[["game_pk", "home_team", "away_team"]]
    .drop_duplicates("game_pk")
    .rename(columns={"game_pk": "game_id"})
)
agg = agg.merge(game_teams, on="game_id", how="left")
agg["batter_team_abbr"] = np.where(agg["is_home"] == 1, agg["home_team"], agg["away_team"])

# Asof merges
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

# Bullpen — merge by opp_team_id
bullpen_snap = bullpen_snap.rename(columns={"pitcher_team_id": "opp_team_id"})
bullpen_snap["opp_team_id"] = bullpen_snap["opp_team_id"].astype("Int64")
agg_with = agg.dropna(subset=["opp_team_id"]).copy()
agg_no = agg[agg["opp_team_id"].isna()].copy()
if not agg_with.empty:
    agg_with = agg_with.sort_values(["game_date", "opp_team_id"]).reset_index(drop=True)
    agg_with = pd.merge_asof(
        agg_with, bullpen_snap,
        on="game_date", by="opp_team_id",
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

# Interactions (p_k_150pa_x_same_hand RETIRED with the rolling K features)
agg["p_xwoba_150pa_x_park"] = agg["p_xwoba_150pa"] * agg["park_hits_factor"]

# TTO + zone interactions (CONTEXT pathway).
# p_tto_decay_x_lineup retired — clean lineup ablation.
agg["b_zone_swing_x_p_zone_rate"] = (
    agg["b_zone_swing_rate_50pa"] * agg["p_zone_rate_50pa"]
)
agg["b_chase_x_p_chase_induced"] = (
    agg["b_chase_rate_50pa"] * agg["p_chase_induced_50pa"]
)
# Platoon-split interaction is deferred — the platoon-split merges +
# opp_hand resolution happen further down (after H2H, lineup-protection,
# and the pitcher-landscape blocks) because they need strings for
# bat_side / starter_hand before the cat-encoding step. The interaction
# itself is computed AFTER that resolution.

# H2H career (computed once vs the train cutoff — leak-free since
# load_h2h_career uses strict <)
print("[features] H2H career")
h2h = load_h2h_career(pd.Timestamp(TRAIN_CUTOFF), DATA / "mlbStats.parquet")
h2h["h2h_ba"] = np.where(
    h2h["h2h_abs"] >= 3, h2h["h2h_hits"] / h2h["h2h_abs"].clip(lower=1), np.nan,
)
h2h = h2h.rename(columns={"pitcher_id": "starter_id"})
agg = agg.merge(
    h2h[["batter_id", "starter_id", "h2h_ba", "h2h_abs"]],
    on=["batter_id", "starter_id"], how="left",
)
# 10-AB minimum sample threshold. Cells with < 10 ABs (including
# batter-pitcher pairs with no H2H history at all) get both columns
# NaN'd; the SimpleImputer at training time fills them with the
# training-window median (≈ league-average H2H). Phase 3 specifically
# benefits from this — a dense NN learns spurious patterns from
# 1-3 AB pairs while LightGBM / embedding models tolerate the noise.
mask = ~(agg["h2h_abs"] >= 10)
agg.loc[mask, "h2h_ba"]  = np.nan
agg.loc[mask, "h2h_abs"] = np.nan

# Lineup protection retired — the clean lineup ablation drops
# protection_ba / protection_ops / surrounding_ba and the
# b_walk_rate_50pa_x_protection_ba interaction.

# Pitcher landscape (slate-relative xwOBA). Per game_date mean over the
# slate's starters; subtract for the relative position feature.
print("[features] pitcher landscape position (slate-relative xwOBA)")
for N in (50, 100, 150):
    col = f"p_xwoba_{N}pa"
    slate_means = agg.groupby("game_date")[col].transform("mean")
    agg[f"p_xwoba_{N}_vs_slate"] = agg[col] - slate_means

# is_day_game: clean 1/0 derived from the raw day_night string BEFORE
# cat-coding overwrites it. Source = MLB's day_night classification
# (no game-start-time column is persisted in mlbStats); functionally
# equivalent to "started in the afternoon" for the vast majority of games.
agg["is_day_game"] = (agg["day_night"] == "day").astype("int8")
# Season needed for platoon-split merge before cat-encoding.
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
# Platoon-split interaction (CONTEXT pathway) — MUST come AFTER the
# opp_hand resolution lines above; the two operands don't exist until
# the merge_asofs + np.where calls finish.
agg["b_ba_vs_opp_x_p_ba_vs_opp"] = (
    agg["b_ba_vs_opp_hand"] * agg["p_ba_vs_opp_hand"]
)

# Encode categoricals (kept as numeric inputs that flow through the
# context Dense path).
for col in ("bat_side", "starter_hand", "day_night"):
    agg[col] = agg[col].astype("category").cat.codes.astype("int16")


# ─────────────────────────────────────────────────────────────────────
# Sweep checkpoint — sweep_phase3_anyhit.py sets SWEEP_PREP_ONLY=1 (with
# SWEEP_PREP_PATH pointing at a temp pickle) to capture the fully-merged
# `agg` frame + the three pathway feature lists so the sweep loop can
# iterate without rebuilding data each step. No effect on normal runs.
import os as _os, pickle as _pkl
# opt trainer is NOT the sweep target — gate this off so a stray env var
# doesn't divert the run.
if _os.environ.get("SWEEP_PREP_ONLY") == "1" and False:
    _sweep_path = _os.environ["SWEEP_PREP_PATH"]
    with open(_sweep_path, "wb") as _f:
        _pkl.dump({
            "agg": agg,
            "RECENCY_FEATURES":  list(RECENCY_FEATURES),
            "PITCHER_FEATURES":  list(PITCHER_FEATURES),
            "CONTEXT_FEATURES":  list(CONTEXT_FEATURES),
            "ALL_NUMERIC_FEATURES": list(ALL_NUMERIC_FEATURES),
            "TRAIN_CUTOFF": TRAIN_CUTOFF,
        }, _f)
    print(f"[SWEEP_PREP_ONLY] dumped frame ({len(agg):,} rows × "
          f"{len(ALL_NUMERIC_FEATURES)} feats) → {_sweep_path}; exit before train")
    sys.exit(0)


# ── Train cutoff ─────────────────────────────────────────────────────
agg["split"] = np.where(agg["game_date"] < TRAIN_CUTOFF, "train", "oos")
print(f"[split] train={(agg['split']=='train').sum():,}, "
      f"oos={(agg['split']=='oos').sum():,}")
train_df = agg[agg["split"] == "train"].copy().reset_index(drop=True)
test_df = agg[agg["split"] == "oos"].copy().reset_index(drop=True)


# No vocab — Phase 3 is pure feature-based now. The model never sees
# batter_id / pitcher_id; identity-style learning is gone.


# ── Numeric input matrices (imputed + standardized via BatchNorm) ────
imputer = SimpleImputer(strategy="median")
X_train_all = imputer.fit_transform(train_df[ALL_NUMERIC_FEATURES]).astype("float32")
y_train = train_df["got_hit_any"].astype("float32").values

def split_pathways(X):
    a, b, c = N_RECENCY, N_RECENCY + N_PITCHER, N_RECENCY + N_PITCHER + N_CONTEXT
    return X[:, :a], X[:, a:b], X[:, b:c]

X_train_recency, X_train_pitcher, X_train_context = split_pathways(X_train_all)

has_oos = len(test_df) > 0
if has_oos:
    X_test_all = imputer.transform(test_df[ALL_NUMERIC_FEATURES]).astype("float32")
    X_test_recency, X_test_pitcher, X_test_context = split_pathways(X_test_all)
    y_test = test_df["got_hit_any"].astype("float32").values

# Inner val = last 8 game-dates in train
unique_dates = np.sort(train_df["game_date"].unique())
val_dates = set(unique_dates[-8:].astype("datetime64[ns]"))
val_mask = train_df["game_date"].isin(val_dates).values
fit_mask = ~val_mask
print(f"[val] n_val={int(val_mask.sum()):,}, n_fit={int(fit_mask.sum()):,} "
      f"(val window {pd.Timestamp(unique_dates[-8]).date()} -> "
      f"{pd.Timestamp(unique_dates[-1]).date()})")


# ── Model (Optuna trial #54 architecture) ────────────────────────────
# Hyperparameters from data/optuna_phase3_best.json. Per-pathway widths
# are 64/16/8 (was 32/32/16); merge densities 32/16 (was 64/32);
# dropouts 0.4285/0.2234; learning rate 0.000935; batch_size 512;
# use_batch_norm=True.
OPT_RECENCY_UNITS  = 64
OPT_PITCHER_UNITS  = 16
OPT_CONTEXT_UNITS  = 8
OPT_MERGE_1_UNITS  = 32
OPT_MERGE_2_UNITS  = 16
OPT_DROPOUT_1      = 0.42854326469383713
OPT_DROPOUT_2      = 0.22344375970496244
OPT_LEARNING_RATE  = 0.0009350652281385086
OPT_BATCH_SIZE     = 512
OPT_USE_BATCH_NORM = True


def build_model():
    """Three numeric pathways, no embeddings. Layer widths + training
    knobs come from the Optuna study; see top of file."""
    recency_in    = layers.Input(shape=(N_RECENCY,), dtype="float32", name="recency")
    pitcher_ft_in = layers.Input(shape=(N_PITCHER,), dtype="float32", name="pitcher_feats")
    context_in    = layers.Input(shape=(N_CONTEXT,), dtype="float32", name="context")

    def block(inp, units: int, name: str):
        x = layers.Dense(units, name=f"{name}_dense")(inp)
        if OPT_USE_BATCH_NORM:
            x = layers.BatchNormalization(name=f"{name}_bn")(x)
        x = layers.Activation("relu", name=f"{name}_relu")(x)
        return x

    recency_out = block(recency_in,    OPT_RECENCY_UNITS, "recency")
    pitcher_out = block(pitcher_ft_in, OPT_PITCHER_UNITS, "pitcher")
    context_out = block(context_in,    OPT_CONTEXT_UNITS, "context")

    merged = layers.Concatenate()([recency_out, pitcher_out, context_out])
    x = layers.Dense(OPT_MERGE_1_UNITS, activation="relu")(merged)
    x = layers.Dropout(OPT_DROPOUT_1)(x)
    x = layers.Dense(OPT_MERGE_2_UNITS, activation="relu")(x)
    x = layers.Dropout(OPT_DROPOUT_2)(x)
    out = layers.Dense(1, activation="sigmoid", name="p_any_hit")(x)

    model = models.Model(
        inputs=[recency_in, pitcher_ft_in, context_in],
        outputs=out,
    )
    model.compile(
        optimizer=optimizers.Adam(learning_rate=OPT_LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc")],
    )
    return model


# Seed env-overridable (P3_SEED) so a one-off experiment can measure
# run-to-run variance; normal runs use 42.
_P3_SEED = int(os.environ.get("P3_SEED", "42"))
keras.utils.set_random_seed(_P3_SEED)
np.random.seed(_P3_SEED)
model = build_model()
print(f"[model] params={model.count_params():,}")


# ── Train ────────────────────────────────────────────────────────────
def pack(recency, pitcher, context):
    return {
        "recency": recency, "pitcher_feats": pitcher, "context": context,
    }

# patience=5 / epochs=60 — Phase 3 typically finds its best epoch in the
# first third (~9), so a 5-epoch patience saves ~30s vs patience=10 with
# no observed loss in quality. Empirically: if val_loss hasn't improved
# in 5 epochs at this batch size + LR, it won't improve in 10.
es = callbacks.EarlyStopping(monitor="val_loss", patience=5,
                             restore_best_weights=True, verbose=1)
print("[train] fitting Phase 3 model")
hist = model.fit(
    x=pack(X_train_recency[fit_mask], X_train_pitcher[fit_mask],
           X_train_context[fit_mask]),
    y=y_train[fit_mask],
    validation_data=(
        pack(X_train_recency[val_mask], X_train_pitcher[val_mask],
             X_train_context[val_mask]),
        y_train[val_mask],
    ),
    batch_size=OPT_BATCH_SIZE, epochs=60, callbacks=[es], verbose=2,
)

# Inner-val metrics (post-restore)
val_pred = model.predict(
    pack(X_train_recency[val_mask], X_train_pitcher[val_mask],
         X_train_context[val_mask]),
    batch_size=4096, verbose=0,
).ravel()
val_logloss = float(log_loss(y_train[val_mask], val_pred))
val_auc = float(roc_auc_score(y_train[val_mask], val_pred))
val_base = float(y_train[val_mask].mean())
print(f"[val] log-loss={val_logloss:.4f}  AUC={val_auc:.4f}  base={val_base:.4f}")


# ── OOS evaluation ───────────────────────────────────────────────────
oos_logloss = float("nan")
oos_auc = float("nan")
oos_base = float("nan")
topk = {}
if has_oos:
    preds = model.predict(
        pack(X_test_recency, X_test_pitcher, X_test_context),
        batch_size=4096, verbose=0,
    ).ravel()
    tdf = test_df.copy()
    tdf["pred"] = preds
    oos_logloss = float(log_loss(y_test, preds))
    oos_auc = float(roc_auc_score(y_test, preds))
    oos_base = float(y_test.mean())
    print(f"\n[oos] log-loss={oos_logloss:.4f}  AUC={oos_auc:.4f}  base={oos_base:.4f}")
    for k in [1, 5, 10, 20]:
        rates = []
        for _, g in tdf.groupby("game_date"):
            if len(g) < k:
                continue
            rates.append(g.nlargest(k, "pred")["got_hit_any"].mean())
        rate = float(np.mean(rates))
        topk[k] = {"n_days": len(rates), "rate": rate,
                   "lift": rate / oos_base if oos_base else None}
        print(f"  top-{k}: rate={rate:.4f}  lift={rate/oos_base:.3f}x")


# ── Save ─────────────────────────────────────────────────────────────
model_path = MODELING / "phase3_opt_anyhit.keras"
model.save(model_path)

imputer_medians = {col: float(med) for col, med in zip(ALL_NUMERIC_FEATURES, imputer.statistics_)}
with open(DATA / "phase3_opt_anyhit_qualified.json", "w") as f:
    json.dump({
        "architecture": "phase3_opt_no_embeddings",
        "park_lookup": {str(v): float(p) for v, p in park_lookup.items()},
        "recency_features": RECENCY_FEATURES,
        "pitcher_features": PITCHER_FEATURES,
        "context_features": CONTEXT_FEATURES,
        "imputer_medians": imputer_medians,
        "optuna_best_trial": 54,
        "optuna_avg_top5_cv": 0.9645,
        "hyperparameters": {
            "recency_units":  OPT_RECENCY_UNITS,
            "pitcher_units":  OPT_PITCHER_UNITS,
            "context_units":  OPT_CONTEXT_UNITS,
            "merge_1_units":  OPT_MERGE_1_UNITS,
            "merge_2_units":  OPT_MERGE_2_UNITS,
            "dropout_1":      OPT_DROPOUT_1,
            "dropout_2":      OPT_DROPOUT_2,
            "learning_rate":  OPT_LEARNING_RATE,
            "batch_size":     OPT_BATCH_SIZE,
            "use_batch_norm": OPT_USE_BATCH_NORM,
        },
    }, f, indent=2)

with open(DATA / "phase3_opt_anyhit_metrics.json", "w") as f:
    json.dump({
        "experiment": "phase3_opt_no_embeddings_anyhit",
        "framework": "keras 3 / torch backend",
        "target": "got_hit_any (binary)",
        "loss": "binary_crossentropy",
        "architecture": "three numeric pathways, no batter/pitcher embeddings (Optuna-tuned widths/dropouts/lr)",
        "n_features_total": len(ALL_NUMERIC_FEATURES),
        "n_recency": N_RECENCY,
        "n_pitcher": N_PITCHER,
        "n_context": N_CONTEXT,
        "n_train_rows_total": int(len(train_df)),
        "epochs_run": int(len(hist.history["loss"])),
        "best_val_loss": float(min(hist.history["val_loss"])),
        "val_logloss": val_logloss,
        "val_auc": val_auc,
        "val_base_rate": val_base,
        "oos_logloss": oos_logloss,
        "oos_auc": oos_auc,
        "oos_base_rate": oos_base,
        "topk_daily": topk,
        "optuna_best_trial": 54,
        "optuna_avg_top5_cv": 0.9645,
    }, f, indent=2)

print(f"\n[save] model     -> {model_path}")
print(f"[save] qualified -> {DATA / 'phase3_opt_anyhit_qualified.json'}")
print(f"[save] metrics   -> {DATA / 'phase3_anyhit_metrics.json'}")
