"""
rebuild_embedding_v2_anyhit.py — v2 rebuild training, any-hit target.

Forked from rebuild_embedding_v1_anyhit.py. Adds the 7 v2 features
(Group A momentum ratios + Group B context). Same architecture
(embedding + numeric, sigmoid head, binary_crossentropy).

Total numeric features: 68 — the clean lineup ablation removes the 6
lineup-derived features (lineup, p_tto_decay_x_lineup, protection_ba,
protection_ops, surrounding_ba, b_walk_rate_50pa_x_protection_ba) from
the prior 74. Static 250-PA filter unchanged.

Saves:
    modeling/rebuild_embedding_v2_anyhit.keras
    data/rebuild_embedding_v2_anyhit_vocab.npz
    data/rebuild_embedding_v2_anyhit_qualified.json
    data/rebuild_embedding_v2_anyhit_metrics.json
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
from keras import layers, models, optimizers, callbacks, regularizers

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

# Batter 250 PA dropped (recency-only); pitcher 250 PA replaced with
# 150 PA. (QUALIFIED_MIN_CAREER_PA below is the static career-PA filter,
# unrelated to the rolling windows.)
BATTER_WINDOWS = [12, 50, 100]
PITCHER_WINDOWS = [50, 100, 150]
QUALIFIED_MIN_CAREER_PA = 250
# Rolling train cutoff = today, so training includes through yesterday's
# completed games (the filter is game_date < TRAIN_CUTOFF). The val window
# below auto-rolls to the most recent 8 game-dates of data. Env-overridable
# to pin a fixed cutoff for reproducing a specific run. Unset -> today.
TRAIN_CUTOFF = os.environ.get("BTS_TRAIN_CUTOFF") or pd.Timestamp.today().normalize().strftime("%Y-%m-%d")

_BASE_FEATURES = (
    [
        "bat_side", "starter_hand", "same_hand",
        "is_home", "series_game_number", "day_night", "is_day_game",
    ]
    + [f"b_{stat}_{N}pa" for N in BATTER_WINDOWS for stat in ("xwoba", "ev", "hit")]
    + [f"p_{stat}_{N}pa" for N in PITCHER_WINDOWS for stat in ("xwoba", "ev", "hit")]
)
# Same-window trend deltas (current N-window − the N PAs before it; see
# feature_helpers.compute_rolling_window_features) — one per (window, stat).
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
PUTAWAY_FEATURES = ["p_putaway_primary_50pa", "p_putaway_secondary_50pa"]
# v2 / Group B context — RETIRED. b_walk_rate_50pa (redundant with
# xwOBA), p_contact_rate_50pa (redundant with p_k + xwOBA), and
# team_ba_7d (near-zero gain) were removed from all 3 active models.
V2_CONTEXT_FEATURES: list[str] = []
V2_NEW_FEATURES = V2_CONTEXT_FEATURES
# LINEUP_PROTECTION_FEATURES retired — clean lineup ablation drops
# protection_ba / protection_ops / surrounding_ba and the
# b_walk_rate_50pa_x_protection_ba interaction.
PITCHER_XWOBA25_FEATURES = ["p_xwoba_25pa", "p_xwoba_25pa_delta"]
# TTO + zone discipline — see train_production_v2_anyhit.py.
# (p_tto_decay_x_lineup retired with the lineup ablation.)
TTO_FEATURES = [
    "p_ba_tto1_150pa", "p_ba_tto3_150pa", "p_tto_decay",
    "b_ba_tto1_50pa",  "b_ba_tto3_50pa",  "b_tto_improvement",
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
    _BASE_FEATURES + BATTER_DELTA_FEATURES + PITCHER_DELTA_FEATURES
    + INTERACTION_FEATURES + DISCIPLINE_FEATURES
    + BULLPEN_FEATURES + PITCHTYPE_FEATURES + PUTAWAY_FEATURES
    + V2_NEW_FEATURES
    + PITCHER_XWOBA25_FEATURES
    + TTO_FEATURES + ZONE_FEATURES + PLATOON_FEATURES
)
expected = (len(_BASE_FEATURES)
            + len(BATTER_DELTA_FEATURES) + len(PITCHER_DELTA_FEATURES)
            + len(INTERACTION_FEATURES)
            + len(DISCIPLINE_FEATURES) + len(BULLPEN_FEATURES)
            + len(PITCHTYPE_FEATURES) + len(PUTAWAY_FEATURES)
            + len(V2_NEW_FEATURES)
            + len(PITCHER_XWOBA25_FEATURES)
            + len(TTO_FEATURES) + len(ZONE_FEATURES) + len(PLATOON_FEATURES))
# 90 − rolling K-rate removal: 6 batter + 6 pitcher + 1 interaction = 77.
assert len(FEATURE_COLS) == expected == 77, (len(FEATURE_COLS), expected)


# ---------------------------------------------------------------------------
print("[load] mlbStats + statcast_raw + mlbStats_pitcherYTD")
ml = pd.read_parquet(DATA / "mlbStats.parquet")
sc = pd.read_parquet(DATA / "statcast_raw.parquet")
pyd = pd.read_parquet(DATA / "mlbStats_pitcherYTD.parquet")
ml["game_date"] = pd.to_datetime(ml["game_date"])
sc["game_date"] = pd.to_datetime(sc["game_date"])
if "game_date" in pyd.columns:
    pyd["game_date"] = pd.to_datetime(pyd["game_date"])

print("[filter] static 250 career-PA qualified set")
pa_rows_ml = ml.loc[~ml["event"].isin(NON_PA_EVENTS_ML)]
career_pa = pa_rows_ml.groupby("batter_id").size().rename("career_pa")
qualified_batters = set(career_pa[career_pa >= QUALIFIED_MIN_CAREER_PA].index)
print(f"[filter] {len(qualified_batters)}/{len(career_pa)} batters qualified")

print("[context] park_hits_factor from train-only PAs")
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

print("[features] p_z_contact_allowed_100pa")
p_z_snap = compute_p_z_contact_snapshot(sc)
print("[features] p_xwoba_25pa (rolling 25 PA xwOBA allowed)")
p_xwoba25_snap = compute_pitcher_xwoba_25pa(sc)
print("[features] Tier 1 / B — batter vs pitch-type splits")
bat_pt_snap = compute_batter_pitchtype_features(sc, window=100)
print("[features] Tier 1 / C — pitcher put-away")
pit_putaway_snap = compute_pitcher_putaway(sc, primary_window=250, putaway_window=50)
print("[features] Tier 1 / A — bullpen aggregates")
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
print("[target] got_hit_any per batter-game")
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
# is_day_game from raw day_night string, before cat-encoding overwrites it.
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
for col in ("bat_side", "starter_hand", "day_night"):
    agg[col] = agg[col].astype("category").cat.codes.astype("int16")
agg["batter_id"] = agg["batter_id"].astype("int64")
agg["starter_id"] = agg["starter_id"].astype("int64")
agg["park_hits_factor"] = agg["venue"].map(park_lookup)

# Opposing team_id for bullpen merge
pyd_starter = (
    pyd[["game_id", "pitcher_id", "pitcher_team_id"]]
    .rename(columns={"pitcher_id": "starter_id",
                     "pitcher_team_id": "opp_team_id"})
    .drop_duplicates(["game_id", "starter_id"], keep="last")
)
agg = agg.merge(pyd_starter, on=["game_id", "starter_id"], how="left")
agg["opp_team_id"] = pd.to_numeric(agg["opp_team_id"], errors="coerce").astype("Int64")

# Batter team_abbr for team_ba_7d merge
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

# Static 250-PA filter
n_before = len(agg)
agg = agg.loc[agg["batter_id"].isin(qualified_batters)].reset_index(drop=True)
print(f"[filter] batter-games: {n_before:,} -> {len(agg):,}")

agg = agg.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
agg = pd.merge_asof(agg, bat_feat.rename(columns={"batter": "batter_id"}),
                    on="game_date", by="batter_id",
                    direction="backward", allow_exact_matches=False)
agg = agg.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
agg = pd.merge_asof(agg, pit_feat.rename(columns={"pitcher": "starter_id"}),
                    on="game_date", by="starter_id",
                    direction="backward", allow_exact_matches=False)
agg = pd.merge_asof(agg, p_z_snap.rename(columns={"pitcher": "starter_id"}),
                    on="game_date", by="starter_id",
                    direction="backward", allow_exact_matches=False)
agg = pd.merge_asof(agg, p_xwoba25_snap.rename(columns={"pitcher_id": "starter_id"}),
                    on="game_date", by="starter_id",
                    direction="backward", allow_exact_matches=False)
agg = agg.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
agg = pd.merge_asof(agg, bat_pt_snap, on="game_date", by="batter_id",
                    direction="backward", allow_exact_matches=False)
agg = agg.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
agg = pd.merge_asof(agg, pit_putaway_snap.rename(columns={"pitcher_id": "starter_id"}),
                    on="game_date", by="starter_id",
                    direction="backward", allow_exact_matches=False)

# v2 / Group B (b_walk_rate_50pa / p_contact_rate_50pa / team_ba_7d)
# RETIRED — their merges are removed (no longer model features).

# Bullpen merge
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

# Interactions / platoon (momentum ratios removed — they depended on
# b_*_250pa which is no longer computed; p_k_150pa_x_same_hand RETIRED
# with the rolling K-rate features).
agg["p_xwoba_150pa_x_park"] = agg["p_xwoba_150pa"] * agg["park_hits_factor"]
agg["p_z_contact_100pa_x_same_hand"] = agg["p_z_contact_allowed_100pa"] * agg["same_hand"]

# TTO + zone interactions (p_tto_decay_x_lineup retired — lineup ablation)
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

# Lineup protection retired — the clean lineup ablation drops
# protection_ba / protection_ops / surrounding_ba and the
# b_walk_rate_50pa_x_protection_ba interaction.

agg["split"] = np.where(agg["game_date"] < TRAIN_CUTOFF, "train", "oos")
print(f"[split] train={(agg['split']=='train').sum():,}, "
      f"oos={(agg['split']=='oos').sum():,}")


# ---------------------------------------------------------------------------
train_df = agg[agg["split"] == "train"].copy().reset_index(drop=True)
test_df  = agg[agg["split"] == "oos"].copy().reset_index(drop=True)

train_batters = sorted(train_df["batter_id"].unique())
train_pitchers = sorted(train_df["starter_id"].unique())
batter_map = {bid: i + 1 for i, bid in enumerate(train_batters)}
pitcher_map = {pid: i + 1 for i, pid in enumerate(train_pitchers)}
N_BATTERS = len(batter_map) + 1
N_PITCHERS = len(pitcher_map) + 1
print(f"[encode] N_BATTERS={N_BATTERS}  N_PITCHERS={N_PITCHERS}")

def encode_b(s): return s.map(batter_map).fillna(0).astype("int64").values
def encode_p(s): return s.map(pitcher_map).fillna(0).astype("int64").values

train_b = encode_b(train_df["batter_id"])
train_p = encode_p(train_df["starter_id"])
test_b = encode_b(test_df["batter_id"])
test_p = encode_p(test_df["starter_id"])

imputer = SimpleImputer(strategy="median")
X_train_num = imputer.fit_transform(train_df[FEATURE_COLS]).astype("float32")
y_train = train_df["got_hit_any"].astype("float32").values
has_oos = len(test_df) > 0
if has_oos:
    X_test_num = imputer.transform(test_df[FEATURE_COLS]).astype("float32")
    y_test = test_df["got_hit_any"].astype("float32").values

unique_dates = np.sort(train_df["game_date"].unique())
val_dates = set(unique_dates[-8:].astype("datetime64[ns]"))
val_mask = train_df["game_date"].isin(val_dates).values
fit_mask = ~val_mask
print(f"[val] n_val={int(val_mask.sum())}, n_fit={int(fit_mask.sum())}")


def build_model():
    batter_input = layers.Input(shape=(1,), dtype="int64", name="batter_idx")
    pitcher_input = layers.Input(shape=(1,), dtype="int64", name="pitcher_idx")
    numeric_input = layers.Input(shape=(len(FEATURE_COLS),), dtype="float32", name="numeric")
    b_emb = layers.Flatten()(layers.Embedding(
        N_BATTERS, 8, embeddings_regularizer=regularizers.l2(0.01),
        name="batter_embedding"
    )(batter_input))
    p_emb = layers.Flatten()(layers.Embedding(
        N_PITCHERS, 8, embeddings_regularizer=regularizers.l2(0.01),
        name="pitcher_embedding"
    )(pitcher_input))
    x = layers.Concatenate()([b_emb, p_emb, numeric_input])
    x = layers.BatchNormalization()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    output = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(
        inputs=[batter_input, pitcher_input, numeric_input], outputs=output
    )
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["AUC"],
    )
    return model


keras.utils.set_random_seed(42)
np.random.seed(42)
model = build_model()
print(f"[model] params={model.count_params():,}")


print("[train] fitting embedding model (binary any-hit, v2)")
# patience=5 / epochs=60 — rebuild typically finds its best epoch in the
# first third (~15) and patience=10 wastes ~25s. Same empirical argument
# as train_phase3_opt: no improvement in 5 epochs → no improvement in 10.
es = callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
)
hist = model.fit(
    x={"batter_idx": train_b[fit_mask], "pitcher_idx": train_p[fit_mask],
       "numeric": X_train_num[fit_mask]},
    y=y_train[fit_mask],
    validation_data=(
        {"batter_idx": train_b[val_mask], "pitcher_idx": train_p[val_mask],
         "numeric": X_train_num[val_mask]},
        y_train[val_mask],
    ),
    batch_size=1024, epochs=60, callbacks=[es], verbose=2,
)

val_pred = model.predict(
    {"batter_idx": train_b[val_mask], "pitcher_idx": train_p[val_mask],
     "numeric": X_train_num[val_mask]},
    batch_size=4096, verbose=0,
).ravel()
val_logloss = log_loss(y_train[val_mask], val_pred)
val_auc = roc_auc_score(y_train[val_mask], val_pred)
val_base = float(y_train[val_mask].mean())
print(f"[val] log-loss={val_logloss:.4f}  AUC={val_auc:.4f}  base={val_base:.4f}")

# Cold-start mean prior on idx 0
for layer_name in ("batter_embedding", "pitcher_embedding"):
    layer = model.get_layer(layer_name)
    W = layer.get_weights()[0].copy()
    W[0] = W[1:].mean(axis=0)
    layer.set_weights([W])


oos_logloss = float("nan")
oos_auc = float("nan")
oos_base = float("nan")
topk = {}
if has_oos:
    preds = model.predict(
        {"batter_idx": test_b, "pitcher_idx": test_p, "numeric": X_test_num},
        batch_size=4096, verbose=0,
    ).ravel()
    test_df = test_df.copy()
    test_df["pred"] = preds
    oos_logloss = log_loss(y_test, preds)
    oos_auc = roc_auc_score(y_test, preds)
    oos_base = float(y_test.mean())
    print(f"\n[oos] log-loss={oos_logloss:.4f}  AUC={oos_auc:.4f}  base={oos_base:.4f}")
    for k in [1, 5, 10, 20]:
        rates = []
        for _, g in test_df.groupby("game_date"):
            if len(g) < k:
                continue
            rates.append(g.nlargest(k, "pred")["got_hit_any"].mean())
        rate = float(np.mean(rates))
        topk[k] = {"n_days": len(rates), "rate": rate, "lift": rate / oos_base}
        print(f"  top-{k}: rate={rate:.4f} lift={rate/oos_base:.3f}x")


model_path = MODELING / "rebuild_embedding_v2_anyhit.keras"
model.save(model_path)

np.savez(
    DATA / "rebuild_embedding_v2_anyhit_vocab.npz",
    batter_ids=np.array(list(batter_map.keys()), dtype=np.int64),
    batter_idx=np.array(list(batter_map.values()), dtype=np.int64),
    pitcher_ids=np.array(list(pitcher_map.keys()), dtype=np.int64),
    pitcher_idx=np.array(list(pitcher_map.values()), dtype=np.int64),
    numeric_features=np.array(FEATURE_COLS),
)

imputer_medians = {col: float(med) for col, med in zip(FEATURE_COLS, imputer.statistics_)}
with open(DATA / "rebuild_embedding_v2_anyhit_qualified.json", "w") as f:
    json.dump({
        "filter_type": "static_career_pa",
        "qualified_min_career_pa": QUALIFIED_MIN_CAREER_PA,
        "qualified_batters": sorted(int(b) for b in qualified_batters),
        "park_lookup": {str(v): float(f) for v, f in park_lookup.items()},
        "interaction_features": INTERACTION_FEATURES,
        "bullpen_features": BULLPEN_FEATURES,
        "pitchtype_features": PITCHTYPE_FEATURES,
        "putaway_features": PUTAWAY_FEATURES,
        "v2_context_features": V2_CONTEXT_FEATURES,
        "imputer_medians": imputer_medians,
    }, f, indent=2)

with open(DATA / "rebuild_embedding_v2_anyhit_metrics.json", "w") as f:
    json.dump({
        "experiment": "rebuild_embedding_v2_anyhit",
        "framework": "keras 3 / torch backend",
        "target": "got_hit_any (binary)",
        "loss": "binary_crossentropy",
        "n_batters_vocab": N_BATTERS,
        "n_pitchers_vocab": N_PITCHERS,
        "n_features_numeric": len(FEATURE_COLS),
        "epochs_run": int(len(hist.history["loss"])),
        "best_val_loss": float(min(hist.history["val_loss"])),
        "val_logloss": float(val_logloss),
        "val_auc": float(val_auc),
        "val_base_rate": val_base,
        "oos_logloss": float(oos_logloss),
        "oos_auc": float(oos_auc),
        "oos_base_rate": oos_base,
        "topk_daily": topk,
    }, f, indent=2)

print(f"\n[save] model    -> {model_path}")
print(f"[save] vocab    -> {DATA / 'rebuild_embedding_v2_anyhit_vocab.npz'}")
print(f"[save] qualified-> {DATA / 'rebuild_embedding_v2_anyhit_qualified.json'}")
print(f"[save] metrics  -> {DATA / 'rebuild_embedding_v2_anyhit_metrics.json'}")
