#!/usr/bin/env python3
"""
predict_hits_rebuild_v2.py — daily inference for the v2 rebuild any-hit model.

Loads the any-hit classifier at modeling/rebuild_embedding_v2_anyhit.keras,
builds the feature frame, and writes predictions to
data/hit_predictions_rebuild_v2_anyhit.csv.

The companion starter-only model was retired (only the 3 any-hit models
run now), so this script produces a single CSV.

Usage:
    python py/predict_hits_rebuild_v2.py
    python py/predict_hits_rebuild_v2.py --date 2026-05-20
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELING = ROOT / "modeling"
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
    apply_stale_pitcher_imputation,
)
from picks_enrichment import enrich_prediction_csv

ANYHIT_MODEL_PATH  = MODELING / "rebuild_embedding_v2_anyhit.keras"
ANYHIT_VOCAB_PATH  = DATA / "rebuild_embedding_v2_anyhit_vocab.npz"
ANYHIT_QUAL_PATH   = DATA / "rebuild_embedding_v2_anyhit_qualified.json"

TODAY_PATH          = DATA / "mlbStats_today.parquet"
TODAY_PATH_EXPECTED = DATA / "mlbStats_today_expected.parquet"
HIST_ML_PATH        = DATA / "mlbStats.parquet"
STATCAST_PATH       = DATA / "statcast_raw.parquet"
PYD_PATH            = DATA / "mlbStats_pitcherYTD.parquet"
ROSTER_PATH         = DATA / "roster_master.json"
ANYHIT_OUT_PATH     = DATA / "hit_predictions_rebuild_v2_anyhit.csv"

# Batter 250 PA dropped to match the trimmed v2 training scripts;
# pitcher window is 150 PA for the pitcher-side features.
BATTER_WINDOWS = [12, 50, 100]
PITCHER_WINDOWS = [50, 100, 150]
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
QUALIFIED_MIN_CAREER_PA = 250


def rolling_features(pa_df, entity_col, windows, prefix):
    # Delegates to feature_helpers.compute_rolling_window_features,
    # which now also emits same-window {stat}_{N}pa_delta columns
    # alongside the absolute {stat}_{N}pa values.
    return compute_rolling_window_features(pa_df, entity_col, windows, prefix)


def _fastpath_from_shared(shared: pd.DataFrame,
                          target_date: pd.Timestamp) -> pd.DataFrame:
    """Apply rebuild-v2's script-specific post-processing to the shared
    slate frame so we can skip the entire snapshot+merge work. Mirrors
    EXACTLY what the full builder below does after its own snapshots:
    static 250-career-PA filter from the anyhit sidecar, CAT_MAPS
    encoding, park_hits_factor + park interaction. Any deviation here
    risks prediction drift — the caller catches exceptions and falls
    back to the full builder, so a schema/lookup mismatch can't silently
    feed bad inputs to the model."""
    today = shared.copy()

    # 250 career-PA filter (anyhit sidecar). Falls back to the implicit
    # "no filter" if the sidecar is missing — same fallback the full
    # builder uses (and the model's vocab won't have unseen ids anyway).
    park_lookup: dict = {}
    if ANYHIT_QUAL_PATH.exists():
        with open(ANYHIT_QUAL_PATH) as f:
            qcfg = json.load(f)
        qualified = set(int(b) for b in qcfg.get("qualified_batters", []))
        park_lookup = {v: float(f) for v, f in qcfg.get("park_lookup", {}).items()}
        n_before = len(today)
        today = today[today["batter_id"].isin(qualified)].reset_index(drop=True)
        print(f"[fast-path] qualified batters (>= 250 career PA): "
              f"{len(today):,}/{n_before}")

    # CAT_MAPS encoding (identical to the full builder).
    CAT_MAPS = {
        "bat_side":     {"L": 0, "R": 1, "S": 2},
        "starter_hand": {"L": 0, "R": 1},
        "day_night":    {"day": 0, "night": 1},
    }
    for col, m in CAT_MAPS.items():
        today[col] = today[col].astype(str).map(m).astype("Int16")

    # Park factor + park interaction (the only park-dependent piece; the
    # shared frame deliberately omits it because each script's park_lookup
    # differs).
    today["park_hits_factor"] = today["venue"].map(park_lookup).fillna(1.0)
    today["p_xwoba_150pa_x_park"] = today["p_xwoba_150pa"] * today["park_hits_factor"]
    return today


def build_slate_features(target_date: pd.Timestamp,
                         today_path: Path = TODAY_PATH) -> pd.DataFrame:
    """Build the any-hit feature frame. Filter applied: static 250
    career-PA from the anyhit sidecar.

    FAST-PATH: if data/_slate_features.parquet exists and was built for
    the same target_date + --expected mode, skip ALL the snapshot work
    and just apply this script's filter + cat-encoding + park interaction
    via _fastpath_from_shared. ANY failure falls through to the full
    builder so a stale/divergent cache can't silently feed inference."""
    # Detect shared cache + apply our post-process. Imported lazily so
    # this script still imports cleanly if build_slate_features.py is
    # absent (e.g. during a rollback).
    try:
        from build_slate_features import try_load_shared_slate
        is_expected = (today_path == TODAY_PATH_EXPECTED)
        shared = try_load_shared_slate(target_date, is_expected)
        if shared is not None:
            try:
                out = _fastpath_from_shared(shared, target_date)
                print(f"[fast-path] used _slate_features.parquet "
                      f"({len(out):,} rows) — skipped full snapshot build")
                return out
            except Exception as e:
                print(f"[fast-path] post-process failed ({e}); "
                      f"falling back to full build")
    except Exception:
        pass  # shared module absent → fall through silently

    print(f"[load] {today_path.name} + mlbStats + statcast_raw + pitcherYTD")
    today = pd.read_parquet(today_path)
    today["game_date"] = pd.to_datetime(today["game_date"])
    today = today[today["game_date"] == target_date].copy()
    if today.empty:
        raise SystemExit(f"No rows in {today_path.name} for {target_date.date()}")
    print(f"[slate] {len(today):,} batter-game rows on {target_date.date()}")

    ml = pd.read_parquet(HIST_ML_PATH)
    ml["game_date"] = pd.to_datetime(ml["game_date"])
    sc = pd.read_parquet(STATCAST_PATH)
    sc["game_date"] = pd.to_datetime(sc["game_date"])
    pyd = pd.read_parquet(PYD_PATH)
    if "game_date" in pyd.columns:
        pyd["game_date"] = pd.to_datetime(pyd["game_date"])

    pa_mask = sc["events"].notna() & sc["woba_denom"].notna()
    pa = sc.loc[pa_mask].drop_duplicates(subset=["game_pk", "at_bat_number"], keep="last").copy()
    pa["xwoba_pa"] = pa["estimated_woba_using_speedangle"].astype("float64").fillna(
        pa["woba_value"].astype("float64")
    )
    pa["is_k"] = pa["events"].isin(K_EVENTS_PA).astype("float64")
    pa["is_hit"] = pa["events"].isin(HIT_EVENTS_PA).astype("float64")
    pa["ev"] = pa["launch_speed"].astype("float64")

    bat_feat = rolling_features(pa, "batter", BATTER_WINDOWS, "b")
    pit_feat = rolling_features(pa, "pitcher", PITCHER_WINDOWS, "p")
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

    # Filter: static 250-PA from the anyhit sidecar (identical for both
    # v2 rebuild bundles).
    park_lookup = {}
    qualified: set[int] = set()
    if ANYHIT_QUAL_PATH.exists():
        with open(ANYHIT_QUAL_PATH) as f:
            qcfg = json.load(f)
        qualified = set(int(b) for b in qcfg.get("qualified_batters", []))
        park_lookup = {v: float(f) for v, f in qcfg.get("park_lookup", {}).items()}
    else:
        pa_rows = ml.loc[~ml["event"].isin(NON_PA_EVENTS_ML)]
        career_pa = pa_rows.groupby("batter_id").size().rename("career_pa")
        qualified = set(career_pa[career_pa >= QUALIFIED_MIN_CAREER_PA].index)
    n_before = len(today)
    today = today[today["batter_id"].isin(qualified)].reset_index(drop=True)
    print(f"[filter] qualified batters (>= {QUALIFIED_MIN_CAREER_PA} career PA): "
          f"{len(today):,}/{n_before}")

    today["starter_id"] = np.where(
        today["is_home"] == 1, today["away_starter_id"], today["home_starter_id"]
    ).astype("int64")
    today["batter_id"] = today["batter_id"].astype("int64")
    today["starter_hand"] = today["pitcher_hand"]
    today["same_hand"] = (today["bat_side"] == today["starter_hand"]).astype("int8")
    # is_day_game from raw day_night string BEFORE cat-code mapping
    # overwrites it. Matches the training-script derivation.
    today["is_day_game"] = (today["day_night"].astype(str) == "day").astype("int8")
    # Season needed for platoon-split merge before cat-encoding.
    today["season"] = today["game_date"].dt.year.astype(int)
    # Platoon splits — merged BEFORE cat-code mapping so opp_hand can
    # be resolved from the still-string bat_side / starter_hand.
    today = today.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
    today = pd.merge_asof(
        today, bat_platoon_snap, on="game_date",
        by=["batter_id", "season"],
        direction="backward", allow_exact_matches=False,
    )
    today = today.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
    today = pd.merge_asof(
        today, pit_platoon_snap.rename(columns={"pitcher_id": "starter_id"}),
        on="game_date", by=["starter_id", "season"],
        direction="backward", allow_exact_matches=False,
    )
    today["b_ba_vs_opp_hand"]  = np.where(
        today["starter_hand"].astype(str) == "L", today["b_ba_vs_lhp"],  today["b_ba_vs_rhp"])
    today["b_ops_vs_opp_hand"] = np.where(
        today["starter_hand"].astype(str) == "L", today["b_ops_vs_lhp"], today["b_ops_vs_rhp"])
    today["p_ba_vs_opp_hand"]  = np.where(
        today["bat_side"].astype(str) == "L",     today["p_ba_vs_lhb"],  today["p_ba_vs_rhb"])
    today["p_ops_vs_opp_hand"] = np.where(
        today["bat_side"].astype(str) == "L",     today["p_ops_vs_lhb"], today["p_ops_vs_rhb"])
    CAT_MAPS = {
        "bat_side":     {"L": 0, "R": 1, "S": 2},
        "starter_hand": {"L": 0, "R": 1},
        "day_night":    {"day": 0, "night": 1},
    }
    for col, m in CAT_MAPS.items():
        today[col] = today[col].astype(str).map(m).astype("Int16")

    pyd_starter = (
        pyd[["pitcher_id", "pitcher_team_id"]]
        .drop_duplicates("pitcher_id", keep="last")
        .rename(columns={"pitcher_id": "starter_id",
                         "pitcher_team_id": "opp_team_id"})
    )
    pyd_starter["starter_id"] = pyd_starter["starter_id"].astype("int64")
    pyd_starter["opp_team_id"] = pd.to_numeric(
        pyd_starter["opp_team_id"], errors="coerce"
    ).astype("Int64")
    today = today.merge(pyd_starter, on="starter_id", how="left")

    team_by_game = (
        sc[["game_pk", "home_team", "away_team"]]
        .drop_duplicates("game_pk")
        .rename(columns={"game_pk": "game_id"})
    )
    team_by_game["game_id"] = team_by_game["game_id"].astype("int64")
    today["game_id"] = today["game_id"].astype("int64")
    today = today.merge(team_by_game, on="game_id", how="left")
    today["batter_team_abbr"] = np.where(
        today["is_home"] == 1, today["home_team"], today["away_team"]
    )

    bat_feat["batter"] = bat_feat["batter"].astype("int64")
    pit_feat["pitcher"] = pit_feat["pitcher"].astype("int64")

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
    today = pd.merge_asof(today, p_xwoba25_snap.rename(columns={"pitcher_id": "starter_id"}),
                          on="game_date", by="starter_id",
                          direction="backward", allow_exact_matches=False)
    today = today.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
    today = pd.merge_asof(today, bat_pt_snap, on="game_date", by="batter_id",
                          direction="backward", allow_exact_matches=False)
    today = today.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
    today = pd.merge_asof(today, pit_putaway_snap.rename(columns={"pitcher_id": "starter_id"}),
                          on="game_date", by="starter_id",
                          direction="backward", allow_exact_matches=False)

    bullpen_snap = bullpen_snap.rename(columns={"pitcher_team_id": "opp_team_id"})
    bullpen_snap["opp_team_id"] = bullpen_snap["opp_team_id"].astype("Int64")
    today_with = today.dropna(subset=["opp_team_id"]).copy()
    today_no   = today[today["opp_team_id"].isna()].copy()
    if not today_with.empty:
        today_with = today_with.sort_values(["game_date", "opp_team_id"]).reset_index(drop=True)
        today_with = pd.merge_asof(
            today_with, bullpen_snap, on="game_date", by="opp_team_id",
            direction="backward", allow_exact_matches=False,
        )
    BULLPEN_FEATURES = ["p_bullpen_xwoba_50pa", "p_bullpen_hitrate_50pa", "p_bullpen_krate_50pa"]
    for col in BULLPEN_FEATURES:
        if col not in today_no.columns:
            today_no[col] = np.nan
    today = pd.concat([today_with, today_no], ignore_index=True)

    # v2 / Group B (b_walk_rate_50pa / p_contact_rate_50pa / team_ba_7d)
    # RETIRED — their merges are removed (no longer model features).

    # TTO + zone discipline merges
    today = today.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
    today = pd.merge_asof(
        today, p_tto_snap.rename(columns={"pitcher_id": "starter_id"}),
        on="game_date", by="starter_id",
        direction="backward", allow_exact_matches=False,
    )
    today = pd.merge_asof(
        today, p_zone_snap.rename(columns={"pitcher_id": "starter_id"}),
        on="game_date", by="starter_id",
        direction="backward", allow_exact_matches=False,
    )
    today = today.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
    today = pd.merge_asof(
        today, b_tto_snap, on="game_date", by="batter_id",
        direction="backward", allow_exact_matches=False,
    )
    today = pd.merge_asof(
        today, b_zone_snap, on="game_date", by="batter_id",
        direction="backward", allow_exact_matches=False,
    )

    today["park_hits_factor"] = today["venue"].map(park_lookup).fillna(1.0)
    # p_k_150pa_x_same_hand RETIRED with the rolling K-rate features.
    today["p_xwoba_150pa_x_park"] = today["p_xwoba_150pa"] * today["park_hits_factor"]
    today["p_z_contact_100pa_x_same_hand"] = (
        today["p_z_contact_allowed_100pa"] * today["same_hand"]
    )
    # Batter ratio features removed — b_*_250pa no longer computed.

    # TTO + zone interactions (p_tto_decay_x_lineup retired — lineup ablation)
    today["b_zone_swing_x_p_zone_rate"] = (
        today["b_zone_swing_rate_50pa"] * today["p_zone_rate_50pa"]
    )
    today["b_chase_x_p_chase_induced"] = (
        today["b_chase_rate_50pa"] * today["p_chase_induced_50pa"]
    )
    # Platoon-split interaction
    today["b_ba_vs_opp_x_p_ba_vs_opp"] = (
        today["b_ba_vs_opp_hand"] * today["p_ba_vs_opp_hand"]
    )

    # Lineup protection retired — the clean lineup ablation drops
    # protection_ba / protection_ops / surrounding_ba and the
    # b_walk_rate_50pa_x_protection_ba interaction.

    return today


def _predict_keras(model, slate, vocab_path, qual_path, feature_cols):
    """Encode batter/pitcher ids, impute numerics, run model. Returns
    a 1-D array of per-row predictions (sigmoid hit probability)."""
    vocab = np.load(vocab_path)
    batter_map = dict(zip(vocab["batter_ids"], vocab["batter_idx"]))
    pitcher_map = dict(zip(vocab["pitcher_ids"], vocab["pitcher_idx"]))
    b_idx = slate["batter_id"].map(batter_map).fillna(0).astype("int64").values
    p_idx = slate["starter_id"].map(pitcher_map).fillna(0).astype("int64").values
    with open(qual_path) as f:
        qcfg = json.load(f)
    medians = qcfg.get("imputer_medians", {})
    X = slate[feature_cols].copy()
    for col in feature_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(medians.get(col, 0.0))
    X = X.astype("float32").values
    return model.predict(
        {"batter_idx": b_idx, "pitcher_idx": p_idx, "numeric": X},
        batch_size=4096, verbose=0,
    ).ravel()


def write_csv(slate: pd.DataFrame, pred: np.ndarray, out_path: Path):
    df = slate.copy()
    df["pred"] = pred
    with open(ROSTER_PATH) as f:
        roster = json.load(f)
    def name(pid): return roster.get(str(pid), {}).get("name", f"?{pid}")
    def team(pid): return roster.get(str(pid), {}).get("team_name", "")
    df["batter_name"] = df["batter_id"].map(name)
    df["batter_team"] = df["batter_id"].map(team)
    df["pitcher_name"] = df["starter_id"].map(name)
    out_cols = [
        "game_date", "game_id", "batter_id", "starter_id", "pred",
        "batter_name", "pitcher_name", "batter_team",
    ]
    out = df.sort_values("pred", ascending=False)[out_cols].reset_index(drop=True)
    out["rank"] = out.index + 1
    out["game_date"] = out["game_date"].dt.strftime("%Y-%m-%d")
    out.to_csv(out_path, index=False)
    return out


def print_top10(df: pd.DataFrame, target_date, label):
    print(f"\n{'=' * 80}")
    print(f"  v2 REBUILD {label} top 10  —  {target_date.date()}")
    print(f"{'=' * 80}")
    print(f"  {'#':>2}  {'pred':>5}  {'Batter':<22} {'Team':<22} {'vs Pitcher':<22}")
    print("  " + "-" * 78)
    for _, r in df.head(10).iterrows():
        print(
            f"  {r['rank']:>2}  {r['pred']:>5.3f}  "
            f"{r['batter_name']:<22} {r['batter_team']:<22} {r['pitcher_name']:<22}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None)
    parser.add_argument("--expected", action="store_true")
    args = parser.parse_args()

    import keras

    today_path = TODAY_PATH_EXPECTED if args.expected else TODAY_PATH
    today_meta = pd.read_parquet(today_path, columns=["game_date"])
    today_meta["game_date"] = pd.to_datetime(today_meta["game_date"])
    target_date = pd.to_datetime(args.date) if args.date else today_meta["game_date"].max()
    print(f"[rebuild-v2] predicting for {target_date.date()}")

    if not ANYHIT_MODEL_PATH.exists():
        raise SystemExit(
            f"v2 rebuild any-hit artifact missing: {ANYHIT_MODEL_PATH.name}"
        )

    slate = build_slate_features(target_date, today_path=today_path)

    # Stale-pitcher impute over the any-hit numeric feature set so the
    # model never sees stale pitcher values.
    anyhit_features = list(np.load(ANYHIT_VOCAB_PATH)["numeric_features"])
    slate, stale_stats = apply_stale_pitcher_imputation(
        slate, target_date,
        anyhit_features,
        HIST_ML_PATH,
        pitcher_rolling_path=DATA / "statcast_pitcher_rolling.parquet",
    )
    if stale_stats["n_stale_pitchers"]:
        print(f"[stale] {stale_stats['n_stale_pitchers']} STALE/DL "
              f"starters → {stale_stats['n_rows_imputed']} rows "
              f"imputed across {len(stale_stats['cols_imputed'])} cols")

    print(f"[model] {ANYHIT_MODEL_PATH.name}")
    anyhit_model = keras.models.load_model(ANYHIT_MODEL_PATH)
    print(f"[predict] running v2 rebuild ANYHIT ({len(anyhit_features)} features)")
    anyhit_pred = _predict_keras(
        anyhit_model, slate, ANYHIT_VOCAB_PATH, ANYHIT_QUAL_PATH, anyhit_features,
    )
    anyhit_out = write_csv(slate, anyhit_pred, ANYHIT_OUT_PATH)
    print(f"[save] {ANYHIT_OUT_PATH}  ({len(anyhit_out)} rows)")
    # v2r_a is an ACTIVE pool — enrich its CSV with the full dashboard
    # column set.
    enrich_prediction_csv(
        ANYHIT_OUT_PATH, prob_col="pred", target_date=target_date,
        expected=args.expected, model_label="Rebuild", slate=slate,
    )
    print_top10(anyhit_out, target_date, "ANY-HIT")


if __name__ == "__main__":
    main()
