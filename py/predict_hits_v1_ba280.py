#!/usr/bin/env python3
"""
predict_hits_v1_ba280.py — daily inference for the v1 BA280 variant.

The BA280 model (modeling/hit_model.v1_anyhit_ba280.joblib) is the same
single-LightGBM v1 architecture and identical 77 features, but TRAINED only
on batter-games whose entering-game BA (avgYTD) was >= .280. Inference is
UNCHANGED from v1: it predicts the full BBE-qualified slate (no BA filter at
predict time) so the model's probabilities for every batter are comparable
to the other models — the BA filter applied to TRAINING only.

Runs ALONGSIDE the existing inference scripts; touches no other artifact.

Usage:
    python py/predict_hits_v1_ba280.py                   # predict today's slate
    python py/predict_hits_v1_ba280.py --date 2026-05-14
    python py/predict_hits_v1_ba280.py --train           # retrain then predict
    python py/predict_hits_v1_ba280.py --train-only

Outputs:
    data/hit_predictions_v1_ba280.csv
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELING = ROOT / "modeling"
sys.path.insert(0, str(ROOT / "py"))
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
    apply_stale_pitcher_imputation,
)
# RESTORED feature families v1 still needs (retired from feature_helpers).
from _v1_retired_features import (
    compute_pitcher_l3_ba,
    compute_lineup_protection,
)

MODEL_PATH = MODELING / "hit_model.v1_anyhit_ba280.joblib"
TRAIN_SCRIPT = MODELING / "train_production_v1_ba280.py"

TODAY_PATH = DATA / "mlbStats_today.parquet"
TODAY_PATH_EXPECTED = DATA / "mlbStats_today_expected.parquet"
HIST_ML_PATH = DATA / "mlbStats.parquet"
STATCAST_PATH = DATA / "statcast_raw.parquet"
PYD_PATH = DATA / "mlbStats_pitcherYTD.parquet"
ROSTER_PATH = DATA / "roster_master.json"
OUT_PATH = DATA / "hit_predictions_v1_ba280.csv"

BATTER_WINDOWS = [12, 50, 100, 250]
PITCHER_WINDOWS = [50, 100, 250]
HIT_EVENTS_PA = {"single", "double", "triple", "home_run"}
K_EVENTS_PA = {"strikeout", "strikeout_double_play"}

BTS_HIGH_MIN = 0.50
BTS_MOD_MIN = 0.40


def rolling_features(pa_df, entity_col, windows, prefix):
    pa_df = pa_df.sort_values([entity_col, "game_date", "at_bat_number"]).reset_index(drop=True)
    g = pa_df.groupby(entity_col, sort=False)
    out = pa_df[[entity_col, "game_date"]].copy()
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


def build_features(target_date: pd.Timestamp, bundle: dict,
                   today_path: Path = TODAY_PATH) -> pd.DataFrame:
    today = pd.read_parquet(today_path)
    today["game_date"] = pd.to_datetime(today["game_date"])
    today = today[today["game_date"] == target_date].copy()
    if today.empty:
        raise SystemExit(f"No rows in {today_path.name} for {target_date.date()}")
    print(f"[slate] {len(today)} batter-game rows on {target_date.date()}")

    ml = pd.read_parquet(HIST_ML_PATH)
    ml["game_date"] = pd.to_datetime(ml["game_date"])
    sc = pd.read_parquet(STATCAST_PATH)
    sc["game_date"] = pd.to_datetime(sc["game_date"])
    pyd = pd.read_parquet(PYD_PATH)
    if "game_date" in pyd.columns:
        pyd["game_date"] = pd.to_datetime(pyd["game_date"])

    pa_mask = sc["events"].notna() & sc["woba_denom"].notna()
    pa = sc.loc[pa_mask].drop_duplicates(subset=["game_pk", "at_bat_number"], keep="last").copy()
    pa["xwoba_pa"] = pa["estimated_woba_using_speedangle"].astype("float64")
    pa["xwoba_pa"] = pa["xwoba_pa"].fillna(pa["woba_value"].astype("float64"))
    pa["is_k"] = pa["events"].isin(K_EVENTS_PA).astype("float64")
    pa["is_hit"] = pa["events"].isin(HIT_EVENTS_PA).astype("float64")
    pa["ev"] = pa["launch_speed"].astype("float64")

    print("[features] PA-window snapshots")
    bat_feat = rolling_features(pa, "batter", BATTER_WINDOWS, "b")
    pit_feat = rolling_features(pa, "pitcher", PITCHER_WINDOWS, "p")
    bat_feat["batter"] = bat_feat["batter"].astype("int64")
    pit_feat["pitcher"] = pit_feat["pitcher"].astype("int64")
    p_z_snap = compute_p_z_contact_snapshot(sc)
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
    print("[features] Tier 1 / B — batter vs pitch-type (100 PA)")
    bat_pt_snap = compute_batter_pitchtype_features(sc, window=100)
    print("[features] Tier 1 / C — pitcher put-away (50 PA)")
    pit_putaway_snap = compute_pitcher_putaway(sc, primary_window=250, putaway_window=50)
    print("[features] Tier 1 / A — bullpen aggregates (50 PA, per opposing team)")
    bullpen_snap = compute_bullpen_aggregates(sc, ml, pyd, window=50)

    # Per-season BBE qualified filter from bundle
    if "qualified_batter_seasons" in bundle:
        season = int(target_date.year)
        qualified = set(bundle["qualified_batter_seasons"].get(season, []))
        n_before = len(today)
        today = today[today["batter_id"].isin(qualified)].reset_index(drop=True)
        print(f"[filter] qualified batters (BBE, {season}): "
              f"{len(today)}/{n_before}")
    else:
        qualified = set(bundle.get("qualified_batters", []))
        n_before = len(today)
        today = today[today["batter_id"].isin(qualified)].reset_index(drop=True)
        print(f"[filter] qualified batters (legacy PA): "
              f"{len(today)}/{n_before}")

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

    # Opposing team_id via the starter row in pitcherYTD — pick the latest
    # entry per (game_id, pitcher_id) so today's slate also resolves cleanly.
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

    today["park_hits_factor"] = today["venue"].map(bundle["park_lookup"])
    today["umpire_krate"] = today["plate_umpire_id"].astype("Int64").map(
        bundle["umpire_lookup"]
    )

    today = today.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
    today = pd.merge_asof(
        today, bat_feat.rename(columns={"batter": "batter_id"}),
        on="game_date", by="batter_id",
        direction="backward", allow_exact_matches=False,
    )
    today = today.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
    today = pd.merge_asof(
        today, pit_feat.rename(columns={"pitcher": "starter_id"}),
        on="game_date", by="starter_id",
        direction="backward", allow_exact_matches=False,
    )
    today = pd.merge_asof(
        today, p_z_snap.rename(columns={"pitcher": "starter_id"}),
        on="game_date", by="starter_id",
        direction="backward", allow_exact_matches=False,
    )
    today = pd.merge_asof(
        today, p_l3_snap.rename(columns={"pitcher_id": "starter_id"}),
        on="game_date", by="starter_id",
        direction="backward", allow_exact_matches=False,
    )
    today = today.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
    today = pd.merge_asof(
        today, bat_pt_snap, on="game_date", by="batter_id",
        direction="backward", allow_exact_matches=False,
    )
    today = today.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
    today = pd.merge_asof(
        today, pit_putaway_snap.rename(columns={"pitcher_id": "starter_id"}),
        on="game_date", by="starter_id",
        direction="backward", allow_exact_matches=False,
    )

    bullpen_snap = bullpen_snap.rename(columns={"pitcher_team_id": "opp_team_id"})
    bullpen_snap["opp_team_id"] = bullpen_snap["opp_team_id"].astype("Int64")
    today_with = today.dropna(subset=["opp_team_id"]).copy()
    today_no   = today[today["opp_team_id"].isna()].copy()
    BULLPEN_FEATURES = bundle.get("bullpen_features", [
        "p_bullpen_xwoba_50pa", "p_bullpen_hitrate_50pa", "p_bullpen_krate_50pa",
    ])
    if not today_with.empty:
        today_with = today_with.sort_values(["game_date", "opp_team_id"]).reset_index(drop=True)
        today_with = pd.merge_asof(
            today_with, bullpen_snap, on="game_date", by="opp_team_id",
            direction="backward", allow_exact_matches=False,
        )
    for col in BULLPEN_FEATURES:
        if col not in today_no.columns:
            today_no[col] = np.nan
    today = pd.concat([today_with, today_no], ignore_index=True)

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

    today["p_k_250pa_x_same_hand"] = today["p_k_250pa"] * today["same_hand"]
    today["p_xwoba_250pa_x_park"] = today["p_xwoba_250pa"] * today["park_hits_factor"]
    today["p_z_contact_100pa_x_same_hand"] = (
        today["p_z_contact_allowed_100pa"] * today["same_hand"]
    )

    # TTO + zone interactions
    today["p_tto_decay_x_lineup"] = (
        today["p_tto_decay"] * (today["lineup"] <= 3).astype("float64")
    )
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

    # Lineup protection — walk rate computed locally (v1 doesn't expose
    # b_walk_rate_50pa as a standalone feature).
    batter_ytd_df = pd.read_parquet(
        DATA / "mlbStats_batterYTD.parquet",
        columns=["batter_id", "game_id", "game_date", "avgYTD", "opsYTD"],
    )
    batter_ytd_df["game_date"] = pd.to_datetime(batter_ytd_df["game_date"])
    protection_df = compute_lineup_protection(
        today[["game_id", "game_date", "batter_id", "lineup"]],
        batter_ytd_df,
    )
    today = today.merge(protection_df, on=["game_id", "batter_id"], how="left")
    walk_snap = compute_batter_walk_rate(sc, window=50)
    today = today.sort_values(["game_date", "batter_id"]).reset_index(drop=True)
    today = pd.merge_asof(
        today, walk_snap, on="game_date", by="batter_id",
        direction="backward", allow_exact_matches=False,
    )
    today["b_walk_rate_50pa_x_protection_ba"] = (
        today["b_walk_rate_50pa"] * today["protection_ba"]
    )

    missing = [c for c in bundle["feature_cols"] if c not in today.columns]
    if missing:
        raise SystemExit(f"Missing features after merge: {missing}")
    return today


def predict_slate(target_date: pd.Timestamp, today_path: Path = TODAY_PATH):
    print(f"[load] {MODEL_PATH.name}")
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    medians = bundle["imputer_medians"]

    slate = build_features(target_date, bundle, today_path=today_path)

    slate, stale_stats = apply_stale_pitcher_imputation(
        slate, target_date, feature_cols, HIST_ML_PATH,
        pitcher_rolling_path=DATA / "statcast_pitcher_rolling.parquet",
    )
    if stale_stats["n_stale_pitchers"]:
        print(f"[stale] {stale_stats['n_stale_pitchers']} STALE/DL "
              f"starters → {stale_stats['n_rows_imputed']} rows "
              f"imputed across {len(stale_stats['cols_imputed'])} cols")

    X = slate[feature_cols].copy()
    for col in feature_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(medians[col])
    # LGBMClassifier — predict_proba positive class probability.
    pred = model.predict_proba(X.values, num_iteration=bundle.get("best_iteration"))[:, 1]

    slate["hit_probability"] = pred
    slate["raw_probability"] = pred
    slate_mean = float(slate["hit_probability"].mean())
    slate["predicted_hit"] = (slate["hit_probability"] > slate_mean).astype("int8")
    bts = "HIGH" if slate_mean >= BTS_HIGH_MIN else ("MOD" if slate_mean >= BTS_MOD_MIN else "LOW")
    slate["bts_confidence"] = bts
    slate["dc_conf"] = "DC"

    with open(ROSTER_PATH) as f:
        roster = json.load(f)
    def name(pid): return roster.get(str(pid), {}).get("name", f"?{pid}")
    def team(pid): return roster.get(str(pid), {}).get("team_name", "")
    slate["batter_name"] = slate["batter_id"].map(name)
    slate["batter_team"] = slate["batter_id"].map(team)
    slate["pitcher_name"] = slate["starter_id"].map(name)
    slate["pitcher_id"] = slate["starter_id"]

    return slate, slate_mean, bts


def print_top10(slate, target_date, slate_mean, bts):
    df = slate.sort_values("hit_probability", ascending=False).head(10).reset_index(drop=True)
    print(f"\n{'=' * 80}")
    print(f"  v1 BA280 top 10 (ANY-HIT) — {target_date.date()}  "
          f"(slate mean {slate_mean:.3f} → {bts})")
    print(f"{'=' * 80}")
    print(f"  {'#':>2}  {'prob':>5}  {'Batter':<22} {'Team':<22} {'vs Pitcher':<22}")
    print("  " + "-" * 78)
    for i, r in df.iterrows():
        print(
            f"  {i+1:>2}  {r['hit_probability']:>5.3f}  "
            f"{r['batter_name']:<22} {r['batter_team']:<22} {r['pitcher_name']:<22}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--expected", action="store_true")
    args = parser.parse_args()

    if args.train or args.train_only:
        print(f"[train] delegating to {TRAIN_SCRIPT.name}")
        result = subprocess.run([sys.executable, str(TRAIN_SCRIPT)], check=False)
        if result.returncode != 0:
            sys.exit(result.returncode)
        if args.train_only:
            return

    today_path = TODAY_PATH_EXPECTED if args.expected else TODAY_PATH
    today_meta = pd.read_parquet(today_path, columns=["game_date"])
    today_meta["game_date"] = pd.to_datetime(today_meta["game_date"])
    target = pd.to_datetime(args.date) if args.date else today_meta["game_date"].max()

    slate, slate_mean, bts = predict_slate(target, today_path=today_path)

    out_cols = [
        "game_date", "game_id", "batter_id", "pitcher_id",
        "hit_probability", "raw_probability", "predicted_hit",
        "batter_name", "pitcher_name", "batter_team",
        "bts_confidence", "dc_conf",
    ]
    out = slate[out_cols].sort_values("hit_probability", ascending=False).reset_index(drop=True)
    out["game_date"] = out["game_date"].dt.strftime("%Y-%m-%d")
    out.to_csv(OUT_PATH, index=False)
    print(f"\n[save] {OUT_PATH}  ({len(out)} rows)")
    print_top10(slate, target, slate_mean, bts)


if __name__ == "__main__":
    main()
