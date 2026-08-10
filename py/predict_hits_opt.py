#!/usr/bin/env python3
"""
predict_hits_opt.py — inference for the Optuna-optimized any-hit
models. Single entry point that runs BOTH:

    1. LightGBM opt    (modeling/hit_model.opt_anyhit.joblib)
    2. Phase 3 opt     (modeling/phase3_opt_anyhit.keras)

The two models consume different feature sets (76 vs 78) and different
data preps (LGBM expects cat-encoded categoricals; Phase 3 uses the
three numeric pathways). We delegate to the existing per-model data
builders:

    * predict_hits_v2.build_features  → produces the LGBM-style slate
      (cat-encoded bat_side/starter_hand/day_night, lineup-protection,
      v2 context features, etc.). The opt LGBM was trained on the same
      data prep, so its feature_cols list (saved in the bundle) slices
      cleanly out of this slate.

    * predict_hits_phase3.build_slate_features → produces the P3-style
      slate (strings for categoricals, H2H, slate-relative xwOBA).

Each model writes its own CSV:

    data/hit_predictions_opt_anyhit.csv      (LGBM opt)
    data/hit_predictions_phase3_opt.csv      (Phase 3 opt)

These flow through the pipeline + dashboard + scoring just like the
production pools — wired via the run_pipeline.py post-predict chain
and the bts_dashboard.py POOL_ORDER constants.

Usage:
    python py/predict_hits_opt.py                 # real lineups
    python py/predict_hits_opt.py --expected      # synthesized morning lineups
    python py/predict_hits_opt.py --date YYYY-MM-DD
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELING = ROOT / "modeling"
sys.path.insert(0, str(ROOT / "py"))

# Borrow data prep + the LGBM-side helpers from predict_hits_v2.
from predict_hits_v2 import (
    build_features      as build_v2_slate,
    _predict_with_model as predict_lgbm,
    write_csv           as write_v2_csv,
    print_top10         as print_v2_top10,
    TODAY_PATH,
    TODAY_PATH_EXPECTED,
)
# Phase 3 data prep + stale-pitcher imputation.
from predict_hits_phase3 import (
    build_slate_features as build_p3_slate,
    HIST_ML_PATH         as P3_HIST_ML_PATH,
)
from feature_helpers import apply_stale_pitcher_imputation
from picks_enrichment import enrich_prediction_csv

# ── Opt artifacts ─────────────────────────────────────────────────────
LGBM_MODEL_PATH    = MODELING / "hit_model.opt_anyhit.joblib"
P3_MODEL_PATH      = MODELING / "phase3_opt_anyhit.keras"
P3_QUALIFIED_PATH  = DATA / "phase3_opt_anyhit_qualified.json"

LGBM_OUT_PATH = DATA / "hit_predictions_opt_anyhit.csv"
P3_OUT_PATH   = DATA / "hit_predictions_phase3_opt.csv"

ROSTER_PATH = DATA / "roster_master.json"


# ── LGBM opt branch ──────────────────────────────────────────────────
def run_lgbm_opt(target_date: pd.Timestamp, today_path: Path,
                 expected: bool = False) -> None:
    if not LGBM_MODEL_PATH.exists():
        print(f"  (skip lgbm-opt — {LGBM_MODEL_PATH.name} not built yet)")
        return
    print(f"[lgbm-opt] loading {LGBM_MODEL_PATH.name}")
    bundle = joblib.load(LGBM_MODEL_PATH)
    print(f"[lgbm-opt] building slate via predict_hits_v2.build_features")
    slate = build_v2_slate(target_date, bundle, today_path=today_path)
    pred = predict_lgbm(slate, bundle, is_classifier=True)
    mean_p, bts = write_v2_csv(slate, pred, LGBM_OUT_PATH, target_date)
    print(f"[lgbm-opt] saved → {LGBM_OUT_PATH.relative_to(ROOT)}  "
          f"(mean prob={mean_p:.3f}, {bts})")
    enrich_prediction_csv(
        LGBM_OUT_PATH, prob_col="hit_probability", target_date=target_date,
        expected=expected, model_label="LGBM-OPT", slate=slate,
    )
    print_v2_top10(slate, pred, target_date, mean_p, bts, label="LGBM-OPT (any-hit)")


# ── Phase 3 opt branch ───────────────────────────────────────────────
def run_phase3_opt(target_date: pd.Timestamp, today_path: Path,
                   expected: bool = False) -> None:
    if not P3_MODEL_PATH.exists():
        print(f"  (skip phase3-opt — {P3_MODEL_PATH.name} not built yet)")
        return
    if not P3_QUALIFIED_PATH.exists():
        print(f"  (skip phase3-opt — {P3_QUALIFIED_PATH.name} missing)")
        return
    print(f"[phase3-opt] loading {P3_MODEL_PATH.name} + sidecar")
    with open(P3_QUALIFIED_PATH) as f:
        qcfg = json.load(f)

    slate = build_p3_slate(target_date, qcfg, today_path=today_path)

    recency_cols = qcfg["recency_features"]
    pitcher_cols = qcfg["pitcher_features"]
    context_cols = qcfg["context_features"]
    medians = qcfg.get("imputer_medians", {})

    # Stale-pitcher neutralization across all three pathways (same
    # behavior as predict_hits_phase3).
    slate, stale_stats = apply_stale_pitcher_imputation(
        slate, target_date,
        list({*recency_cols, *pitcher_cols, *context_cols}),
        P3_HIST_ML_PATH,
        pitcher_rolling_path=DATA / "statcast_pitcher_rolling.parquet",
    )
    if stale_stats["n_stale_pitchers"]:
        print(f"[phase3-opt] stale: {stale_stats['n_stale_pitchers']} STALE/DL "
              f"starters → {stale_stats['n_rows_imputed']} rows imputed across "
              f"{len(stale_stats['cols_imputed'])} cols")

    missing = [c for c in recency_cols + pitcher_cols + context_cols
               if c not in slate.columns]
    if missing:
        raise SystemExit(f"[phase3-opt] missing features after merge: {missing}")

    def take(cols):
        X = slate[cols].copy()
        for c in cols:
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(medians.get(c, 0.0))
        return X.astype("float32").values

    X_recency = take(recency_cols)
    X_pitcher = take(pitcher_cols)
    X_context = take(context_cols)

    import keras
    model = keras.models.load_model(P3_MODEL_PATH)
    preds = model.predict({
        "recency":       X_recency,
        "pitcher_feats": X_pitcher,
        "context":       X_context,
    }, batch_size=4096, verbose=0).ravel()
    slate["pred"] = preds

    with open(ROSTER_PATH) as f:
        roster = json.load(f)
    def name(pid): return roster.get(str(pid), {}).get("name", f"?{pid}")
    def team(pid): return roster.get(str(pid), {}).get("team_name", "")
    slate["batter_name"]  = slate["batter_id"].map(name)
    slate["batter_team"]  = slate["batter_id"].map(team)
    slate["pitcher_name"] = slate["starter_id"].map(name)

    out_cols = [
        "game_date", "game_id", "batter_id", "starter_id", "pred",
        "batter_name", "pitcher_name", "batter_team",
    ]
    out = slate.sort_values("pred", ascending=False)[out_cols].reset_index(drop=True)
    out["rank"] = out.index + 1
    out["game_date"] = pd.to_datetime(out["game_date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(P3_OUT_PATH, index=False)
    print(f"[phase3-opt] saved → {P3_OUT_PATH.relative_to(ROOT)}  ({len(out)} rows)")
    enrich_prediction_csv(
        P3_OUT_PATH, prob_col="pred", target_date=target_date,
        expected=expected, model_label="P3-OPT", slate=slate,
    )

    print("\n" + "=" * 80)
    print(f"  PHASE 3 OPT top 10 (any-hit)  —  {target_date.date()}")
    print("=" * 80)
    print(f"  {'#':>2}  {'prob':>5}  {'Batter':<22} {'Team':<22} {'vs Pitcher':<22}")
    print("  " + "-" * 78)
    for _, r in out.head(10).iterrows():
        print(
            f"  {r['rank']:>2}  {r['pred']:>5.3f}  "
            f"{r['batter_name']:<22} {r['batter_team']:<22} {r['pitcher_name']:<22}"
        )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--date", default=None,
                   help="YYYY-MM-DD; default = max date in mlbStats_today.")
    p.add_argument("--expected", action="store_true",
                   help="Read mlbStats_today_expected.parquet (synthesized morning lineups).")
    args = p.parse_args()

    today_path = TODAY_PATH_EXPECTED if args.expected else TODAY_PATH
    today_meta = pd.read_parquet(today_path, columns=["game_date"])
    today_meta["game_date"] = pd.to_datetime(today_meta["game_date"])
    target_date = (pd.to_datetime(args.date) if args.date
                   else today_meta["game_date"].max())
    print(f"[opt] predicting for {target_date.date()}  "
          f"(source: {today_path.name})\n")

    run_lgbm_opt(target_date, today_path, expected=args.expected)
    print()
    run_phase3_opt(target_date, today_path, expected=args.expected)
    return 0


if __name__ == "__main__":
    sys.exit(main())
