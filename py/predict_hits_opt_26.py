#!/usr/bin/env python3
"""
predict_hits_opt_26.py — inference for the 26-feature LGBM model
(hit_model.opt_26.joblib), the 4th active any-hit model.

Same pattern as the LGBM branch of predict_hits_opt.py: builds the slate
via predict_hits_v2.build_features (which honors the
_slate_features.parquet fast-path), slices the bundle's 26 feature_cols,
predicts, writes data/hit_predictions_opt_26.csv, and enriches it with the
same dashboard column set as the other models (model_label "LGBM-26").

Usage:
    python py/predict_hits_opt_26.py                 # real lineups
    python py/predict_hits_opt_26.py --expected      # synthesized morning lineups
    python py/predict_hits_opt_26.py --date YYYY-MM-DD
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELING = ROOT / "modeling"
sys.path.insert(0, str(ROOT / "py"))

# Reuse the v2 LGBM-side helpers (same data prep + prediction loop as
# predict_hits_opt.py's LGBM-OPT branch).
from predict_hits_v2 import (
    build_features      as build_v2_slate,
    _predict_with_model as predict_lgbm,
    write_csv           as write_v2_csv,
    print_top10         as print_v2_top10,
    TODAY_PATH,
    TODAY_PATH_EXPECTED,
)
from picks_enrichment import enrich_prediction_csv

MODEL_PATH = MODELING / "hit_model.opt_26.joblib"
OUT_PATH   = DATA / "hit_predictions_opt_26.csv"


def run_opt_26(target_date: pd.Timestamp, today_path: Path,
               expected: bool = False) -> None:
    if not MODEL_PATH.exists():
        print(f"  (skip lgbm-26 — {MODEL_PATH.name} not built yet)")
        return
    print(f"[lgbm-26] loading {MODEL_PATH.name}")
    bundle = joblib.load(MODEL_PATH)
    print(f"[lgbm-26] building slate via predict_hits_v2.build_features "
          f"({len(bundle['feature_cols'])} feats)")
    slate = build_v2_slate(target_date, bundle, today_path=today_path)
    pred = predict_lgbm(slate, bundle, is_classifier=True)
    mean_p, bts = write_v2_csv(slate, pred, OUT_PATH, target_date)
    print(f"[lgbm-26] saved → {OUT_PATH.relative_to(ROOT)}  "
          f"(mean prob={mean_p:.3f}, {bts})")
    enrich_prediction_csv(
        OUT_PATH, prob_col="hit_probability", target_date=target_date,
        expected=expected, model_label="LGBM-26", slate=slate,
    )
    print_v2_top10(slate, pred, target_date, mean_p, bts, label="LGBM-26 (any-hit)")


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
    print(f"[lgbm-26] predicting for {target_date.date()}  "
          f"(source: {today_path.name})\n")
    run_opt_26(target_date, today_path, expected=args.expected)
    return 0


if __name__ == "__main__":
    sys.exit(main())
