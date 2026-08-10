"""
_v1_retired_features.py — RESTORED implementations of two feature families
that were retired from py/feature_helpers.py but are still part of Production
v1's 77-feature set, and therefore required to (re)train / run the v1 BA280
variant (train_production_v1_ba280.py, predict_hits_v1_ba280.py).

Both are reproduced VERBATIM from the reference implementations preserved in
py/feature_helpers.py:
  - compute_pitcher_l3_ba   — retired 2026-05 (replaced by p_xwoba_25pa for the
                              active models); produces p_l3_ba (v1 feature #57).
  - compute_lineup_protection — retired in the "clean lineup ablation"; produces
                              protection_ba / protection_ops / surrounding_ba and
                              feeds the b_walk_rate_50pa_x_protection_ba interaction.

They are isolated in this module (rather than restored inside feature_helpers)
so the shared feature_helpers.py — imported by the 4 active models and the
dashboard — stays byte-for-byte untouched. Only the two BA280 scripts import
from here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from feature_helpers import AB_EVENTS_ML, HIT_EVENTS_ML


def compute_pitcher_l3_ba(ml: pd.DataFrame) -> pd.DataFrame:
    """Per-(pitcher_id, game_date) BA-allowed over the pitcher's last 3
    STARTER appearances ending on/before that game_date.

    Only PAs where the pitcher was the game's starter (per
    home_starter_id / away_starter_id) feed the rolling window — reliever
    cameos never enter. Each snapshot row at date D reflects the L3
    INCLUDING that day's start; callers merge_asof with
    allow_exact_matches=False so a starter's current game can't appear in
    its own feature. Returns [pitcher_id, game_date, p_l3_ba]; NaN where
    the pitcher had < 1 AB across the L3 window.
    """
    cols = [
        "pitcher_id", "game_id", "game_date", "event",
        "home_starter_id", "away_starter_id",
    ]
    sub = ml.loc[ml["event"].isin(AB_EVENTS_ML), cols].copy()
    sub["is_starter"] = (
        (sub["pitcher_id"] == sub["home_starter_id"])
        | (sub["pitcher_id"] == sub["away_starter_id"])
    )
    sub = sub.loc[sub["is_starter"]].copy()
    sub["game_date"] = pd.to_datetime(sub["game_date"])
    sub["is_ab"]  = sub["event"].isin(AB_EVENTS_ML).astype("int16")
    sub["is_hit"] = sub["event"].isin(HIT_EVENTS_ML).astype("int16")

    bg = sub.groupby(
        ["pitcher_id", "game_id", "game_date"], as_index=False,
    ).agg(abs_g=("is_ab", "sum"), hits_g=("is_hit", "sum"))
    bg = bg.sort_values(["pitcher_id", "game_date"]).reset_index(drop=True)

    g = bg.groupby("pitcher_id", sort=False)
    bg["abs_l3"]  = g["abs_g"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    bg["hits_l3"] = g["hits_g"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    bg["p_l3_ba"] = np.where(
        bg["abs_l3"] > 0, bg["hits_l3"] / bg["abs_l3"], np.nan,
    )
    out = bg[["pitcher_id", "game_date", "p_l3_ba"]].copy()
    out["pitcher_id"] = out["pitcher_id"].astype("int64")
    return out.sort_values(["game_date", "pitcher_id"]).reset_index(drop=True)


def compute_lineup_protection(
    slate: pd.DataFrame,
    batter_ytd: pd.DataFrame,
) -> pd.DataFrame:
    """Per-(game_id, batter_id) lineup protection features.

    slate      : [game_id, game_date, batter_id, lineup] (1..9 batting slot).
    batter_ytd : [batter_id, game_date, avgYTD, opsYTD] time series; a
                 backward asof merge per protection/before batter keeps the
                 current game out (no leak).

    Returns [game_id, batter_id, protection_ba, protection_ops,
    surrounding_ba]. NaN where the on-deck / flanking slot had no YTD entry
    strictly before the game. Caller multiplies protection_ba *
    b_walk_rate_50pa for the pitched-around interaction.
    """
    slate = slate[["game_id", "game_date", "batter_id", "lineup"]].copy()
    slate["game_date"] = pd.to_datetime(slate["game_date"])
    slate["lineup"] = pd.to_numeric(slate["lineup"], errors="coerce")
    slate = slate.dropna(subset=["lineup", "game_id", "batter_id"]).copy()
    slate["lineup"] = slate["lineup"].astype(int)
    slate = slate[(slate["lineup"] >= 1) & (slate["lineup"] <= 9)]
    slate["game_id"] = slate["game_id"].astype("int64")
    slate["batter_id"] = slate["batter_id"].astype("int64")
    slate = slate.drop_duplicates(["game_id", "batter_id"]).reset_index(drop=True)

    # Wrap-around neighbour slot indices
    slate["next_slot"] = (slate["lineup"] % 9) + 1          # 1→2, …, 8→9, 9→1
    slate["prev_slot"] = ((slate["lineup"] - 2) % 9) + 1    # 1→9, 2→1, …, 9→8

    # Per-game slot → batter_id lookup
    slot_lookup = (
        slate[["game_id", "lineup", "batter_id"]]
        .drop_duplicates(["game_id", "lineup"], keep="last")
        .rename(columns={"batter_id": "slot_batter_id"})
    )

    with_neighbors = (
        slate.merge(
            slot_lookup.rename(columns={
                "lineup": "next_slot",
                "slot_batter_id": "protection_batter_id",
            }),
            on=["game_id", "next_slot"], how="left",
        )
        .merge(
            slot_lookup.rename(columns={
                "lineup": "prev_slot",
                "slot_batter_id": "before_batter_id",
            }),
            on=["game_id", "prev_slot"], how="left",
        )
    )

    ytd = batter_ytd[["batter_id", "game_date", "avgYTD", "opsYTD"]].copy()
    ytd["game_date"] = pd.to_datetime(ytd["game_date"])
    ytd["batter_id"] = ytd["batter_id"].astype("int64")
    ytd = (
        ytd.dropna(subset=["batter_id", "game_date"])
        .sort_values(["batter_id", "game_date"])
        .reset_index(drop=True)
    )

    def _asof(key_col: str, ba_out: str, ops_out: str | None) -> pd.DataFrame:
        sub = (
            with_neighbors.dropna(subset=[key_col])
            [["game_id", "batter_id", "game_date", key_col]]
            .copy()
        )
        sub[key_col] = sub[key_col].astype("int64")
        # merge_asof requires the `on` column globally monotonic on the left
        # and within-group monotonic on the right.
        sub = sub.sort_values(["game_date", key_col]).reset_index(drop=True)
        # Sort the right side by game_date ALONE (stable) so the global
        # monotonic check passes while per-batter chronology is preserved.
        rhs = (
            ytd.rename(columns={
                "batter_id": key_col,
                "avgYTD": ba_out,
                "opsYTD": "_ytd_ops_tmp",
            })
            .sort_values("game_date", kind="mergesort")
            .reset_index(drop=True)
        )
        merged = pd.merge_asof(
            sub, rhs,
            on="game_date", by=key_col,
            direction="backward", allow_exact_matches=False,
        )
        out_cols = ["game_id", "batter_id", ba_out]
        if ops_out is not None:
            merged = merged.rename(columns={"_ytd_ops_tmp": ops_out})
            out_cols.append(ops_out)
        else:
            merged = merged.drop(columns=["_ytd_ops_tmp"])
        return merged[out_cols]

    prot = _asof("protection_batter_id", "protection_ba", "protection_ops")
    bef  = _asof("before_batter_id",     "before_ba",     None)

    out = (
        with_neighbors[["game_id", "batter_id"]]
        .drop_duplicates(["game_id", "batter_id"])
        .merge(prot, on=["game_id", "batter_id"], how="left")
        .merge(bef,  on=["game_id", "batter_id"], how="left")
    )
    out["surrounding_ba"] = (out["protection_ba"] + out["before_ba"]) / 2.0
    return out[[
        "game_id", "batter_id",
        "protection_ba", "protection_ops", "surrounding_ba",
    ]].reset_index(drop=True)
