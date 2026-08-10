#!/usr/bin/env python3
"""
picks_enrichment.py — turn a model's raw prediction CSV into a complete
dashboard-column snapshot.

Each inference script writes a minimal CSV (ids + probability + names).
The dashboard then enriches those rows at display time (batter/pitcher
rolling stats, H2H, vs-team, PxQ classification, game time). This module
runs that SAME enrichment at inference time and rewrites the CSV in
dashboard column order, so the file on disk is a full, sortable snapshot
of everything the dashboard shows.

The enrichment columns come from reusing bts_dashboard's own helpers
(import is side-effect-free — no Dash server, no data load at import):
    - build_picks_rows  → ba_ytd, ops_ytd, l3_ba, b_xwoba_50, b_xwoba_d,
                          p_csw, p_25 (pitcher 25 PA xwOBA), p_xwoba_d,
                          h2h_ba, h2h_abs, vs_team_ba, hand_label, home_away
    - compute_slate_pxq → pxq tier (TGT/OPP/CAU/AVD) from the
                          25/50/100/250 PA trajectory classifier
    - fetch_game_times_mt → game_time (MT)
Platoon-split columns (b_ba_vs_opp_hand / b_ops_vs_opp_hand) are merged
from the caller's inference `slate`, which already carries them as model
features.

So the dashboard remains the single source of truth for HOW each column
is computed; this module just applies it eagerly and persists the result.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MLBSTATS_PATH = DATA / "mlbStats.parquet"
STATCAST_PATH = DATA / "statcast_raw.parquet"
sys.path.insert(0, str(ROOT / "py"))

# Dashboard enrichment engine + helpers (no module-level side effects).
from bts_dashboard import (
    build_picks_rows,
    fetch_game_times_mt,
)
from feature_helpers import (
    resolve_slate_cohort,
    pitcher_stale_status_map,
    latest_pitcher_xwoba,
    compute_slate_pxq,
)

# CSV column order — mirrors the dashboard Picks-tab left-to-right grid.
# `agree` (consensus) is intentionally omitted — it's a cross-model,
# filter-time value the dashboard computes live, not a per-model fact.
ENRICHED_COLUMN_ORDER = [
    "game_date", "game_time", "rank",
    "prob",
    "batter_id", "batter_name", "elite", "batter_team", "is_home", "hand",
    "b_pa_26",
    "ba_ytd", "b_l3_ba", "ops_ytd", "b_xwoba_50", "b_xwoba_delta",
    "b_ba_vs_opp_hand", "b_ops_vs_opp_hand",
    "pxq",
    "pitcher_id", "pitcher_name",
    "p_pa_26",
    "p_csw", "p_25", "p_xwoba_delta",
    "h2h_ba", "h2h_abs", "vs_team_ba",
]


def _compute_pxq_map(picks_rows: list[dict], target_date: pd.Timestamp,
                     expected: bool) -> tuple[dict[int, str | None],
                                              dict[int, str | None]]:
    """Per-starter PxQ tier + trajectory pattern. Mirrors
    bts_dashboard.main(): canonical cohort ∪ this model's starters,
    FRESH-only slate means, trajectory classification on the
    25/50/100/250 PA xwOBA windows, STALE / DL overlay.

    Returns (pxq_by_pid, pattern_by_pid). STALE/DL pitchers carry their
    recency status as the tag and a None pattern."""
    starters = {int(r["starter_id"]) for r in picks_rows if r.get("starter_id")}
    if not starters:
        return {}, {}
    cohort = resolve_slate_cohort(target_date) | starters

    stale_by_pid: dict[int, str] = {}
    if MLBSTATS_PATH.exists():
        ml_recency = pd.read_parquet(
            MLBSTATS_PATH,
            columns=["pitcher_id", "game_id", "game_date", "event",
                     "home_starter_id", "away_starter_id"],
        )
        stale_by_pid = pitcher_stale_status_map(ml_recency, cohort, target_date)

    if not STATCAST_PATH.exists():
        return {}, {}
    sc = pd.read_parquet(
        STATCAST_PATH,
        columns=["game_pk", "game_date", "at_bat_number", "pitcher",
                 "events", "woba_value", "woba_denom",
                 "estimated_woba_using_speedangle"],
    )
    # 25/50/100/150 PA windows — must include 150 (not the retired 250)
    # because compute_slate_pxq / classify_pitcher_trajectory now read
    # p_xwoba_150pa. Mismatch here is what caused the p_xwoba_150pa KeyError.
    pit_xwoba = latest_pitcher_xwoba(sc, windows=(25, 50, 100, 150))
    pxq_by_pid, pattern_by_pid, _ = compute_slate_pxq(
        pit_xwoba, cohort, stale_by_pid,
    )

    # STALE / DL overlay wins over the trajectory tag (matches dashboard).
    for pid, st in stale_by_pid.items():
        if st in ("STALE", "DL"):
            pxq_by_pid[pid] = st
            pattern_by_pid[pid] = None
    return pxq_by_pid, pattern_by_pid


def enrich_prediction_csv(
    csv_path: Path,
    *,
    prob_col: str,
    target_date: pd.Timestamp,
    expected: bool,
    model_label: str,
    slate: pd.DataFrame | None = None,
) -> None:
    """Read `csv_path`, enrich it with the full dashboard column set,
    and rewrite it in dashboard column order.

    Args:
        csv_path: the minimal CSV the inference script just wrote.
        prob_col: probability column in that CSV ("hit_probability" for
            the LGBM v2-style output, "pred" for the rebuild/phase3
            outputs). Preserved in the rewrite AND surfaced as "prob".
        target_date / expected: slate context (for game times + PxQ).
        model_label: pool short label (e.g. "LGBM-OPT") stamped on the
            build_picks_rows output.
        slate: the inference feature frame. If it carries
            b_ba_vs_opp_hand / b_ops_vs_opp_hand keyed by
            (batter_id, starter_id), those merge in; otherwise the
            platoon columns are emitted as NaN.
    """
    if not csv_path.exists():
        print(f"[enrich] {csv_path.name} missing — nothing to enrich")
        return
    preds = pd.read_csv(csv_path)
    if preds.empty:
        print(f"[enrich] {csv_path.name} empty — nothing to enrich")
        return

    # Adapt to build_picks_rows' expected shape: a `prob` column and a
    # `starter_id`. Keep the original frame intact for the final merge.
    adapted = preds.copy()
    if "starter_id" not in adapted.columns and "pitcher_id" in adapted.columns:
        adapted["starter_id"] = adapted["pitcher_id"]
    adapted = adapted.rename(columns={prob_col: "prob"})
    adapted["game_date"] = pd.to_datetime(adapted["game_date"], format="mixed")

    # Enrich via the dashboard's own engine (single source of truth).
    rows = build_picks_rows(
        adapted, adapted.iloc[:0].copy(), target_date, expected,
        target="any-hit", prod_short=model_label,
    )
    if not rows:
        print(f"[enrich] build_picks_rows produced no rows for {csv_path.name}")
        return

    # PxQ + game-time stamps (the dashboard does these in main()). The
    # persisted CSV keeps the bare tier in `pxq`; the live dashboard /
    # console recompute the trajectory arrow for display.
    pxq_by_pid, _pattern_by_pid = _compute_pxq_map(rows, target_date, expected)
    game_times = fetch_game_times_mt(target_date)
    for r in rows:
        sid = r.get("starter_id")
        r["pxq"] = pxq_by_pid.get(int(sid)) if sid is not None else None
        gid = r.get("game_id")
        r["game_time"] = game_times.get(int(gid), ("", None))[0] if gid is not None else ""

    enr = pd.DataFrame(rows)

    # Platoon splits from the inference slate (already resolved to the
    # hand faced today). Keyed by (batter_id, starter_id).
    if slate is not None and {"b_ba_vs_opp_hand", "b_ops_vs_opp_hand",
                              "batter_id", "starter_id"}.issubset(slate.columns):
        plat = (slate[["batter_id", "starter_id",
                       "b_ba_vs_opp_hand", "b_ops_vs_opp_hand"]]
                .drop_duplicates(["batter_id", "starter_id"]))
        plat["batter_id"]  = plat["batter_id"].astype("int64")
        plat["starter_id"] = plat["starter_id"].astype("int64")
        enr = enr.merge(plat, on=["batter_id", "starter_id"], how="left")
    else:
        enr["b_ba_vs_opp_hand"]  = np.nan
        enr["b_ops_vs_opp_hand"] = np.nan

    # Rename build_picks_rows fields → CSV column names. Drop the
    # full-name "batter_team" first so it doesn't collide with the
    # 3-letter "batter_team_abbr" we promote to "batter_team" (the
    # dashboard's Team column uses the abbreviation).
    if "batter_team" in enr.columns and "batter_team_abbr" in enr.columns:
        enr = enr.drop(columns=["batter_team"])
    enr = enr.rename(columns={
        "batter_team_abbr": "batter_team",
        "home_away":        "is_home",
        "hand_label":       "hand",
        "l3_ba":            "b_l3_ba",
        "b_xwoba_d":        "b_xwoba_delta",
        "p_xwoba_d":        "p_xwoba_delta",
        "starter_id":       "pitcher_id",
    })

    # build_picks_rows sorts within-pool by prob desc and assigns rank.
    # Carry that rank if the source CSV didn't already have one.
    if "rank" not in enr.columns:
        enr["rank"] = range(1, len(enr) + 1)
    # build_picks_rows row dicts don't carry game_date — every row is on
    # the same slate, so stamp it from target_date.
    enr["game_date"] = pd.to_datetime(target_date).strftime("%Y-%m-%d")

    # Assemble: dashboard-order enrichment columns first, then any of
    # the model's ORIGINAL columns we didn't already surface (so nothing
    # the inference script wrote is lost — e.g. raw_probability,
    # predicted_hit, bts_confidence on the LGBM CSV).
    enr_cols = [c for c in ENRICHED_COLUMN_ORDER if c in enr.columns]
    out = enr[enr_cols].copy()
    # Re-attach the model's native probability column name so the
    # dashboard loaders (_load_predictions expects "hit_probability",
    # _load_phase3_predictions expects "pred") still find it.
    if prob_col != "prob":
        out[prob_col] = out["prob"]
    # game_id is needed by downstream consumers (scoring joins on it).
    if "game_id" in enr.columns:
        out.insert(1, "game_id", enr["game_id"].values)

    out.to_csv(csv_path, index=False)
    print(f"[enrich] {csv_path.name}: {len(out)} rows × {len(out.columns)} cols "
          f"(dashboard snapshot)")
