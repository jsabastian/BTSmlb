#!/usr/bin/env python3
"""
bts_dashboard.py — single Dash app combining the BTS heatmap (Picks tab)
and the H2H context scanner (H2H Context tab).

Replaces the prior pair of standalone scripts:
    py/bts_heatmap.py  (Plotly Table HTML)
    py/h2h_context.py  (Dash AG Grid + Plotly fallback)

Both views share data sources (predictions CSVs, mlbStats.parquet,
statcast_raw.parquet, mlbStats_predict.parquet, roster_master.json) and
load_h2h_career() now lives in py/feature_helpers.py.

Usage:
    python py/bts_dashboard.py                # regular slate, serves on http://localhost:8000
    python py/bts_dashboard.py --expected     # expected slate, serves on http://localhost:8001
    python py/bts_dashboard.py --no-serve     # write static HTML fallback only
    python py/bts_dashboard.py --port 9000    # override the default port

The regular and --expected slates default to ports 8000 and 8001 respectively,
so both dashboards can be open at the same time.

Outputs:
    data/bts_heatmap.html        (static Picks fallback)
    data/h2h_context.html        (static H2H fallback)
    (with --expected the *_expected.html variants are written instead)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go

MT = ZoneInfo("America/Denver")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
sys.path.insert(0, str(PROJECT_ROOT / "py"))
from feature_helpers import (
    load_h2h_career,
    pxq_trajectory_label,
    compute_season_pa_totals,
    compute_elite_xwoba_pool,
    AB_EVENTS_ML, HIT_EVENTS_ML, K_EVENTS_ML,
)

PROD_PREDS_CSV    = DATA_DIR / "hit_predictions.csv"
REBUILD_PREDS_CSV = DATA_DIR / "hit_predictions_rebuild.csv"
# v1 (any-hit) parallel prediction CSVs. Loaded only when present so the
# dashboard keeps working before v1 training has been run.
V1_PROD_PREDS_CSV    = DATA_DIR / "hit_predictions_v1.csv"
V1_REBUILD_PREDS_CSV = DATA_DIR / "hit_predictions_rebuild_v1.csv"
# v2 — four CSVs total (starter + any-hit, prod + rebuild).
V2_STARTER_PROD_CSV  = DATA_DIR / "hit_predictions_v2_starter.csv"
V2_STARTER_REB_CSV   = DATA_DIR / "hit_predictions_rebuild_v2_starter.csv"
V2_ANYHIT_PROD_CSV   = DATA_DIR / "hit_predictions_v2_anyhit.csv"
V2_ANYHIT_REB_CSV    = DATA_DIR / "hit_predictions_rebuild_v2_anyhit.csv"
# Phase 3 — single CSV (no prod/rebuild pair) targeting any-hit.
PHASE3_PREDS_CSV     = DATA_DIR / "hit_predictions_phase3.csv"
# Optuna-optimized any-hit models — each emits a single CSV. LGBM-opt
# uses the v2-style CSV shape (hit_probability column); P3-opt uses
# the phase3-style shape (pred column).
LGBM_OPT_PREDS_CSV   = DATA_DIR / "hit_predictions_opt_anyhit.csv"
PHASE3_OPT_PREDS_CSV = DATA_DIR / "hit_predictions_phase3_opt.csv"
OPT_26_PREDS_CSV     = DATA_DIR / "hit_predictions_opt_26.csv"
MLBSTATS_PATH     = DATA_DIR / "mlbStats.parquet"
STATCAST_PATH     = DATA_DIR / "statcast_raw.parquet"
PREDICT_PATH      = DATA_DIR / "mlbStats_predict.parquet"
PREDICT_EXPECTED  = DATA_DIR / "mlbStats_predict_expected.parquet"
PITCHER_YTD       = DATA_DIR / "mlbStats_pitcherYTD.parquet"
BATTER_YTD        = DATA_DIR / "mlbStats_batterYTD.parquet"
SCHEDULE_TODAY    = DATA_DIR / "schedule_today.parquet"
ROSTER_JSON       = DATA_DIR / "roster_master.json"
HEATMAP_OUT       = DATA_DIR / "bts_heatmap.html"
HEATMAP_OUT_EXP   = DATA_DIR / "bts_heatmap_expected.html"
H2H_OUT           = DATA_DIR / "h2h_context.html"
H2H_OUT_EXP       = DATA_DIR / "h2h_context_expected.html"

# Flag thresholds for H2H view
FAVORABLE_BA_MIN   = 0.280
AVOID_BA_MAX       = 0.150
FLAG_MIN_ABS       = 5
BA_DISPLAY_MIN_ABS = 3
MODEL_TOP_N        = 20

CSW_DESCRIPTIONS = {"called_strike", "swinging_strike", "swinging_strike_blocked"}

TEAM_ABBREV = {
    "Arizona Diamondbacks": "ARI", "Atlanta Braves": "ATL",
    "Baltimore Orioles": "BAL", "Boston Red Sox": "BOS",
    "Chicago Cubs": "CHC", "Chicago White Sox": "CWS",
    "Cincinnati Reds": "CIN", "Cleveland Guardians": "CLE",
    "Colorado Rockies": "COL", "Detroit Tigers": "DET",
    "Houston Astros": "HOU", "Kansas City Royals": "KC",
    "Los Angeles Angels": "LAA", "Los Angeles Dodgers": "LAD",
    "Miami Marlins": "MIA", "Milwaukee Brewers": "MIL",
    "Minnesota Twins": "MIN", "New York Mets": "NYM",
    "New York Yankees": "NYY", "Oakland Athletics": "OAK",
    "Athletics": "ATH", "Philadelphia Phillies": "PHI",
    "Pittsburgh Pirates": "PIT", "San Diego Padres": "SD",
    "San Francisco Giants": "SF", "Seattle Mariners": "SEA",
    "St. Louis Cardinals": "STL", "Tampa Bay Rays": "TB",
    "Texas Rangers": "TEX", "Toronto Blue Jays": "TOR",
    "Washington Nationals": "WSH",
}
TEAM_ID_TO_ABBR = {
    108: "LAA", 109: "ARI", 110: "BAL", 111: "BOS", 112: "CHC",
    113: "CIN", 114: "CLE", 115: "COL", 116: "DET", 117: "HOU",
    118: "KC",  119: "LAD", 120: "WSH", 121: "NYM", 133: "ATH",
    134: "PIT", 135: "SD",  136: "SEA", 137: "SF",  138: "STL",
    139: "TB",  140: "TEX", 141: "TOR", 142: "MIN", 143: "PHI",
    144: "ATL", 145: "CWS", 146: "MIA", 147: "NYY", 158: "MIL",
}


def _abbr(team: str | None) -> str:
    if not isinstance(team, str):
        return ""
    return TEAM_ABBREV.get(team, team[:3].upper())


# Matches a trailing " (XXX)" team suffix (2–4 uppercase letters), e.g.
# "Jeffrey Springs (ATH)". Used to make the Pitcher-column team append
# idempotent — enriched prediction CSVs persist the suffixed name.
_TEAM_SUFFIX_RE = re.compile(r"\s*\([A-Z]{2,4}\)\s*$")


def _strip_team_suffix(name: str) -> str:
    return _TEAM_SUFFIX_RE.sub("", name).strip()


def fetch_game_times_mt(target_date: pd.Timestamp) -> dict[int, tuple[str, int]]:
    """Return {game_id: (mt_label, utc_ts_seconds)} for `target_date`.

    Uses the MLB statsapi (same pattern as py/check_lineups.py). Returns
    an empty dict if the API call fails — caller treats missing times as
    "no Time column data" rather than a hard error.
    """
    try:
        import statsapi  # local import; only needed at dashboard startup
    except ImportError:
        return {}
    date_str = target_date.strftime("%Y-%m-%d")
    try:
        r = statsapi.get("schedule", {"sportId": 1, "date": date_str})
    except Exception as e:
        print(f"[dashboard] game-time fetch failed: {e}", flush=True)
        return {}
    out: dict[int, tuple[str, int]] = {}
    for date_entry in r.get("dates", []):
        for g in date_entry.get("games", []):
            iso = g.get("gameDate")
            game_pk = g.get("gamePk")
            if not iso or game_pk is None:
                continue
            try:
                dt_utc = datetime.fromisoformat(iso.replace("Z", "+00:00"))
            except ValueError:
                continue
            mt_label = dt_utc.astimezone(MT).strftime("%-I:%M %p")
            out[int(game_pk)] = (mt_label, int(dt_utc.timestamp()))
    return out


# ────────────────────────────────────────────────────────────────────────────
# Universal color scale — used by Picks tab (cell tints) and the static
# Plotly Table fallback. Same thresholds the prior bts_heatmap.py used.
# ────────────────────────────────────────────────────────────────────────────
COLOR_RED        = "rgb(250,128,114)"
COLOR_ORANGE     = "rgb(254,180,100)"
COLOR_LIGHTORANGE = "rgba(255,200,120,0.7)"
COLOR_YELLOW     = "rgb(254,224,139)"
COLOR_LIGHTGREEN = "rgb(180,220,140)"
COLOR_GREEN      = "rgb(102,189,99)"
COLOR_DEEPGREEN  = "rgb(0,145,80)"
COLOR_BLUE       = "rgb(100,149,237)"
COLOR_WHITE      = "rgb(255,255,255)"
COLOR_GRAY       = "rgb(225,225,225)"
COLOR_DIVIDER    = "rgb(50,50,50)"


def _g_ba(v):
    if v is None or pd.isna(v): return COLOR_WHITE
    if v >= 0.350: return COLOR_BLUE
    if v >= 0.300: return COLOR_DEEPGREEN
    if v >= 0.275: return COLOR_GREEN
    if v >= 0.250: return COLOR_LIGHTGREEN
    if v >= 0.200: return COLOR_YELLOW
    if v >= 0.150: return COLOR_ORANGE
    return COLOR_RED


def _g_xwoba(v):
    if v is None or pd.isna(v): return COLOR_WHITE
    if v >= 0.400: return COLOR_BLUE
    if v >= 0.360: return COLOR_DEEPGREEN
    if v >= 0.330: return COLOR_GREEN
    if v >= 0.310: return COLOR_LIGHTGREEN
    if v >= 0.290: return COLOR_YELLOW
    if v >= 0.270: return COLOR_ORANGE
    return COLOR_RED


def _g_xwoba_delta(v):
    if v is None or pd.isna(v): return COLOR_WHITE
    if v >=  0.120: return COLOR_BLUE         # ON FIRE
    if v >=  0.080: return COLOR_DEEPGREEN    # HEATING UP
    if v >=  0.030: return COLOR_GREEN        # WARMING
    if v >=  0.010: return COLOR_LIGHTGREEN   # STABLE-UP
    if v >= -0.010: return COLOR_YELLOW       # FLAT
    if v >= -0.030: return COLOR_LIGHTORANGE  # COOLING
    if v >= -0.080: return COLOR_ORANGE       # COLD
    return COLOR_RED                          # ICE COLD


def _g_ops(v):
    if v is None or pd.isna(v): return COLOR_WHITE
    if v >= 1.000: return COLOR_BLUE
    if v >= 0.900: return COLOR_DEEPGREEN
    if v >= 0.800: return COLOR_GREEN
    if v >= 0.700: return COLOR_LIGHTGREEN
    if v >= 0.650: return COLOR_YELLOW
    if v >= 0.600: return COLOR_ORANGE
    return COLOR_RED


def _g_csw(v):
    if v < 0.240: return COLOR_BLUE      # elite soft
    if v < 0.255: return COLOR_DEEPGREEN
    if v < 0.270: return COLOR_GREEN      # league avg = neutral
    if v < 0.280: return COLOR_LIGHTGREEN
    if v <= 0.290: return COLOR_YELLOW
    if v <= 0.305: return COLOR_ORANGE
    return COLOR_RED


def _g_prob(v, lo, hi):
    if v is None or pd.isna(v): return COLOR_WHITE
    if hi <= lo: return COLOR_BLUE
    t = (v - lo) / (hi - lo)
    if t >= 0.85: return COLOR_BLUE
    if t >= 0.65: return COLOR_DEEPGREEN
    if t >= 0.45: return COLOR_GREEN
    if t >= 0.25: return COLOR_LIGHTGREEN
    return COLOR_YELLOW


def _g_conf(stars: str) -> str:
    n = stars.count("★")
    if n >= 3: return COLOR_BLUE
    if n == 2: return COLOR_GREEN
    if n == 1: return COLOR_YELLOW
    return COLOR_WHITE


# Display helpers
def _fmt_ba(v):
    if v is None or pd.isna(v): return "—"
    s = f"{v:.3f}"
    return s[1:] if s.startswith("0.") else s


def _fmt_signed(v):
    if v is None or pd.isna(v): return "—"
    return f"{v:+.3f}"


def _fmt_ops(v):
    if v is None or pd.isna(v): return "—"
    return f"{v:.3f}"


def _fmt_pct(v):
    if v is None or pd.isna(v): return "—"
    return f"{v*100:.1f}%"


def _fmt_int(v):
    if v is None or pd.isna(v): return ""
    try: return f"{int(v)}"
    except (ValueError, TypeError): return ""


# ────────────────────────────────────────────────────────────────────────────
# Shared data loaders — predictions + display stats
# ────────────────────────────────────────────────────────────────────────────
# Prediction CSVs are now written as full dashboard snapshots by
# picks_enrichment.py (ba_ytd, b_xwoba_50, pxq, h2h_ba, …). build_picks_rows
# RE-derives all of those from statcast / mlbStats, so the persisted copies
# must be stripped on load or the merges collide (b_xwoba_50_x / _y) and the
# row-dict lookups silently return NaN. Keep only the columns build_picks_rows
# actually reads off the prediction frame.
_BASE_PREDICTION_COLS = frozenset({
    "game_date", "game_id", "batter_id", "starter_id", "pitcher_id",
    "prob", "hit_probability", "pred", "raw_probability", "predicted_hit",
    "batter_name", "pitcher_name", "batter_team", "rank",
})


def _strip_enrichment_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Drop persisted enrichment columns so build_picks_rows re-derives
    them cleanly without merge-suffix collisions. Also drop the
    enrichment's generic `prob` column when a native model prob column
    (`pred` / `hit_probability`) is present — the loaders rename the
    native column to `prob`, and two `prob` columns would break the
    downstream sort."""
    keep = [c for c in df.columns if c in _BASE_PREDICTION_COLS]
    out = df[keep].copy()
    if "prob" in out.columns and (
        "pred" in out.columns or "hit_probability" in out.columns
    ):
        out = out.drop(columns=["prob"])
    return out


def _load_predictions(
    prod_path: Path = PROD_PREDS_CSV,
    rebuild_path: Path = REBUILD_PREDS_CSV,
    slate_date: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Load prod + rebuild prediction CSVs and slice to the slate date.

    Accepts custom paths so the v1 (any-hit) Picks tab can reuse the same
    loader against hit_predictions_v1.csv / hit_predictions_rebuild_v1.csv.

    `slate_date` pins the slice to a CANONICAL date (today's schedule).
    When None we fall back to this file's own max(game_date) — but callers
    that load several model CSVs into one view should pass the canonical
    date so a STALE CSV (a model that failed to regenerate today) can't
    inject a prior day's batters: filtered to today, a stale file yields
    zero rows instead of passing its own out-of-date max.
    """
    if not prod_path.exists():
        raise FileNotFoundError(f"Missing {prod_path}")
    prod = _strip_enrichment_cols(pd.read_csv(prod_path))
    prod["game_date"] = pd.to_datetime(prod["game_date"], format="mixed")

    if rebuild_path.exists():
        rebuild = _strip_enrichment_cols(pd.read_csv(rebuild_path))
        rebuild["game_date"] = pd.to_datetime(rebuild["game_date"], format="mixed")
    else:
        rebuild = pd.DataFrame()

    slate_date = (pd.to_datetime(slate_date) if slate_date is not None
                  else prod["game_date"].max())
    prod = prod[prod["game_date"] == slate_date].copy()
    prod = prod.rename(columns={"hit_probability": "prob"})
    if "starter_id" not in prod.columns and "pitcher_id" in prod.columns:
        prod["starter_id"] = prod["pitcher_id"]

    if not rebuild.empty:
        rebuild = rebuild[rebuild["game_date"] == slate_date].copy()
        rebuild = rebuild.rename(columns={"pred": "prob"})

    prod_all = prod.sort_values("prob", ascending=False).reset_index(drop=True)
    rebuild_all = (
        rebuild.sort_values("prob", ascending=False).reset_index(drop=True)
        if not rebuild.empty else pd.DataFrame(columns=prod_all.columns)
    )
    return prod_all, rebuild_all, slate_date


def _canonical_slate_date() -> pd.Timestamp | None:
    """Today's slate date from schedule_today.parquet — the pipeline's
    authoritative 'what games are on today' file (written every
    run_predict_step). Used to pin every model CSV to the SAME date so a
    stale CSV can't surface a prior day's batters. Returns None if the file
    is absent/empty/unreadable (callers fall back to per-file max)."""
    if not SCHEDULE_TODAY.exists():
        return None
    try:
        sch = pd.read_parquet(SCHEDULE_TODAY, columns=["game_date"])
    except Exception:
        return None
    if sch.empty:
        return None
    return pd.to_datetime(sch["game_date"]).max().normalize()


def _load_phase3_predictions(
    path: Path = PHASE3_PREDS_CSV,
    slate_date: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Phase 3 has a single CSV (no prod/rebuild pair). Return it as the
    `prod` side and an empty `rebuild` DataFrame so build_picks_rows
    can consume the same (prod, rebuild) shape it uses elsewhere — the
    empty rebuild produces zero rebuild rows.

    `slate_date` pins the slice to a CANONICAL date (see _load_predictions);
    None falls back to this file's own max(game_date)."""
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    ph3 = _strip_enrichment_cols(pd.read_csv(path))
    ph3["game_date"] = pd.to_datetime(ph3["game_date"], format="mixed")
    slate_date = (pd.to_datetime(slate_date) if slate_date is not None
                  else ph3["game_date"].max())
    ph3 = ph3[ph3["game_date"] == slate_date].copy()
    ph3 = ph3.rename(columns={"pred": "prob"})
    if "starter_id" not in ph3.columns and "pitcher_id" in ph3.columns:
        ph3["starter_id"] = ph3["pitcher_id"]
    ph3 = ph3.sort_values("prob", ascending=False).reset_index(drop=True)
    empty = ph3.iloc[:0].copy()  # same columns, zero rows
    return ph3, empty, slate_date


def _compute_batter_xwoba(sc: pd.DataFrame) -> pd.DataFrame:
    pa = sc.loc[sc["events"].notna() & sc["woba_denom"].notna()].drop_duplicates(
        subset=["game_pk", "at_bat_number"], keep="last"
    ).copy()
    pa["xwoba_pa"] = pa["estimated_woba_using_speedangle"].astype("float64").fillna(
        pa["woba_value"].astype("float64")
    )
    pa = pa.sort_values(["batter", "game_date", "at_bat_number"]).reset_index(drop=True)
    g = pa.groupby("batter", sort=False)
    # 12 / 20 / 50 PA rolling xwOBA + the TRUE same-window delta (current
    # N-window mean − the N PAs before it) for each. Definition-identical
    # to the model features b_xwoba_{12,20,50}pa(_delta) from
    # feature_helpers.compute_rolling_window_features (same window,
    # min_periods=max(5, N//5), shift(N)). The 12/20pa columns therefore
    # show exactly what the models consume. Display leaves the delta NaN
    # for thin history (renders "—") rather than the model's 0-fill.
    out_cols = ["batter"]
    for N, sfx in ((12, "12"), (20, "20"), (50, "50")):
        mp = max(5, N // 5)
        roll = g["xwoba_pa"].transform(
            lambda s, N=N, mp=mp: s.rolling(N, min_periods=mp).mean())
        prev = roll.groupby(pa["batter"], sort=False).shift(N)
        pa[f"b_xwoba_{sfx}"]   = roll
        pa[f"b_xwoba_{sfx}_d"] = roll - prev
        out_cols += [f"b_xwoba_{sfx}", f"b_xwoba_{sfx}_d"]
    latest = pa.groupby("batter", as_index=False).tail(1)[out_cols].rename(
        columns={"batter": "batter_id"})
    latest["batter_id"] = latest["batter_id"].astype("int64")
    # Back-compat alias for the old field name (console aliases / static
    # HTML still reference b_xwoba_delta).
    latest["b_xwoba_delta"] = latest["b_xwoba_50_d"]
    return latest.reset_index(drop=True)


def _compute_batter_season_xstats(sc: pd.DataFrame, season: int = 2026) -> pd.DataFrame:
    """Per-batter season means of xBA / wOBA / xwOBA from statcast PAs:
        xba_ytd   = mean(estimated_ba_using_speedangle)   over the season's PAs
        woba_ytd  = mean(woba_value)
        xwoba_ytd = mean(estimated_woba_using_speedangle)
    PAs are deduped by (game_pk, at_bat_number). pandas .mean() skips NaN,
    so xBA is the batted-ball xBA (the column is NaN on K/BB)."""
    pa = sc.loc[
        sc["events"].notna() & sc["woba_denom"].notna()
        & (sc["game_year"] == season)
    ].drop_duplicates(subset=["game_pk", "at_bat_number"], keep="last")
    if pa.empty:
        return pd.DataFrame(
            columns=["batter_id", "xba_ytd", "woba_ytd", "xwoba_ytd"])
    agg = pa.groupby("batter", as_index=False).agg(
        xba_ytd=("estimated_ba_using_speedangle", "mean"),
        woba_ytd=("woba_value", "mean"),
        xwoba_ytd=("estimated_woba_using_speedangle", "mean"),
    ).rename(columns={"batter": "batter_id"})
    agg["batter_id"] = agg["batter_id"].astype("int64")
    return agg.reset_index(drop=True)


def _compute_pitcher_metrics(sc: pd.DataFrame) -> pd.DataFrame:
    pa = sc.loc[sc["events"].notna() & sc["woba_denom"].notna()].drop_duplicates(
        subset=["game_pk", "at_bat_number"], keep="last"
    ).copy()
    pa["xwoba_pa"] = pa["estimated_woba_using_speedangle"].astype("float64").fillna(
        pa["woba_value"].astype("float64")
    )
    pa = pa.sort_values(["pitcher", "game_date", "at_bat_number"]).reset_index(drop=True)
    gp = pa.groupby("pitcher", sort=False)
    # p_xwoba_delta is the TRUE same-window 50 PA delta — definition-identical
    # to the model feature `p_xwoba_50pa_delta` (same window / min_periods /
    # shift(50)). The p_Δ column shows exactly what the models now consume.
    pa["p_xwoba_50"]     = gp["xwoba_pa"].transform(lambda s: s.rolling(50, min_periods=10).mean())
    pa["p_xwoba_prev50"] = gp["xwoba_pa"].transform(lambda s: s.rolling(50, min_periods=10).mean().shift(50))
    pa["p_xwoba_delta"]  = pa["p_xwoba_50"] - pa["p_xwoba_prev50"]
    delta = pa.groupby("pitcher", as_index=False).tail(1)[["pitcher", "p_xwoba_delta"]]

    sc2 = sc[["pitcher", "game_date", "description"]].copy()
    sc2["is_csw"] = sc2["description"].isin(CSW_DESCRIPTIONS).astype("int8")
    sc2 = sc2.sort_values(["pitcher", "game_date"]).reset_index(drop=True)
    sc2 = sc2.groupby("pitcher", as_index=False).tail(1500)
    csw = (sc2.groupby("pitcher", as_index=False)
                .agg(csw_n=("is_csw", "sum"), n_p=("is_csw", "size")))
    csw["p_csw"] = np.where(csw["n_p"] > 0, csw["csw_n"] / csw["n_p"], np.nan)
    out = delta.merge(csw[["pitcher", "p_csw"]], on="pitcher", how="outer").rename(
        columns={"pitcher": "pitcher_id"}
    )
    out["pitcher_id"] = out["pitcher_id"].astype("int64")
    return out.reset_index(drop=True)


def _compute_batter_l3_ba(ml: pd.DataFrame, slate_date: pd.Timestamp,
                          batter_ids: set[int]) -> pd.DataFrame:
    sub = ml.loc[
        (ml["game_date"] < slate_date)
        & ml["batter_id"].isin(batter_ids)
        & ml["event"].isin(AB_EVENTS_ML),
        ["batter_id", "game_id", "game_date", "event"],
    ].copy()
    sub["is_ab"]  = sub["event"].isin(AB_EVENTS_ML).astype("int8")
    sub["is_hit"] = sub["event"].isin(HIT_EVENTS_ML).astype("int8")
    bg = sub.groupby(["batter_id", "game_id", "game_date"], as_index=False).agg(
        abs_g=("is_ab", "sum"), hits_g=("is_hit", "sum")
    )
    bg = bg.sort_values(["batter_id", "game_date"]).groupby(
        "batter_id", as_index=False).tail(3)
    agg = bg.groupby("batter_id", as_index=False).agg(
        abs_l3=("abs_g", "sum"), hits_l3=("hits_g", "sum")
    )
    agg["l3_ba"] = np.where(agg["abs_l3"] > 0, agg["hits_l3"] / agg["abs_l3"], np.nan)
    return agg[["batter_id", "l3_ba"]]


def _compute_pitcher_xwoba_25(sc: pd.DataFrame,
                              pitcher_ids: set[int]) -> pd.DataFrame:
    """Latest-per-pitcher 25 PA xwOBA-allowed + its TRUE same-window delta.

    The p_25 column shows the pitcher's rolling 25 PA xwOBA-allowed (the
    signal that replaced p_l3_ba in the models); p_25Δ is the current 25 PA
    mean minus the 25 PA before it — definition-identical to the model
    feature p_xwoba_25pa_delta (window 25, min_periods=max(5, 25//5)=5,
    shift(25)). Computed directly from the PA-reduced frame so the value
    and its delta are internally consistent. Display leaves the delta NaN
    for thin history.
    """
    pa = sc.loc[sc["events"].notna() & sc["woba_denom"].notna()].drop_duplicates(
        subset=["game_pk", "at_bat_number"], keep="last"
    ).copy()
    pa["xwoba_pa"] = pa["estimated_woba_using_speedangle"].astype("float64").fillna(
        pa["woba_value"].astype("float64")
    )
    pa = pa.sort_values(["pitcher", "game_date", "at_bat_number"]).reset_index(drop=True)
    gp = pa.groupby("pitcher", sort=False)
    mp = max(5, 25 // 5)
    roll = gp["xwoba_pa"].transform(lambda s: s.rolling(25, min_periods=mp).mean())
    prev = roll.groupby(pa["pitcher"], sort=False).shift(25)
    pa["p_xwoba_25pa"]       = roll
    pa["p_xwoba_25pa_delta"] = roll - prev
    latest = pa.groupby("pitcher", as_index=False).tail(1)[
        ["pitcher", "p_xwoba_25pa", "p_xwoba_25pa_delta"]
    ].rename(columns={"pitcher": "pitcher_id"})
    latest["pitcher_id"] = latest["pitcher_id"].astype("int64")
    if pitcher_ids:
        latest = latest[latest["pitcher_id"].isin(pitcher_ids)]
    return latest.reset_index(drop=True)


def _conf_for_rank(r: int) -> str:
    if r <= 3: return "★★★"
    if r <= 7: return "★★"
    return "★"

def _g_pitcher_l3_ba(v):
    """Higher BA allowed = more hittable = better for BTS."""
    if v is None or pd.isna(v): return COLOR_WHITE
    if v >= 0.330: return COLOR_BLUE       # getting shelled
    if v >= 0.300: return COLOR_DEEPGREEN   # very hittable
    if v >= 0.275: return COLOR_GREEN       # hittable
    if v >= 0.250: return COLOR_LIGHTGREEN  # league avg
    if v >= 0.220: return COLOR_YELLOW      # decent pitcher
    if v >= 0.190: return COLOR_ORANGE      # tough
    return COLOR_RED                        # dominant
# ────────────────────────────────────────────────────────────────────────────
# Picks tab — build 20-row frame (10 production + 10 rebuild)
# ────────────────────────────────────────────────────────────────────────────
def build_picks_rows(prod_top10: pd.DataFrame, rebuild_top10: pd.DataFrame,
                     slate_date: pd.Timestamp, expected: bool,
                     model_short_prefix: str = "",
                     target: str = "starter",
                     prod_short: str | None = None,
                     reb_short: str | None = None) -> list[dict]:
    """One row per pick, with raw values + per-column color fields. The
    `_color` suffix on each field is consumed by AG Grid cellStyle JS
    functions (and by the static-HTML fallback).

    `model_short_prefix` ("" or "v1 ") is prepended to the PROD/REB
    short label by default, producing "PROD" / "REB" / "v1 PROD" /
    "v1 REB". `prod_short` / `reb_short` override the labels entirely —
    used by v2 callers that need to distinguish v2 starter ("v2 PROD")
    from v2 any-hit ("v2-A PROD") in the same combined grid.

    `target` ("starter" or "any-hit") is stamped on every row so the
    agreement callback can split into per-target
    PROD-vs-REB pairs."""
    needed_b = {int(b) for b in pd.concat(
        [df["batter_id"] for df in (prod_top10, rebuild_top10) if len(df)],
        ignore_index=True,
    ).unique()} if (len(prod_top10) or len(rebuild_top10)) else set()
    needed_p = {int(p) for p in pd.concat(
        [df["starter_id"] for df in (prod_top10, rebuild_top10) if len(df)],
        ignore_index=True,
    ).unique()} if (len(prod_top10) or len(rebuild_top10)) else set()

    print("[picks] loading mlbStats (hand lookups + L3 BAs)")
    ml = pd.read_parquet(
        MLBSTATS_PATH,
        columns=["batter_id", "pitcher_id", "game_id", "game_date",
                 "event", "home_starter_id", "away_starter_id",
                 "bat_side", "pitcher_hand"],
    )
    ml["game_date"] = pd.to_datetime(ml["game_date"])
    bat_hand = (ml.dropna(subset=["bat_side"]).drop_duplicates("batter_id")
                  .set_index("batter_id")["bat_side"].to_dict())
    pit_hand = (ml.dropna(subset=["pitcher_hand"]).drop_duplicates("pitcher_id")
                  .set_index("pitcher_id")["pitcher_hand"].to_dict())

    print("[picks] loading statcast_raw (xwOBA + CSW)")
    sc = pd.read_parquet(
        STATCAST_PATH,
        columns=["game_pk", "game_date", "game_year", "game_type",
                 "at_bat_number", "batter", "pitcher",
                 "events", "woba_value", "woba_denom",
                 "estimated_woba_using_speedangle",
                 "estimated_ba_using_speedangle", "description"],
    )
    sc["game_date"] = pd.to_datetime(sc["game_date"])

    # Elite xwOBA pool — league-wide top-5 by entering-season xwOBA (see
    # feature_helpers.compute_elite_xwoba_pool). Computed once here from
    # the already-loaded statcast frame; each row is flagged elite=1/0
    # below. `as_of=slate_date` excludes the slate day's own games.
    elite_pool = compute_elite_xwoba_pool(sc=sc, as_of=slate_date)

    bat_xwoba = _compute_batter_xwoba(sc)
    bat_xstats = _compute_batter_season_xstats(sc, season=2026)
    pit_metrics = _compute_pitcher_metrics(sc)
    bat_l3 = _compute_batter_l3_ba(ml, slate_date, needed_b)
    pit_25 = _compute_pitcher_xwoba_25(sc, needed_p)
    # 2026 regular-season PA totals (sample-size columns) — one shared
    # source for grid, console, and CSV.
    bat_pa, pit_pa = compute_season_pa_totals(sc, season=2026)

    print("[picks] loading H2H")
    h2h = load_h2h_career(slate_date, MLBSTATS_PATH)
    pairs_set = set(zip(prod_top10["batter_id"].astype(int),
                        prod_top10["starter_id"].astype(int))) | set(zip(
                        rebuild_top10["batter_id"].astype(int),
                        rebuild_top10["starter_id"].astype(int)))
    h2h_pairs = pd.DataFrame(list(pairs_set), columns=["batter_id", "pitcher_id"])
    h2h = h2h_pairs.merge(h2h, on=["batter_id", "pitcher_id"], how="left")
    h2h[["h2h_abs", "h2h_hits", "h2h_ks"]] = (
        h2h[["h2h_abs", "h2h_hits", "h2h_ks"]].fillna(0).astype(int)
    )
    h2h["h2h_ba"] = np.where(h2h["h2h_abs"] > 0,
                              h2h["h2h_hits"] / h2h["h2h_abs"], np.nan)

    print("[picks] loading home/away (slate) + BA/OPS YTD (batterYTD)")
    # Home/away is a per-GAME fact, so it must come from the slate frame.
    predict_path = PREDICT_EXPECTED if expected else PREDICT_PATH
    predict_full = pd.read_parquet(
        predict_path,
        columns=["batter_id", "game_id", "is_batter_home"],
    )
    predict_ha = (predict_full[["batter_id", "game_id", "is_batter_home"]]
                  .drop_duplicates(["batter_id", "game_id"]))
    predict_ha["batter_id"] = predict_ha["batter_id"].astype("int64")
    predict_ha["game_id"]   = pd.to_numeric(predict_ha["game_id"], errors="coerce").astype("Int64")

    # BA/OPS come from batterYTD DIRECTLY (latest snapshot per batter), not
    # the slate predict frame. The predict frame only contains batters in
    # today's slate, so a picked batter absent from it — e.g. a pick that
    # rode in from a stale/cross-model CSV, or (in --expected mode) a batter
    # whose team isn't on the synthesized slate — would otherwise show blank
    # BA/OPS. The slate frame's avgYTD is itself just the latest-per-batter
    # batterYTD value (run_predict_step builds it from batterYTD_unshifted),
    # so in-slate batters get IDENTICAL numbers; this only ADDS coverage for
    # out-of-slate batters. Join key (batter_id) is int64 on both sides.
    predict = (
        pd.read_parquet(
            BATTER_YTD, columns=["batter_id", "game_date", "avgYTD", "opsYTD"]
        )
        .sort_values(["batter_id", "game_date"])
        .groupby("batter_id", as_index=False).last()
        [["batter_id", "avgYTD", "opsYTD"]]
    )
    predict["batter_id"] = predict["batter_id"].astype("int64")

    print("[picks] loading vs-team season")
    vs_team = _load_vs_team_season(slate_date)
    vs_team["batter_id"] = vs_team["batter_id"].astype("int64")

    print("[picks] loading park BA (career, per venue) + slate venues")
    park_ba_tbl = _load_batter_park_ba(slate_date)
    if not park_ba_tbl.empty:
        park_ba_tbl["batter_id"] = park_ba_tbl["batter_id"].astype("int64")
    slate_venues = _load_slate_venues(expected)
    if PITCHER_YTD.exists():
        pyd_team = pd.read_parquet(
            PITCHER_YTD, columns=["pitcher_id", "pitcher_team_id"],
        ).drop_duplicates("pitcher_id", keep="last")
        pyd_team["pitcher_id"]      = pyd_team["pitcher_id"].astype("int64")
        pyd_team["pitcher_team_id"] = pd.to_numeric(
            pyd_team["pitcher_team_id"], errors="coerce"
        ).astype("Int64")
    else:
        pyd_team = pd.DataFrame(columns=["pitcher_id", "pitcher_team_id"])

    # DISPLAY ONLY. pyd_team above is the pitcher's team in his LAST BOX
    # SCORE, which lags a trade until he appears for the new club — that
    # is what printed "Jameson Taillon (CHC)" on a Toronto start.
    # roster_master.json is synced from the API's currentTeam every run,
    # so prefer it and fall back to the box-score value for anyone it
    # doesn't know. Nothing historical is rewritten.
    if ROSTER_JSON.exists() and not pyd_team.empty:
        try:
            _cur = {int(p): int(i["team_id"])
                    for p, i in json.loads(ROSTER_JSON.read_text()).items()
                    if i.get("team_id")}
            pyd_team["pitcher_team_id"] = (
                pyd_team["pitcher_id"].map(_cur).astype("Int64")
                .fillna(pyd_team["pitcher_team_id"])
            )
        except (OSError, ValueError, TypeError):
            pass                      # keep the box-score value on any error

    def _build(top10: pd.DataFrame, model: str, model_short: str) -> list[dict]:
        if top10.empty:
            return []
        df = top10.copy().reset_index(drop=True)
        df["rank"] = df.index + 1
        df["batter_id"]  = df["batter_id"].astype("int64")
        df["starter_id"] = df["starter_id"].astype("int64")
        df = df.merge(bat_xwoba, on="batter_id", how="left")
        df = df.merge(bat_xstats, on="batter_id", how="left")
        df = df.merge(pit_metrics.rename(columns={"pitcher_id": "starter_id"}),
                      on="starter_id", how="left")
        df = df.merge(bat_l3, on="batter_id", how="left")
        df = df.merge(pit_25.rename(columns={"pitcher_id": "starter_id"}),
                      on="starter_id", how="left")
        df = df.merge(bat_pa, on="batter_id", how="left")
        df = df.merge(pit_pa.rename(columns={"pitcher_id": "starter_id"}),
                      on="starter_id", how="left")
        df = df.merge(h2h.rename(columns={"pitcher_id": "starter_id"}),
                      on=["batter_id", "starter_id"], how="left")
        df = df.merge(
            predict.rename(columns={"avgYTD": "ba_ytd", "opsYTD": "ops_ytd"}),
            on="batter_id", how="left",
        )
        if "game_id" in df.columns:
            df["game_id"] = pd.to_numeric(df["game_id"], errors="coerce").astype("Int64")
            df = df.merge(predict_ha, on=["batter_id", "game_id"], how="left")
        else:
            df["is_batter_home"] = pd.NA
        # vsT: starter's team_id = batter's opposing-team_id this season
        df = df.merge(
            pyd_team.rename(columns={"pitcher_id": "starter_id"}),
            on="starter_id", how="left",
        )
        df = df.merge(
            vs_team.rename(columns={"opp_team_id": "pitcher_team_id"}),
            on=["batter_id", "pitcher_team_id"], how="left",
        )
        df[["vs_team_abs", "vs_team_hits"]] = (
            df[["vs_team_abs", "vs_team_hits"]].fillna(0).astype(int)
        )
        df["vs_team_ba"] = np.where(
            df["vs_team_abs"] >= BA_DISPLAY_MIN_ABS,
            df["vs_team_hits"] / df["vs_team_abs"].clip(lower=1), np.nan,
        )

        # Park BA: the batter's career BA at the venue THIS game is played
        # in. Map game_id → today's venue (home park), then join the
        # career (batter_id, venue) BA. Robust to a missing slate-venue
        # file → venue NaN → park_ba blanks.
        if len(slate_venues) and "game_id" in df.columns:
            df = df.merge(slate_venues, on="game_id", how="left")
        if "venue" not in df.columns:
            df["venue"] = pd.NA
        df = df.merge(park_ba_tbl, on=["batter_id", "venue"], how="left")
        df[["park_abs", "park_hits"]] = (
            df[["park_abs", "park_hits"]].fillna(0).astype(int)
        )
        df["park_ba"] = np.where(
            df["park_abs"] >= BA_DISPLAY_MIN_ABS,
            df["park_hits"] / df["park_abs"].clip(lower=1), np.nan,
        )

        prob_lo = float(df["prob"].min())
        prob_hi = float(df["prob"].max())
        is_rebuild = model.startswith("REBUILD")

        rows = []
        for _, r in df.iterrows():
            rank = int(r["rank"])
            conf = _conf_for_rank(rank)
            team_abbr = _abbr(r.get("batter_team"))
            bh = bat_hand.get(int(r["batter_id"])) or "?"
            ph = pit_hand.get(int(r["starter_id"])) or "?"
            hand_label = f"{bh} vs {ph}"  # composite, used by static fallback
            h2h_abs_v = int(r.get("h2h_abs", 0) or 0)
            # H2H BA display threshold is pool-specific. P3 / P3-OPT
            # trained with a 10-AB mask (see train_phase3*.py), so
            # showing their H2H BA for < 10-AB samples would suggest
            # the model is using data it actually isn't seeing. Other
            # pools (LGBM-OPT, Rebuild, legacy v0/v1/v2) keep the
            # default 3-AB threshold — trees tolerate small samples.
            h2h_min = 10 if model_short in ("P3", "P3-OPT") else BA_DISPLAY_MIN_ABS
            h2h_ba_disp = r.get("h2h_ba") if h2h_abs_v >= h2h_min else None
            vs_team_ba_v = r.get("vs_team_ba")
            park_ba_v = r.get("park_ba")

            # Pitcher team abbr from the merged pyd_team frame above —
            # rendered inline as "Name (TEAM)" in the Pitcher column.
            #
            # Idempotency guard: the enriched prediction CSVs persist the
            # ALREADY team-suffixed display name ("Jeffrey Springs (ATH)").
            # On reload we must strip any existing " (XXX)" suffix before
            # re-appending the freshly-resolved team, or the column shows
            # "Jeffrey Springs (ATH) (ATH)". Only strip when we have a
            # fresh team to re-append; otherwise keep the name as-is so a
            # persisted team isn't silently dropped.
            pt_id = r.get("pitcher_team_id")
            pitcher_team_abbr = (
                TEAM_ID_TO_ABBR.get(int(pt_id), "") if pd.notna(pt_id) else ""
            )
            raw_pitcher_name = _strip_team_suffix(str(r["pitcher_name"]))
            pitcher_display = (
                f"{raw_pitcher_name} ({pitcher_team_abbr})"
                if pitcher_team_abbr else r["pitcher_name"]
            )

            # Composite label retained for the static HTML fallback only —
            # the Dash grid uses the split columns (batter_name, team, etc.).
            label = (f"#{rank}  {r['batter_name']} ({team_abbr}) "
                     f"{hand_label}  vs  {pitcher_display}")
            rows.append({
                "model":      model,
                "model_short": model_short,
                "rank":       rank,
                "agree":      "",  # populated by Picks-tab callback at filter time
                "conf":       conf,
                "label":      label,
                "game_id":       int(r["game_id"]) if pd.notna(r.get("game_id")) else None,
                "batter_id":     int(r["batter_id"]),
                "starter_id":    int(r["starter_id"]) if pd.notna(r.get("starter_id")) else None,
                "batter_name":   r["batter_name"],
                # Elite xwOBA overlay (league-wide top-5 entering-season
                # xwOBA). `elite` (0/1) persists in the enriched CSV;
                # `elite_star` is the ★ display cell for grid + console.
                "elite":       int(int(r["batter_id"]) in elite_pool),
                "elite_star":  "★" if int(r["batter_id"]) in elite_pool else "",
                "batter_team":     r.get("batter_team"),
                "batter_team_abbr": team_abbr,
                "home_away":       ("H" if r.get("is_batter_home") == 1
                                    else "A" if r.get("is_batter_home") == 0
                                    else ""),
                "pitcher_name":  pitcher_display,
                "pitcher_team_abbr": pitcher_team_abbr,
                "hand_label":         hand_label,
                "batter_hand_label":  bh,
                "pitcher_hand_label": ph,
                "b_pa_26":    int(r["b_pa_26"]) if pd.notna(r.get("b_pa_26")) else None,
                "p_pa_26":    int(r["p_pa_26"]) if pd.notna(r.get("p_pa_26")) else None,
                "prob":       float(r["prob"]) if pd.notna(r["prob"]) else None,
                "l3_ba":      r.get("l3_ba"),
                "b_xwoba_50": r.get("b_xwoba_50"),
                "b_xwoba_d":  r.get("b_xwoba_delta"),
                "ba_ytd":     r.get("ba_ytd"),
                "ops_ytd":    r.get("ops_ytd"),
                # season expected/weighted stats (2026)
                "xba_ytd":    r.get("xba_ytd"),
                "woba_ytd":   r.get("woba_ytd"),
                "xwoba_ytd":  r.get("xwoba_ytd"),
                # 12 / 20 PA rolling xwOBA + same-window deltas
                "b_xwoba_12":   r.get("b_xwoba_12"),
                "b_xwoba_12_d": r.get("b_xwoba_12_d"),
                "b_xwoba_20":   r.get("b_xwoba_20"),
                "b_xwoba_20_d": r.get("b_xwoba_20_d"),
                "p_csw":      r.get("p_csw"),
                "p_25":       r.get("p_xwoba_25pa"),
                "p_25_d":     r.get("p_xwoba_25pa_delta"),
                "p_xwoba_d":  r.get("p_xwoba_delta"),
                "h2h_ba":     h2h_ba_disp,
                "h2h_abs":    h2h_abs_v,
                "vs_team_ba": vs_team_ba_v if pd.notna(vs_team_ba_v) else None,
                "park_ba":  park_ba_v if pd.notna(park_ba_v) else None,
                "park_abs": int(r.get("park_abs", 0) or 0),
                "_is_rebuild": is_rebuild,
                "_is_v1":     bool(model_short_prefix),
                "target":     target,
                "_prob_lo":   prob_lo,
                "_prob_hi":   prob_hi,
                "_conf_color":      _g_conf(conf),
                "_prob_color":      _g_prob(r["prob"], prob_lo, prob_hi),
                "_l3_ba_color":     _g_ba(r.get("l3_ba")),
                "_b_xwoba_50_color": _g_xwoba(r.get("b_xwoba_50")),
                "_b_xwoba_d_color":  _g_xwoba_delta(r.get("b_xwoba_delta")),
                "_ba_ytd_color":    _g_ba(r.get("ba_ytd")),
                "_ops_ytd_color":   _g_ops(r.get("ops_ytd")),
                "_xba_ytd_color":   _g_ba(r.get("xba_ytd")),
                "_woba_ytd_color":  _g_xwoba(r.get("woba_ytd")),
                "_xwoba_ytd_color": _g_xwoba(r.get("xwoba_ytd")),
                "_b_xwoba_12_color":   _g_xwoba(r.get("b_xwoba_12")),
                "_b_xwoba_12_d_color": _g_xwoba_delta(r.get("b_xwoba_12_d")),
                "_b_xwoba_20_color":   _g_xwoba(r.get("b_xwoba_20")),
                "_b_xwoba_20_d_color": _g_xwoba_delta(r.get("b_xwoba_20_d")),
                "_p_csw_color":     _g_csw(r.get("p_csw")),
                "_p_25_color": _g_xwoba(r.get("p_xwoba_25pa")),
                "_p_25_d_color": _g_xwoba_delta(r.get("p_xwoba_25pa_delta")),
                "_p_xwoba_d_color": _g_xwoba_delta(r.get("p_xwoba_delta")),
                "_h2h_ba_color":    _g_ba(h2h_ba_disp),
                "_vs_team_ba_color": _g_ba(vs_team_ba_v if pd.notna(vs_team_ba_v) else None),
                "_park_ba_color": _g_ba(park_ba_v if pd.notna(park_ba_v) else None),
            })
        return rows

    # Model labels: explicit overrides if provided, else prefix-based.
    pfx = model_short_prefix
    prod_label = prod_short or f"{pfx}PROD"
    reb_label  = reb_short  or f"{pfx}REB"
    prod_rows    = _build(prod_top10,    f"{pfx}PRODUCTION", prod_label)
    rebuild_rows = _build(rebuild_top10, f"{pfx}REBUILD",    reb_label)
    return prod_rows + rebuild_rows


# ────────────────────────────────────────────────────────────────────────────
# H2H Context tab — full slate matchup scanner (logic ported from h2h_context)
# ────────────────────────────────────────────────────────────────────────────
def _load_vs_team_season(slate_date: pd.Timestamp) -> pd.DataFrame:
    if not PITCHER_YTD.exists():
        return pd.DataFrame(columns=["batter_id", "opp_team_id",
                                      "vs_team_abs", "vs_team_hits"])
    hist = pd.read_parquet(
        MLBSTATS_PATH,
        columns=["game_date", "game_id", "batter_id", "pitcher_id", "event"],
    )
    hist["game_date"] = pd.to_datetime(hist["game_date"])
    hist = hist[(hist["game_date"] < slate_date)
                & (hist["game_date"].dt.year == slate_date.year)].copy()
    if hist.empty:
        return pd.DataFrame(columns=["batter_id", "opp_team_id",
                                      "vs_team_abs", "vs_team_hits"])
    pyd = pd.read_parquet(
        PITCHER_YTD, columns=["game_id", "pitcher_id", "pitcher_team_id"]
    ).drop_duplicates(["game_id", "pitcher_id"], keep="first")
    merged = hist.merge(pyd, on=["game_id", "pitcher_id"], how="left")
    merged = merged.dropna(subset=["pitcher_team_id"])
    merged["pitcher_team_id"] = merged["pitcher_team_id"].astype(int)
    merged["is_ab"] = merged["event"].isin(AB_EVENTS_ML)
    merged["is_hit"] = merged["event"].isin(HIT_EVENTS_ML)
    return (merged.groupby(["batter_id", "pitcher_team_id"], observed=True)
                  .agg(vs_team_abs=("is_ab", "sum"),
                       vs_team_hits=("is_hit", "sum"))
                  .reset_index()
                  .rename(columns={"pitcher_team_id": "opp_team_id"}))


def _load_slate_venues(expected: bool) -> pd.DataFrame:
    """game_id → venue for today's slate (the home park each game is played
    in). mlbStats_today[_expected].parquet carries `venue` per game. Returns
    empty on any failure so the park-BA column simply blanks rather than
    breaking the build."""
    path = DATA_DIR / ("mlbStats_today_expected.parquet" if expected
                       else "mlbStats_today.parquet")
    if not path.exists():
        return pd.DataFrame(columns=["game_id", "venue"])
    try:
        t = pd.read_parquet(path, columns=["game_id", "venue"])
    except Exception:
        return pd.DataFrame(columns=["game_id", "venue"])
    t = t.dropna(subset=["venue"]).drop_duplicates("game_id")
    t["game_id"] = pd.to_numeric(t["game_id"], errors="coerce").astype("Int64")
    return t.reset_index(drop=True)


def _load_batter_park_ba(slate_date: pd.Timestamp) -> pd.DataFrame:
    """Career batting average per (batter_id, venue) from ALL mlbStats
    history strictly before slate_date — i.e. how each batter has hit AT
    each ballpark. The dashboard joins today's venue (from the slate) to
    show the picked batter's historical BA at the park this game is in."""
    hist = pd.read_parquet(
        MLBSTATS_PATH, columns=["game_date", "batter_id", "event", "venue"],
    )
    hist["game_date"] = pd.to_datetime(hist["game_date"])
    hist = hist[(hist["game_date"] < slate_date) & hist["venue"].notna()].copy()
    if hist.empty:
        return pd.DataFrame(columns=["batter_id", "venue", "park_abs", "park_hits"])
    hist["is_ab"]  = hist["event"].isin(AB_EVENTS_ML)
    hist["is_hit"] = hist["event"].isin(HIT_EVENTS_ML)
    return (hist.groupby(["batter_id", "venue"], observed=True)
                .agg(park_abs=("is_ab", "sum"), park_hits=("is_hit", "sum"))
                .reset_index())


def build_h2h_table(slate_date: pd.Timestamp, expected: bool) -> pd.DataFrame:
    predict_path = PREDICT_EXPECTED if expected else PREDICT_PATH
    if not predict_path.exists():
        raise FileNotFoundError(f"Predict frame not found: {predict_path}")
    pred = pd.read_parquet(predict_path)

    pred_cols = ["batter_id", "pitcher_id", "sc_xba", "game_id"]
    if "pitcher_team_id" in pred.columns: pred_cols.append("pitcher_team_id")
    if "batter_team_id" in pred.columns:  pred_cols.append("batter_team_id")
    pairs = (pred[pred_cols].dropna(subset=["batter_id", "pitcher_id"]).copy())
    pairs["batter_id"]  = pairs["batter_id"].astype(int)
    pairs["pitcher_id"] = pairs["pitcher_id"].astype(int)
    if "pitcher_team_id" in pairs.columns:
        pairs["pitcher_team_id"] = pd.to_numeric(
            pairs["pitcher_team_id"], errors="coerce"
        ).astype("Int64")
    pairs = pairs.drop_duplicates(["batter_id", "pitcher_id"], keep="first")

    h2h = load_h2h_career(slate_date, MLBSTATS_PATH)
    df = pairs.merge(h2h, on=["batter_id", "pitcher_id"], how="left")
    df[["h2h_abs", "h2h_hits", "h2h_ks"]] = (
        df[["h2h_abs", "h2h_hits", "h2h_ks"]].fillna(0).astype(int)
    )

    if "pitcher_team_id" in df.columns:
        vt = _load_vs_team_season(slate_date)
        df = df.merge(
            vt.rename(columns={"opp_team_id": "pitcher_team_id"}),
            on=["batter_id", "pitcher_team_id"], how="left",
        )
    else:
        df["vs_team_abs"] = 0
        df["vs_team_hits"] = 0
    df[["vs_team_abs", "vs_team_hits"]] = (
        df[["vs_team_abs", "vs_team_hits"]].fillna(0).astype(int)
    )
    df["vs_team_ba"] = np.where(
        df["vs_team_abs"] >= BA_DISPLAY_MIN_ABS,
        df["vs_team_hits"] / df["vs_team_abs"].clip(lower=1), np.nan,
    )
    df["h2h_ba"] = np.where(
        df["h2h_abs"] >= BA_DISPLAY_MIN_ABS,
        df["h2h_hits"] / df["h2h_abs"].clip(lower=1), np.nan,
    )

    # Cross-reference: model probability + top-N rank
    if PROD_PREDS_CSV.exists():
        preds = pd.read_csv(PROD_PREDS_CSV)
        preds["game_date"] = pd.to_datetime(preds["game_date"], format="mixed")
        today_preds = preds[preds["game_date"] == slate_date].copy()
        today_preds = today_preds.sort_values(
            "hit_probability", ascending=False
        ).reset_index(drop=True)
        today_preds["model_rank"] = today_preds.index + 1
        df = df.merge(
            today_preds[["batter_id", "pitcher_id", "hit_probability",
                          "model_rank", "batter_name", "pitcher_name"]],
            on=["batter_id", "pitcher_id"], how="left",
        )
    else:
        df["hit_probability"] = np.nan
        df["model_rank"] = np.nan
        df["batter_name"] = np.nan
        df["pitcher_name"] = np.nan

    # Name fallback from roster
    roster = {}
    if ROSTER_JSON.exists():
        try:
            roster = json.loads(ROSTER_JSON.read_text())
        except (OSError, ValueError):
            roster = {}
    def _name(pid):
        if pd.isna(pid): return "TBD"
        info = roster.get(str(int(pid)))
        return info["name"] if info and info.get("name") else f"ID {int(pid)}"
    df["batter_name"]  = df["batter_name"].astype(object)
    df["pitcher_name"] = df["pitcher_name"].astype(object)
    missing_bn = df["batter_name"].isna()
    df.loc[missing_bn, "batter_name"] = df.loc[missing_bn, "batter_id"].apply(_name)
    missing_pn = df["pitcher_name"].isna()
    df.loc[missing_pn, "pitcher_name"] = df.loc[missing_pn, "pitcher_id"].apply(_name)

    # Flag column
    in_top_n = df["model_rank"].notna() & (df["model_rank"] <= MODEL_TOP_N)
    favorable = (df["h2h_abs"] >= FLAG_MIN_ABS) & (df["h2h_ba"] >= FAVORABLE_BA_MIN)
    avoid     = (df["h2h_abs"] >= FLAG_MIN_ABS) & (df["h2h_ba"] <= AVOID_BA_MAX)
    flag_short = []
    flag_prio = []
    for i in range(len(df)):
        if favorable.iloc[i]:
            if in_top_n.iloc[i]:
                flag_short.append("★★ AGREE"); flag_prio.append(1)
            else:
                flag_short.append("⚠ H2H ONLY"); flag_prio.append(2)
        elif avoid.iloc[i]:
            if in_top_n.iloc[i]:
                flag_short.append("⚠ FADE"); flag_prio.append(3)
            else:
                flag_short.append("AVOID"); flag_prio.append(4)
        else:
            flag_short.append(""); flag_prio.append(99)
    df["flag_short"] = flag_short
    df["flag_priority"] = flag_prio

    if "batter_team_id" in df.columns:
        df["batter_team"] = df["batter_team_id"].apply(
            lambda t: TEAM_ID_TO_ABBR.get(int(t), "") if pd.notna(t) else ""
        )
    else:
        df["batter_team"] = ""

    df = df.sort_values(
        by=["flag_priority", "h2h_abs", "h2h_ba"],
        ascending=[True, False, False],
        na_position="last",
    ).reset_index(drop=True)
    return df


# ────────────────────────────────────────────────────────────────────────────
# Dash app
# ────────────────────────────────────────────────────────────────────────────
PICKS_COL_DEFS_TEMPLATE = [
    # (field, header, width-flex, formatter, color-field)
    # ID + Model columns get the unified row-tint cellStyle in
    # picks_column_defs(): green when agree="✓", else white/yellow/blue/
    # blue+yellow based on (_is_rebuild, _is_v1). Data columns keep their
    # value-based heatmap (color_field). PxQ has its own 4-color scheme.
    # NEW ORDER (4-model + expanded context): Time, P(A), Model, #, Agree,
    # Batter, Team, H/A, Hand, bPA, BA, xBA, wOBA, xwOBA, 12pa, 12Δ, 20pa,
    # 20Δ, Pitcher, pPA, PxQ, CSW, p_25, p_25Δ, H2H, AB, vsT.
    # Retired from the grid: OPS, b_L3, 50 xwOBA + its old Δ, and the old
    # pitcher Δ — replaced by season wOBA/xwOBA and the 12/20/25 PA
    # same-window views. (The underlying row fields are still populated for
    # the console/static-HTML fallbacks.)
    ("game_time_mt",     "Time",     0.5,  None,     None),
    ("prob",             "P(A)",     0.5,  "ba",     "_prob_color"),
    ("model_short",      "Model",    0.6,  None,     None),
    ("rank",             "#",        0.3,  "int",    None),
    ("agree",            "Agree",    0.5,  None,     None),
    ("batter_name",      "Batter",   1.1,  None,     None),
    ("elite_star",       "★",        0.25, None,     None),
    ("batter_team_abbr", "Team",     0.6,  None,     None),
    ("home_away",        "H/A",      0.3,  None,     None),
    ("hand_label",       "Hand",     0.5,  None,     None),
    ("b_pa_26",          "bPA",      0.35, "int",    None),
    ("ba_ytd",           "BA",       0.5,  "ba",     "_ba_ytd_color"),
    ("xba_ytd",          "xBA",      0.5,  "ba",     "_xba_ytd_color"),
    ("woba_ytd",         "wOBA",     0.5,  "ba",     "_woba_ytd_color"),
    ("xwoba_ytd",        "xwOBA",    0.5,  "ba",     "_xwoba_ytd_color"),
    ("b_xwoba_12",       "12pa",     0.5,  "ba",     "_b_xwoba_12_color"),
    ("b_xwoba_12_d",     "12Δ",      0.5,  "signed", "_b_xwoba_12_d_color"),
    ("b_xwoba_20",       "20pa",     0.5,  "ba",     "_b_xwoba_20_color"),
    ("b_xwoba_20_d",     "20Δ",      0.5,  "signed", "_b_xwoba_20_d_color"),
    ("pitcher_name",     "Pitcher",  1.2,  None,     None),
    ("p_pa_26",          "pPA",      0.35, "int",    None),
    ("pxq",              "PxQ",      0.4,  None,     None),
    ("p_csw",            "CSW",      0.5,  "pct",    "_p_csw_color"),
    ("p_25",             "p_25",     0.5,  "ba",     "_p_25_color"),
    ("p_25_d",           "p_25Δ",    0.5,  "signed", "_p_25_d_color"),
    ("h2h_ba",           "H2H",      0.5,  "ba",     "_h2h_ba_color"),
    ("h2h_abs",          "AB",       0.4,  "int",    None),
    ("vs_team_ba",       "vsT",      0.5,  "ba",     "_vs_team_ba_color"),
    ("park_ba",          "Park",     0.5,  "ba",     "_park_ba_color"),
]
# Columns that get the unified row-tint cellStyle. ID-ish columns only;
# value-driven data columns keep their heatmap.
ROW_TINT_FIELDS = {"rank", "batter_name", "batter_team_abbr",
                   "home_away", "hand_label", "pitcher_name"}
# Background tints — keyed by (_is_rebuild, _is_v1) for the Model column
# and ID columns. Row tinting tells you which model produced this row.
REBUILD_TINT_BG = "rgba(255,255,200,0.40)"   # REB starter (yellow)
V1_TINT_BG      = "rgba(180,210,255,0.40)"   # v1 PROD     (blue)
V1_REB_TINT_BG  = "rgba(210,235,205,0.45)"   # v1 REB      (yellow+blue blend)
# Consensus tints — keyed by `_consensus` (0..4), the count of models with
# this batter in their top-N. Independent of the row's own model tint.
CONSENSUS_4_BG = "rgba(100,149,237,0.55)"    # 4/4 — cornflower blue
CONSENSUS_3_BG = "rgba(100,200,100,0.45)"    # 3/4 — green
CONSENSUS_2_BG = "rgba(255,225,100,0.45)"    # 2/4 — yellow
# 1/4 and 0/4 get no tint.
# PxQ tints — keyed by the row's `pxq` field (TGT/OPP/CAU/AVD).
# Independent of agreement / model tints; applies only to the PxQ cell.
PXQ_TGT_BG   = "rgba(80,200,120,0.65)"       # TGT   — bright green (target)
PXQ_OPP_BG   = "rgba(255,225,100,0.65)"      # OPP   — yellow (opportunity)
PXQ_CAU_BG   = "rgba(255,170,60,0.65)"       # CAU   — orange (caution)
PXQ_AVD_BG   = "rgba(240,90,90,0.65)"        # AVD   — red (avoid)
PXQ_STALE_BG = "rgba(180,180,180,0.65)"      # STALE — grey (>30d since last start)
PXQ_DL_BG    = "rgba(140,140,140,0.65)"      # DL    — darker grey (no prior start)


def picks_column_defs() -> list[dict]:
    """AG Grid column defs for the Picks tab.

    Cell tint is driven by precomputed `_*_color` row fields. Each value
    formatter is a JS string evaluated client-side.
    """
    FMT = {
        "ba":     {"function": "params.value == null ? '—' : (Math.abs(params.value) < 1 ? params.value.toFixed(3).replace(/^(-?)0/, '$1') : params.value.toFixed(3))"},
        "signed": {"function": "params.value == null ? '—' : (params.value >= 0 ? '+' : '') + params.value.toFixed(3)"},
        "ops":    {"function": "params.value == null ? '—' : params.value.toFixed(3)"},
        "pct":    {"function": "params.value == null ? '—' : (params.value * 100).toFixed(1) + '%'"},
        "int":    {"function": "params.value == null ? '' : params.value.toFixed(0)"},
    }
    # Two independent tinting schemes:
    #   - Model tint (ID + Model columns): keyed by (_is_rebuild, _is_v1)
    #     — tells you which model produced this row.
    #   - Consensus tint (Agree column only): keyed by _consensus (0..4)
    #     — tells you how many models put this batter in their top-N.
    # The two columns sets are disjoint, so the tints don't compete.
    def _model_tint_js(extra: str = "") -> str:
        sep = (", " + extra) if extra else ""
        zero = ("{" + extra + "}") if extra else "null"
        return (
            "(params.data && params.data._is_rebuild && params.data._is_v1) "
            f"? {{backgroundColor: '{V1_REB_TINT_BG}'{sep}}}"
            ": (params.data && params.data._is_v1) "
            f"? {{backgroundColor: '{V1_TINT_BG}'{sep}}}"
            ": (params.data && params.data._is_rebuild) "
            f"? {{backgroundColor: '{REBUILD_TINT_BG}'{sep}}}"
            f": {zero}"
        )

    def _consensus_tint_js(extra: str = "") -> str:
        # Uses the precomputed `_consensus_tier` field ("all"/"most"/
        # "some"/"few") so the JS doesn't have to know N_POOLS. Python
        # picks the tier thresholds in _compute_picks_view based on how
        # many model CSVs were loaded (4 today, up to 8 with v2).
        sep = (", " + extra) if extra else ""
        zero = ("{" + extra + "}") if extra else "null"
        return (
            "(params.data && params.data._consensus_tier === 'all') "
            f"? {{backgroundColor: '{CONSENSUS_4_BG}'{sep}}}"
            ": (params.data && params.data._consensus_tier === 'most') "
            f"? {{backgroundColor: '{CONSENSUS_3_BG}'{sep}}}"
            ": (params.data && params.data._consensus_tier === 'some') "
            f"? {{backgroundColor: '{CONSENSUS_2_BG}'{sep}}}"
            f": {zero}"
        )

    row_tint_cellstyle = {"function": _model_tint_js("textAlign: 'center'")}
    model_cellstyle    = {"function": _model_tint_js("textAlign: 'center', fontWeight: '600'")}
    agree_cellstyle    = {"function": _consensus_tint_js("textAlign: 'center', fontWeight: 'bold'")}
    # PxQ cell: 6-way tint keyed by `pxq` ∈
    # {TGT, OPP, CAU, AVD, STALE, DL}. Missing/MIX/null gets no
    # background. STALE/DL are recency overlays (pitcher's PA-window
    # data is too old to trust) — rendered in grey, italicised so the
    # visual signal is clearly "this isn't a real PxQ classification".
    pxq_cellstyle = {"function":
        "(params.data && params.data.pxq === 'TGT') "
        f"? {{backgroundColor: '{PXQ_TGT_BG}', textAlign: 'center', fontWeight: '600'}}"
        ": (params.data && params.data.pxq === 'OPP') "
        f"? {{backgroundColor: '{PXQ_OPP_BG}', textAlign: 'center', fontWeight: '600'}}"
        ": (params.data && params.data.pxq === 'CAU') "
        f"? {{backgroundColor: '{PXQ_CAU_BG}', textAlign: 'center', fontWeight: '600'}}"
        ": (params.data && params.data.pxq === 'AVD') "
        f"? {{backgroundColor: '{PXQ_AVD_BG}', textAlign: 'center', fontWeight: '600'}}"
        ": (params.data && params.data.pxq === 'STALE') "
        f"? {{backgroundColor: '{PXQ_STALE_BG}', textAlign: 'center', fontStyle: 'italic', color: '#444'}}"
        ": (params.data && params.data.pxq === 'DL') "
        f"? {{backgroundColor: '{PXQ_DL_BG}', textAlign: 'center', fontStyle: 'italic', color: '#222'}}"
        ": {textAlign: 'center'}"}

    defs = []
    for field, header, flex, fmt_key, color_field in PICKS_COL_DEFS_TEMPLATE:
        col = {"field": field, "headerName": header, "flex": flex,
               "sortable": True, "resizable": True}
        if fmt_key is not None:
            col["type"] = "numericColumn"
            col["valueFormatter"] = FMT[fmt_key]
            col["filter"] = "agNumberColumnFilter"
        else:
            col["filter"] = "agTextColumnFilter"
        # No sort/sortIndex on any column — the rows arrive pre-sorted from
        # the Python callback (consensus desc, then max-prob desc). Users
        # can still click headers to re-sort interactively.
        if field == "agree":
            col["cellStyle"] = agree_cellstyle
        elif field == "model_short":
            col["cellStyle"] = model_cellstyle
        elif field == "pxq":
            col["cellStyle"] = pxq_cellstyle
            # Display the trajectory label (tier + arrow, e.g. "TGT ↘")
            # from pxq_disp; the cellStyle tint still keys on the bare
            # `pxq` tier in the row data, so colours are unchanged.
            col["valueGetter"] = {"function":
                "params.data ? (params.data.pxq_disp != null "
                "? params.data.pxq_disp "
                ": (params.data.pxq != null ? params.data.pxq : '')) : ''"}
        elif field in ROW_TINT_FIELDS:
            col["cellStyle"] = row_tint_cellstyle
        elif color_field is not None:
            col["cellStyle"] = {"function":
                f"params.data && params.data['{color_field}'] "
                f"? {{backgroundColor: params.data['{color_field}'], textAlign: 'center'}} "
                f": {{textAlign: 'center'}}"}
        else:
            col["cellStyle"] = {"textAlign": "center"}
        defs.append(col)
    return defs


# Style conditions reused on H2H tab
BA_STYLE = [
    {"condition": "params.value !== null && params.value >= 0.400",
     "style": {"backgroundColor": "rgba(60,140,220,0.40)", "fontWeight": "600"}},
    {"condition": "params.value !== null && params.value >= 0.300 && params.value < 0.400",
     "style": {"backgroundColor": "rgba(60,180,120,0.40)"}},
    {"condition": "params.value !== null && params.value >= 0.200 && params.value < 0.300",
     "style": {"backgroundColor": "rgba(240,220,80,0.40)"}},
    {"condition": "params.value !== null && params.value >= 0.150 && params.value < 0.200",
     "style": {"backgroundColor": "rgba(240,170,90,0.40)"}},
    {"condition": "params.value !== null && params.value < 0.150",
     "style": {"backgroundColor": "rgba(240,100,90,0.40)"}},
]
FLAG_STYLE = [
    {"condition": "params.value === '★★ AGREE'",
     "style": {"backgroundColor": "rgb(166,217,170)", "fontWeight": "700"}},
    {"condition": "params.value === '⚠ H2H ONLY'",
     "style": {"backgroundColor": "rgb(254,224,139)", "fontWeight": "600"}},
    {"condition": "params.value === '⚠ FADE'",
     "style": {"backgroundColor": "rgb(252,174,145)", "fontWeight": "600"}},
    {"condition": "params.value === 'AVOID'",
     "style": {"backgroundColor": "rgb(253,219,199)"}},
]
RANK_STYLE = [
    {"condition": "params.value !== null && params.value <= 10",
     "style": {"backgroundColor": "rgba(60,180,120,0.30)", "fontWeight": "600"}},
    {"condition": "params.value !== null && params.value > 10 && params.value <= 25",
     "style": {"backgroundColor": "rgba(240,220,80,0.30)"}},
]


def h2h_column_defs() -> list[dict]:
    FMT_BA   = {"function": "params.value == null ? '—' : (params.value < 1 ? params.value.toFixed(3).replace(/^0/, '') : params.value.toFixed(3))"}
    FMT_RANK = {"function": "params.value == null ? '—' : '#' + params.value.toFixed(0)"}
    FMT_INT  = {"function": "params.value == null ? '—' : params.value.toFixed(0)"}
    return [
        {"field": "flag_priority", "hide": True, "sort": "asc", "sortIndex": 0},
        {"field": "flag_short", "headerName": "Flag", "flex": 1.2,
         "cellStyle": {"styleConditions": FLAG_STYLE},
         "filter": "agTextColumnFilter"},
        {"field": "batter_name", "headerName": "Batter", "flex": 2,
         "filter": "agTextColumnFilter"},
        {"field": "batter_team", "headerName": "Team", "flex": 0.7,
         "filter": "agTextColumnFilter"},
        {"field": "pitcher_name", "headerName": "Pitcher", "flex": 1.8,
         "filter": "agTextColumnFilter"},
        {"field": "h2h_ba", "headerName": "H2H BA", "type": "numericColumn",
         "flex": 0.8, "filter": "agNumberColumnFilter",
         "sort": "desc", "sortIndex": 1,
         "valueFormatter": FMT_BA,
         "cellStyle": {"styleConditions": BA_STYLE}},
        {"field": "h2h_abs", "headerName": "H2H ABs", "type": "numericColumn",
         "flex": 0.7, "filter": "agNumberColumnFilter", "valueFormatter": FMT_INT},
        {"field": "h2h_hits", "headerName": "H2H Hits", "type": "numericColumn",
         "flex": 0.7, "filter": "agNumberColumnFilter", "valueFormatter": FMT_INT},
        {"field": "h2h_ks", "headerName": "H2H Ks", "type": "numericColumn",
         "flex": 0.6, "filter": "agNumberColumnFilter", "valueFormatter": FMT_INT},
        {"field": "hit_probability", "headerName": "Model Prob", "type": "numericColumn",
         "flex": 0.9, "filter": "agNumberColumnFilter", "valueFormatter": FMT_BA},
        {"field": "model_rank", "headerName": "Model Rank", "type": "numericColumn",
         "flex": 0.9, "filter": "agNumberColumnFilter", "valueFormatter": FMT_RANK,
         "cellStyle": {"styleConditions": RANK_STYLE}},
        {"field": "vs_team_ba", "headerName": "vs Team BA", "type": "numericColumn",
         "flex": 0.9, "filter": "agNumberColumnFilter", "valueFormatter": FMT_BA,
         "cellStyle": {"styleConditions": BA_STYLE}},
        {"field": "vs_team_abs", "headerName": "vs Team ABs", "type": "numericColumn",
         "flex": 0.8, "filter": "agNumberColumnFilter", "valueFormatter": FMT_INT},
    ]


# ────────────────────────────────────────────────────────────────────────────
# Filter primitives (module scope, no Dash dependency)
# ────────────────────────────────────────────────────────────────────────────
# Everything below this banner is a pure data path. The Dash callback in
# _build_picks_tab() is a thin wrapper that calls filter_picks(); the
# `--test` flag at the bottom of the file exercises filter_picks()
# against synthetic fixtures with no Dash / network / dataset in scope.

# Display order for pool labels. Also used by build_master_pools to
# iterate models deterministically; missing labels are dropped.
POOL_ORDER: tuple[str, ...] = (
    # PARED-DOWN 4-MODEL SET. The other 8 pool labels (PROD, REB,
    # v1 PROD, v1 REB, v2 PROD, v2 REB, v2-A PROD, v2-A REB, P3) are
    # no longer loaded — their CSVs may exist on disk but are not
    # rendered. Re-add to this tuple if you need them back.
    "LGBM-OPT", "LGBM-26", "P3-OPT", "Rebuild",
)

# Named groups for the "Filter by model" dropdown. With N=4 the dropdown
# reads: All / LGBM-OPT / LGBM-26 / P3-OPT / Rebuild. Group names map
# 1:1 to single-pool selections.
MODEL_GROUPS: dict[str, frozenset[str]] = {
    "lgbm_opt": frozenset({"LGBM-OPT"}),
    "lgbm_26":  frozenset({"LGBM-26"}),
    "p3_opt":   frozenset({"P3-OPT"}),
    "rebuild":  frozenset({"Rebuild"}),
}
MODEL_GROUP_LABELS: dict[str, str] = {
    "lgbm_opt": "LGBM-OPT",
    "lgbm_26":  "LGBM-26",
    "p3_opt":   "P3-OPT",
    "rebuild":  "Rebuild",
}


def thresholds(n: int) -> tuple[int, int]:
    """Return (most_threshold, some_threshold) consensus cutoffs for
    N active pools.

      N=3 (pared-down 3-model pipeline): some=1, most=2, all=3.
        → 3/3 blue, 2/3 green, 1/3 yellow per user spec.
      N=4 (legacy):  most=3, some=2.
      N=9 (legacy):  most=7, some=5.

    For N <= 3 we hard-code the floor: SOME starts at 1 so single-model
    agreement still gets the yellow tint. For N >= 4 we use the original
    ratio-based formulas — SOME = ceil(N/2), MOST = N − max(1, N//4).
    """
    if n <= 3:
        return max(1, n - 1), 1
    most = max(1, n - max(1, n // 4))
    some = max(1, (n + 1) // 2)
    return most, some


def build_master_pools(
    picks_rows: list[dict] | tuple[dict, ...],
) -> dict[str, tuple[dict, ...]]:
    """Slice the master row list into per-pool prob-sorted tuples,
    keyed by model_short and ordered by POOL_ORDER. Empty pools are
    dropped so consensus denominators reflect what's actually loaded
    today."""
    out: dict[str, tuple[dict, ...]] = {}
    for label in POOL_ORDER:
        pool = [r for r in picks_rows if r.get("model_short") == label]
        if pool:
            pool.sort(key=lambda r: -(r.get("prob") or 0.0))
            out[label] = tuple(pool)
    return out


def filter_picks(
    master_pools: dict[str, tuple[dict, ...]],
    top_n: str,
    team: str,
    time_value: int,
    model_filter: str,
    pitcher_target: str,
    compact: bool,
    elite_only: bool = False,
) -> tuple[list[dict], str]:
    """Pure function. Same inputs always produce the same output. No
    Dash imports, no global state, no I/O. The dashboard callback
    becomes a thin wrapper around this.

    Parameters
    ----------
    master_pools : prob-sorted per-pool universe (build_master_pools).
    top_n        : "5" / "10" / "15" / "20" / "all".
    team         : "" (no filter) or a team abbreviation.
    time_value   : 0 (no cutoff) or UTC seconds-since-epoch.
    model_filter : "all" / a model_short label / a MODEL_GROUPS key.
    pitcher_target : "all" / "target" / "target_opp" / "exclude_avoid".
    compact      : True → one row per batter (highest-prob row).
    elite_only   : True → restrict the DISPLAY set to elite-pool batters
                   (the ★ overlay). A view filter only — consensus counts
                   are unchanged. Default OFF.

    Returns
    -------
    (rows, summary) — rows is the annotated list ready for the grid;
    summary is the header string.
    """
    # 1. Resolve top-N. "all" → effectively no rank cap.
    if top_n == "all":
        N = 10 ** 9
        n_label = "all"
    else:
        try:
            N = int(top_n)
        except (TypeError, ValueError):
            N = 10
        n_label = str(N)

    # 2. Resolve time cutoff (0 / falsy = no cutoff).
    try:
        cutoff = int(time_value) if time_value else 0
    except (TypeError, ValueError):
        cutoff = 0

    def time_ok(r: dict) -> bool:
        if not cutoff:
            return True
        ts = r.get("_game_time_ts")
        return ts is not None and ts >= cutoff

    # 3. Pitcher-target (PxQ) row gate.
    pt = pitcher_target or "all"

    def pxq_ok(r: dict) -> bool:
        if pt == "all":
            return True
        tag = r.get("pxq")
        # STALE / DL pitchers are recency-suspect — their PA-window
        # features are unreliable, so they never satisfy a TARGET or
        # OPP gate. exclude_avoid also drops them (their classification
        # can't be trusted in either direction).
        if tag in ("STALE", "DL"):
            return False
        if pt == "target":
            return tag == "TGT"
        if pt == "target_opp":
            return tag in {"TGT", "OPP"}
        if pt == "exclude_avoid":
            return tag != "AVD"
        return True

    # 4. Resolve model filter → active pool subset.
    available = frozenset(master_pools.keys())
    if not model_filter or model_filter == "all":
        allowed = available
    elif model_filter in master_pools:
        allowed = frozenset({model_filter})
    elif model_filter in MODEL_GROUPS:
        allowed = MODEL_GROUPS[model_filter] & available
    else:
        allowed = available
    active_pools = {
        label: pool for label, pool in master_pools.items()
        if label in allowed
    }
    n_active = len(active_pools)
    most_active, some_active = thresholds(n_active)

    def tier(c: int) -> str:
        if n_active == 0:
            return "few"
        if c == n_active:
            return "all"
        if c >= most_active:
            return "most"
        if c >= some_active:
            return "some"
        return "few"

    # 5. Consensus pool — per-pool top-N by THIS POOL'S probability,
    #    gated by time + PxQ. The consensus denominator (n_active) is
    #    consistent regardless of team filter.
    consensus_rows: list[dict] = []
    bid_counts: dict[int, int] = {}
    for pool in active_pools.values():
        kept = [r for r in pool if time_ok(r) and pxq_ok(r)][:N]
        consensus_rows.extend(kept)
        for r in kept:
            bid = r["batter_id"]
            bid_counts[bid] = bid_counts.get(bid, 0) + 1

    # 6. Display set. Team filter overrides the rank cap but still
    #    obeys model, time, and PxQ filters.
    if team:
        display: list[dict] = [
            r
            for pool in active_pools.values()
            for r in pool
            if r.get("batter_team_abbr") == team
            and time_ok(r) and pxq_ok(r)
        ]
    else:
        display = list(consensus_rows)

    # 6b. Elite overlay (view filter). When ON, keep only elite-pool
    #     batters. Consensus / bid_counts above are intentionally left
    #     intact — "elite only" narrows what's shown, not the agreement math.
    if elite_only:
        display = [r for r in display if r.get("elite")]

    # 7. Per-batter max-prob row WITHIN the display set.
    max_row: dict[int, dict] = {}
    for r in display:
        bid = r["batter_id"]
        p = r.get("prob") or 0.0
        cur = max_row.get(bid)
        if cur is None or p > (cur.get("prob") or 0.0):
            max_row[bid] = r

    # 8. Compact: dedup to one row per batter (the winning model).
    if compact:
        display = list(max_row.values())

    # 9. Annotate every emitted row with consensus, tier, agree label,
    #    and a `_max_prob` sort key.
    out: list[dict] = []
    for r in display:
        new_r = dict(r)
        bid = new_r["batter_id"]
        c = bid_counts.get(bid, 0)
        new_r["_consensus"] = c
        new_r["_consensus_tier"] = tier(c)
        new_r["agree"] = f"{c}/{n_active}" if n_active else "—"
        best = max_row.get(bid)
        new_r["_max_prob"] = (
            (best.get("prob") or 0.0) if best else (new_r.get("prob") or 0.0)
        )
        out.append(new_r)

    # 10. Sort: consensus desc → max_prob desc → batter name asc.
    out.sort(key=lambda r: (-r["_consensus"], -r["_max_prob"],
                             r.get("batter_name") or ""))

    # 11. Summary line.
    if n_active:
        n_all  = sum(1 for c in bid_counts.values() if c == n_active)
        n_most = sum(1 for c in bid_counts.values() if c >= most_active)
    else:
        n_all = n_most = 0
    bucket = f"top-{n_label}" if n_label != "all" else "(full pools)"
    summary = (
        f"{n_all} batters in all {n_active} {bucket} · "
        f"{n_most} in {most_active}+ of {n_active}"
    )
    if model_filter and model_filter != "all":
        label = MODEL_GROUP_LABELS.get(model_filter, model_filter)
        summary = f"{summary} · model={label}"
    pxq_label = {
        "target":        "PxQ=TARGET",
        "target_opp":    "PxQ=TARGET+OPP",
        "exclude_avoid": "PxQ≠AVOID",
    }.get(pt)
    if pxq_label:
        summary = f"{summary} · {pxq_label}"
    if team:
        summary = f"{summary} · filtered to {team} ({len(out)} rows)"
    elif compact:
        summary = f"{summary} · compact: {len(out)} unique batters"
    if elite_only:
        summary = f"{summary} · ★ elite only"
    return out, summary


def _build_picks_tab(picks_rows: list[dict], app, dag, html, dcc, Input, Output):
    """Build the combined Picks tab + register its Dash callback.

    Filter pipeline is intentionally simple: closure captures the master
    `picks_rows` list (immutable from here on) and the prob-sorted
    pools. The callback receives (top_n, team, compact) and returns the
    fully-filtered + sorted rowData. No grid-side state to go stale.

    Consensus = how many of the 4 model pools (PROD, REB, v1 PROD,
    v1 REB) put this batter in their top-N. Rendered as "X/4" in the
    Agree column with consensus-graded background colors.
    """
    grid_id    = "picks-grid"
    top_n_id   = "picks-top-n"
    team_id    = "picks-team-filter"
    model_id   = "picks-model-filter"
    pxq_id     = "picks-pxq-filter"
    time_id    = "picks-time-filter"
    compact_id = "picks-compact"
    elite_id   = "picks-elite-only"
    summary_id = "picks-agree-summary"

    # MASTER_POOLS — per-pool, prob-sorted, built once. The filter
    # function below is the module-level pure version; nothing in this
    # closure mutates the pools after this point.
    MASTER_POOLS = build_master_pools(picks_rows)
    counts = {label: len(pool) for label, pool in MASTER_POOLS.items()}
    N_POOLS = len(MASTER_POOLS)
    MOST_THRESHOLD, SOME_THRESHOLD = thresholds(N_POOLS)

    # Dropdown: model groups whose intersection with loaded pools is
    # non-empty get exposed. Individual model labels follow POOL_ORDER.
    active_set = frozenset(MASTER_POOLS.keys())
    active_groups = {
        key: (members & active_set)
        for key, members in MODEL_GROUPS.items()
    }
    active_groups = {k: v for k, v in active_groups.items() if v}
    model_options = [{"label": "All models", "value": "all"}]
    for label in POOL_ORDER:
        if label in MASTER_POOLS:
            model_options.append({"label": label, "value": label})
    for key, members in active_groups.items():
        model_options.append({
            "label": f"{MODEL_GROUP_LABELS[key]} ({len(members)})",
            "value": key,
        })

    team_options = [{"label": "All teams", "value": ""}] + [
        {"label": t, "value": t} for t in sorted({
            r["batter_team_abbr"] for pool in MASTER_POOLS.values()
            for r in pool if r.get("batter_team_abbr")
        })
    ]
    distinct_times = sorted({
        (r["_game_time_ts"], r["game_time_mt"])
        for pool in MASTER_POOLS.values()
        for r in pool
        if r.get("_game_time_ts") is not None
    })
    time_options = [{"label": "All times", "value": 0}] + [
        {"label": label, "value": ts} for ts, label in distinct_times
    ]
    print("[picks] universe: "
          + ", ".join(f"{k}={v}" for k, v in counts.items())
          + f"  · {len(distinct_times)} distinct game times",
          flush=True)

    # Initial render uses the same module-level filter_picks() the
    # callback will invoke. Default state: top-10, no team, all models,
    # all PxQ, no time cutoff, compact ON.
    initial_rows, initial_summary = filter_picks(
        MASTER_POOLS,
        top_n="5", team="", time_value=0,
        model_filter="all", pitcher_target="all", compact=True,
        elite_only=False,
    )

    summary_caption = " · ".join(
        f"{label} ({counts[label]})" for label in counts
    )
    tab_div = html.Div([
        html.P(
            f"Agree column = how many of the {N_POOLS} "
            f"models have this batter in their top-N (all = {N_POOLS}/{N_POOLS} "
            f"blue, ≥ {MOST_THRESHOLD} green, ≥ {SOME_THRESHOLD} yellow) · "
            f"row tint = winning row's model.",
            style={"fontSize" : "10px", "color": "#555", "marginTop": "0"},
        ),
        html.Div([
            html.Label("Top N picks:",
                       style={"marginRight": "6px", "fontSize": "8px"}),
            dcc.Dropdown(
                id=top_n_id,
                options=[
                    {"label": "5", "value": "5"},
                    {"label": "10", "value": "10"},
                    {"label": "15", "value": "15"},
                    {"label": "20", "value": "20"},
                    {"label": "All", "value": "all"},
                ],
                value="5", clearable=True,
                style={"width": "100px", "marginRight": "20px"},
            ),
            html.Label("Filter by team:",
                       style={"marginRight": "6px", "fontSize": "8px"}),
            dcc.Dropdown(
                id=team_id, options=team_options, value="",
                clearable=True, placeholder="All teams",
                style={"width": "160px", "marginRight": "20px"},
            ),
            html.Label("Filter by model:",
                       style={"marginRight": "6px", "fontSize": "8px"}),
            dcc.Dropdown(
                id=model_id, options=model_options, value="all",
                clearable=True, placeholder="All models",
                style={"width": "170px", "marginRight": "20px"},
            ),
            html.Label("Pitcher target:",
                       style={"marginRight": "6px", "fontSize": "8px"}),
            dcc.Dropdown(
                id=pxq_id,
                options=[
                    {"label": "All pitchers",         "value": "all"},
                    {"label": "TARGET only",          "value": "target"},
                    {"label": "TARGET + OPPORTUNITY", "value": "target_opp"},
                    {"label": "Exclude AVOID",        "value": "exclude_avoid"},
                ],
                value="all", clearable=True,
                style={"width": "180px", "marginRight": "20px"},
            ),
            html.Label("Games at or after:",
                       style={"marginRight": "6px", "fontSize": "8px"}),
            dcc.Dropdown(
                id=time_id, options=time_options, value=0,
                clearable=True, placeholder="All times",
                style={"width": "130px", "marginRight": "20px"},
            ),
            dcc.Checklist(
                id=compact_id,
                options=[{"label": " Compact (1 row/batter)",
                          "value": "compact"}],
                value=["compact"],
                style={"display": "inline-flex", "alignItems": "left",
                       "marginRight": "20px", "fontSize": "8px"},
            ),
            dcc.Checklist(
                id=elite_id,
                options=[{"label": " ★ Elite only", "value": "elite"}],
                value=[],  # default OFF — overlay, not a hard filter
                style={"display": "inline-flex", "alignItems": "left",
                       "marginRight": "20px", "fontSize": "8px"},
            ),
            html.Span(id=summary_id, children=initial_summary,
                      style={"color": "#444", "fontSize": "8px"}),
        ], style={"display": "flex", "alignItems": "left",
                  "margin": "12px 0", "flexWrap": "wrap"}),
        dag.AgGrid(
            id=grid_id,
            columnDefs=picks_column_defs(),
            rowData=initial_rows,
            defaultColDef={"sortable": True, "filter": True,
                           "resizable": True, "minWidth": 40,
                           "cellStyle": {"textAlign": "center"},
                           "headerClass": "ag-center-header"},
            dashGridOptions={
                "animateRows": True, "rowHeight": 26,
                "headerHeight": 32, "domLayout": "autoHeight",
            },
            style={"width": "100%"},
            className="ag-theme-balham",
        ),
    ])

    @app.callback(
        Output(grid_id, "rowData"),
        Output(summary_id, "children"),
        Input(top_n_id, "value"),
        Input(team_id, "value"),
        Input(model_id, "value"),
        Input(pxq_id, "value"),
        Input(time_id, "value"),
        Input(compact_id, "value"),
        Input(elite_id, "value"),
        prevent_initial_call=False,
    )
    def _picks_update(top_n_value, team_value, model_value, pxq_value,
                      time_value, compact_value, elite_value):
        # Thin wrapper. The only logic here is the Checklist-list →
        # bool conversion. Everything else is in filter_picks().
        return filter_picks(
            MASTER_POOLS,
            top_n=top_n_value,
            team=team_value or "",
            time_value=time_value or 0,
            model_filter=model_value or "all",
            pitcher_target=pxq_value or "all",
            compact="compact" in (compact_value or []),
            elite_only="elite" in (elite_value or []),
        )

    return tab_div, counts


def serve_dash_app(
    picks_rows: list[dict],
    h2h_df: pd.DataFrame,
    slate_date: pd.Timestamp,
    expected: bool,
    port: int,
) -> None:
    import dash_ag_grid as dag
    from dash import Dash, html, dcc, Input, Output

    title_prefix = "EXPECTED — " if expected else ""

    h2h_visible = [
        "flag_priority", "flag_short",
        "batter_name", "batter_team", "pitcher_name",
        "h2h_ba", "h2h_abs", "h2h_hits", "h2h_ks",
        "hit_probability", "model_rank",
        "vs_team_ba", "vs_team_abs",
    ]
    h2h_grid = h2h_df[h2h_visible].copy().replace({np.nan: None})
    h2h_rows_all = h2h_grid.to_dict("records")
    h2h_rows_with_history = h2h_grid[
        h2h_grid["h2h_abs"].fillna(0) >= BA_DISPLAY_MIN_ABS
    ].to_dict("records")

    n_total   = len(h2h_df)
    n_agree   = int((h2h_df["flag_short"] == "★★ AGREE").sum())
    n_h2honly = int((h2h_df["flag_short"] == "⚠ H2H ONLY").sum())
    n_fade    = int((h2h_df["flag_short"] == "⚠ FADE").sum())
    n_avoid   = int((h2h_df["flag_short"] == "AVOID").sum())
    h2h_summary = (
        f"{n_total} matchups · ★★ {n_agree} agree · ⚠ {n_h2honly} H2H-only · "
        f"⚠ {n_fade} fade conflict · {n_avoid} other avoid"
    )

    app = Dash(__name__)
    app.title = f"BTS Dashboard — {slate_date.date()}"
    app.index_string = """<!DOCTYPE html>
<html>
    <head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
        <style>
          .ag-theme-balham {
              --ag-font-size: 11px;
              --ag-cell-horizontal-padding: 4px;
              --ag-grid-size: 3px;
          }
          .ag-theme-balham .ag-cell, .ag-theme-balham .ag-cell-value {
              font-size: 11px; padding-top: 2px !important;
              padding-bottom: 2px !important;
              padding-left: 4px !important; padding-right: 4px !important;
              line-height: 24px;
          }
          .ag-theme-balham .ag-header-cell {
              font-size: 11px; padding-left: 4px !important;
              padding-right: 4px !important;
          }
          .ag-theme-balham .ag-header-cell-text {
              font-size: 11px; white-space: nowrap; overflow: hidden;
              text-overflow: ellipsis;
          }
          .ag-theme-balham .ag-center-header .ag-header-cell-label {
              justify-content: center;
          }
        </style>
    </head>
    <body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body>
</html>"""

    picks_tab, model_counts = _build_picks_tab(
        picks_rows, app=app, dag=dag, html=html, dcc=dcc,
        Input=Input, Output=Output,
    )
    picks_tab_label_total = sum(model_counts.values())

    h2h_tab = html.Div([
        html.P(h2h_summary, style={"color": "#555", "marginTop": "0"}),
        html.Div([
            dcc.Input(id="quick-filter", type="text",
                      placeholder="Search batter or pitcher…", debounce=False,
                      style={"width": "320px", "padding": "8px 12px",
                             "border": "1px solid #ccc", "borderRadius": "6px",
                             "fontSize": "11px", "marginRight": "20px"}),
            dcc.Checklist(id="show-all",
                          options=[{"label": " Show all matchups (incl. <3 H2H ABs)",
                                    "value": "all"}],
                          value=[],
                          style={"display": "inline-flex", "alignItems": "left"}),
            html.Span(id="row-count",
                      style={"marginLeft": "20px", "color": "#777", "fontSize": "11px"}),
        ], style={"display": "flex", "alignItems": "left", "margin": "12px 0"}),
        dag.AgGrid(
            id="h2h-grid",
            columnDefs=h2h_column_defs(),
            rowData=h2h_rows_with_history,
            defaultColDef={"sortable": True, "filter": True, "resizable": True,
                           "minWidth": 40},
            dashGridOptions={
                "animateRows": True,
                "pagination": True,
                "paginationPageSize": 50,
                "rowHeight": 28,
                "headerHeight": 32,
            },
            style={"height": "640px", "width": "100%"},
            className="ag-theme-balham",
        ),
    ])

    tab_children = [
        dcc.Tab(label=f"Picks ({picks_tab_label_total})", value="picks",
                children=picks_tab),
        dcc.Tab(label=f"H2H Context ({n_total})", value="h2h",
                children=h2h_tab),
    ]
    app.layout = html.Div([
        html.H1(f"{title_prefix}BTS Dashboard — {slate_date.date()}",
                style={"marginBottom": "4px"}),
        dcc.Tabs(id="tabs", value="picks", children=tab_children),
    ], style={"fontFamily": "-apple-system, BlinkMacSystemFont, sans-serif",
              "padding": "20px", "color": "#222"})

    @app.callback(
        Output("h2h-grid", "rowData"),
        Output("row-count", "children"),
        Input("show-all", "value"),
    )
    def _toggle(show_all):
        if "all" in (show_all or []):
            return h2h_rows_all, f"{len(h2h_rows_all):,} rows shown"
        return h2h_rows_with_history, f"{len(h2h_rows_with_history):,} rows shown (≥3 H2H ABs)"

    @app.callback(
        Output("h2h-grid", "dashGridOptions"),
        Input("quick-filter", "value"),
    )
    def _quick(text):
        return {
            "animateRows": True, "pagination": True,
            "paginationPageSize": 50, "rowHeight": 28, "headerHeight": 32,
            "quickFilterText": (text or "").strip(),
        }

    # Delayed browser-open — fires 3.5s after we hand control to the server,
    # giving Dash a comfortable margin to bind the port before Chrome tries
    # to connect (avoids the ERR_CONNECTION_REFUSED tab). This is now the
    # ONLY browser-open in the launch chain: run_pipeline.py's delayed open
    # was removed so this Timer fires exactly once, after server startup.
    # app.run() blocks, so we can't open the browser inline beforehand; a
    # daemon Timer ensures we don't block server startup and dies with the
    # process.
    import threading
    url = f"http://127.0.0.1:{port}/"
    # macOS `open` uses the system default browser and reuses an existing
    # window/tab for the URL more reliably than Python's webbrowser module.
    threading.Timer(3.5, lambda: subprocess.call(["open", url])).start()

    print(f"\n  → {url}  (Ctrl-C to stop)\n")
    app.run(host="127.0.0.1", port=port, debug=False)


# ────────────────────────────────────────────────────────────────────────────
# Static HTML fallback (for --no-serve)
# ────────────────────────────────────────────────────────────────────────────
PICKS_COLUMNS_STATIC = [
    ("Conf", 45), ("Rank", 35), ("Matchup", 300), ("Prob", 55), ("L3 BA", 55),
    ("b_xwOBA_50", 75), ("b_xwOBA_Δ", 75), ("bPA", 45), ("BA", 50), ("OPS", 55),
    ("pPA", 45), ("p_CSW", 55), ("p_25", 65), ("p_xwOBA_Δ", 75),
    ("H2H", 55), ("AB", 40), ("vsT", 50),
]
# Plotly Table doesn't support rgba alpha-blends cleanly; use a flat
# pale-yellow approximation of REBUILD_TINT_BG for the static fallback.
REBUILD_TINT_STATIC = "rgb(255,255,225)"


def write_picks_html(picks_rows: list[dict], slate_date: pd.Timestamp,
                     expected: bool) -> Path:
    out_path = HEATMAP_OUT_EXP if expected else HEATMAP_OUT
    headers = [h for h, _ in PICKS_COLUMNS_STATIC]
    widths  = [w for _, w in PICKS_COLUMNS_STATIC]
    n_cols  = len(PICKS_COLUMNS_STATIC)
    # Index of the "Matchup" column — divider text goes here.
    matchup_idx = next(i for i, (h, _) in enumerate(PICKS_COLUMNS_STATIC) if h == "Matchup")

    def _div(text):
        v = [""] * n_cols; v[matchup_idx] = text
        return v, [COLOR_DIVIDER] * n_cols, ["white"] * n_cols

    def _row(r):
        h2h_disp = r["h2h_ba"] if (r.get("h2h_abs") or 0) >= BA_DISPLAY_MIN_ABS else None
        vs_disp = r.get("vs_team_ba")
        rank_bg = REBUILD_TINT_STATIC if r.get("_is_rebuild") else COLOR_WHITE
        label_bg = rank_bg
        # Compose the matchup label from the split fields (the dashboard
        # shows these as separate columns; the static fallback keeps the
        # legacy single-column layout).
        team = r.get("batter_team_abbr") or ""
        label = (
            f"{r['batter_name']} ({team}, {r['hand_label']}) "
            f"vs {r['pitcher_name']}"
        )
        vals = [
            r["conf"], _fmt_int(r["rank"]), label,
            _fmt_ba(r["prob"]),     _fmt_ba(r["l3_ba"]),
            _fmt_ba(r["b_xwoba_50"]), _fmt_signed(r["b_xwoba_d"]),
            _fmt_int(r.get("b_pa_26")),
            _fmt_ba(r["ba_ytd"]),   _fmt_ops(r["ops_ytd"]),
            _fmt_int(r.get("p_pa_26")),
            _fmt_pct(r["p_csw"]),   _fmt_ba(r.get("p_25")),
            _fmt_signed(r["p_xwoba_d"]),
            _fmt_ba(h2h_disp),      _fmt_int(r["h2h_abs"]),
            _fmt_ba(vs_disp),
        ]
        colors = [
            r["_conf_color"], rank_bg, label_bg,
            r["_prob_color"], r["_l3_ba_color"],
            r["_b_xwoba_50_color"], r["_b_xwoba_d_color"],
            COLOR_WHITE,
            r["_ba_ytd_color"], r["_ops_ytd_color"],
            COLOR_WHITE,
            r["_p_csw_color"], r.get("_p_25_color"),
            r["_p_xwoba_d_color"],
            _g_ba(h2h_disp), COLOR_GRAY,
            r.get("_vs_team_ba_color") or _g_ba(vs_disp),
        ]
        fonts = ["black"] * n_cols
        return vals, colors, fonts

    # picks_rows is now the full qualified pool (Dash callback slices per
    # the Top-N control). The static fallback keeps the legacy top-20-per-
    # model snapshot so the file stays reasonably sized.
    STATIC_TOP_N = 20
    prod = sorted(
        [r for r in picks_rows if r["model"].startswith("PRODUCTION")],
        key=lambda r: -(r.get("prob") or 0.0),
    )[:STATIC_TOP_N]
    rebuild = sorted(
        [r for r in picks_rows if r["model"].startswith("REBUILD")],
        key=lambda r: -(r.get("prob") or 0.0),
    )[:STATIC_TOP_N]
    body = []
    body.append(_div(
        f"▼  PRODUCTION TOP {STATIC_TOP_N} — LightGBM, BBE  ({len(prod)} picks)"))
    body.extend(_row(r) for r in prod)
    body.append(_div(
        f"▼  REBUILD TOP {STATIC_TOP_N} — Embedding, 250-PA  ({len(rebuild)} picks)"))
    body.extend(_row(r) for r in rebuild)

    vals_by_col = [[] for _ in range(n_cols)]
    colors_by_col = [[] for _ in range(n_cols)]
    fonts_by_col = [[] for _ in range(n_cols)]
    for vals, colors, fonts in body:
        for ci in range(n_cols):
            vals_by_col[ci].append(vals[ci])
            colors_by_col[ci].append(colors[ci])
            fonts_by_col[ci].append(fonts[ci])

    align = ["left", "left"] + ["left"] * (n_cols - 2)
    fig = go.Figure(data=[go.Table(
        columnwidth=widths,
        header=dict(values=[f"<b>{h}</b>" for h in headers],
                    fill_color="rgb(50,50,50)",
                    font=dict(color="white", size=11),
                    align="left", height=30),
        cells=dict(values=vals_by_col, fill_color=colors_by_col,
                   font=dict(color=fonts_by_col, size=11),
                   align=align, height=22),
    )])
    title_prefix = "EXPECTED — " if expected else ""
    fig.update_layout(
        title=dict(
            text=(f"{title_prefix}BTS Picks — {slate_date.date()}<br>"
                  f"<span style='font-size:10px;color:#555'>"
                  f"Production (LightGBM, BBE) vs Rebuild (Embedding, 250-PA) · "
                  f"universal scale: blue = best, red = worst</span>"),
            x=0.5, xanchor="left", font={"size": 11},
        ),
        height=130 + 22 * len(body),
        margin=dict(l=8, r=8, t=80, b=20),
        paper_bgcolor="white",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_path, include_plotlyjs="cdn", full_html=True)
    return out_path


def write_h2h_html(h2h_df: pd.DataFrame, slate_date: pd.Timestamp,
                   expected: bool) -> Path:
    out_path = H2H_OUT_EXP if expected else H2H_OUT
    cols = [
        ("Flag",        h2h_df["flag_short"].astype(str).tolist()),
        ("Batter",      h2h_df["batter_name"].astype(str).tolist()),
        ("Team",        h2h_df["batter_team"].astype(str).tolist()),
        ("Pitcher",     h2h_df["pitcher_name"].astype(str).tolist()),
        ("H2H BA",      [_fmt_ba(v)  for v in h2h_df["h2h_ba"]]),
        ("H2H ABs",     [_fmt_int(v) for v in h2h_df["h2h_abs"]]),
        ("H2H Hits",    [_fmt_int(v) for v in h2h_df["h2h_hits"]]),
        ("H2H Ks",      [_fmt_int(v) for v in h2h_df["h2h_ks"]]),
        ("Model Prob",  [_fmt_ba(v)  for v in h2h_df["hit_probability"]]),
        ("Model Rank",  [_fmt_int(v) for v in h2h_df["model_rank"]]),
        ("vs Team BA",  [_fmt_ba(v)  for v in h2h_df["vs_team_ba"]]),
        ("vs Team ABs", [_fmt_int(v) for v in h2h_df["vs_team_abs"]]),
    ]
    fig = go.Figure(data=[go.Table(
        header=dict(values=[f"<b>{h}</b>" for h, _ in cols],
                    fill_color="rgb(50,50,50)",
                    font=dict(color="white", size=11),
                    align="left"),
        cells=dict(values=[v for _, v in cols],
                   fill_color="white",
                   font=dict(color="black", size=11),
                   align="left", height=22),
    )])
    title_prefix = "EXPECTED — " if expected else ""
    fig.update_layout(
        title=dict(
            text=f"{title_prefix}H2H Context — {slate_date.date()}",
            x=0.5, xanchor="left", font={"size": 11},
        ),
        height=120 + 22 * min(len(h2h_df), 200),
        margin=dict(l=8, r=8, t=60, b=20),
        paper_bgcolor="white",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_path, include_plotlyjs="cdn", full_html=True)
    return out_path


# ────────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────────
# ────────────────────────────────────────────────────────────────────────────
# Console picks summary — invoked via --console-picks / --console
# ────────────────────────────────────────────────────────────────────────────
# --sort column aliases → internal row-dict keys. Display names from the
# picks grid map to the keys build_picks_rows / filter_picks stamp on
# each row. `agree` routes to the numeric consensus count (_consensus)
# rather than the "N/M" string so it sorts numerically.
_CONSOLE_SORT_ALIASES = {
    "h2h_abs": "h2h_abs",
    "h2h":     "h2h_ba",
    "park":    "park_ba",
    "b_l3":    "l3_ba",
    "p_25":    "p_25",
    "p_25d":   "p_25_d",
    "ops":     "ops_ytd",
    "ba":      "ba_ytd",
    "xba":     "xba_ytd",
    "woba":    "woba_ytd",
    "xwoba":   "xwoba_ytd",
    "12pa":    "b_xwoba_12",
    "12d":     "b_xwoba_12_d",
    "20pa":    "b_xwoba_20",
    "20d":     "b_xwoba_20_d",
    "prob":    "prob",
    "agree":   "_consensus",
    "delta":   "b_xwoba_d",
    "b_delta": "b_xwoba_d",
    "p_delta": "p_xwoba_d",
}


def parse_sort_spec(spec: str) -> list[tuple[str, str]]:
    """Parse a --sort string into [(row_key, direction), ...].

    Accepts comma-separated `col[:dir]` tokens; `col` is a display alias
    (see _CONSOLE_SORT_ALIASES) or a raw row-dict key. `dir` is asc/desc
    (default desc — these are ranking columns, highest-first is the norm).

    Raises ValueError on an unknown column or a bad direction.
    """
    specs: list[tuple[str, str]] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            col, _, direction = token.partition(":")
            col, direction = col.strip(), direction.strip().lower()
        else:
            col, direction = token, "desc"
        if direction not in ("asc", "desc"):
            raise ValueError(
                f"bad sort direction {direction!r} in {token!r} "
                f"(use :asc or :desc)")
        key = _CONSOLE_SORT_ALIASES.get(col, col)
        specs.append((key, direction))
    if not specs:
        raise ValueError("empty --sort spec")
    return specs


def _console_sort_rows(rows: list[dict],
                       specs: list[tuple[str, str]]) -> list[dict]:
    """Stable multi-key sort of filtered picks rows by `specs`.

    All documented sort columns are numeric; missing / NaN values sort
    LAST regardless of direction. A column that isn't present on the
    rows (or is non-numeric) is treated as all-equal so it leaves the
    order untouched rather than erroring."""
    def keyfn(r: dict):
        parts = []
        for key, direction in specs:
            v = r.get(key)
            if v is None or (isinstance(v, float) and v != v):
                parts.append((1, 0.0))          # missing → always last
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                parts.append((0, 0.0))          # non-numeric → no-op
                continue
            parts.append((0, -fv if direction == "desc" else fv))
        return tuple(parts)
    return sorted(rows, key=keyfn)


def _print_console_picks(picks_rows: list[dict],
                          slate_date,
                          expected: bool,
                          *,
                          top_n: str = "10",
                          team: str = "",
                          model_filter: str = "all",
                          pitcher_target: str = "target",
                          compact: bool = True,
                          cap_rows: int | None = 10,
                          sort_specs: list[tuple[str, str]] | None = None) -> None:
    """Print the dashboard's Picks tab as a stdout table.

    Used by both `--console-picks` (run_pipeline.py --predict-only;
    defaults match that flow exactly: top_n=10, target-only, compact,
    capped at 10 rows) and `--console` (interactive ad-hoc usage with
    user-supplied filters).

    Args:
        picks_rows: row dicts from build_picks_rows for each loaded model.
        slate_date / expected: stamped on the subtitle.
        top_n: per-pool cap passed straight through to filter_picks.
            Accepts "all" or a numeric string.
        team: team abbreviation filter, "" for all.
        model_filter: model_short label, group key, or "all".
        pitcher_target: PxQ gate ("all" / "target" / "target_opp" /
            "exclude_avoid").
        compact: True → one row per batter, False → one row per pool×batter.
        cap_rows: hard cap on the final output (after filter_picks
            sort). None means show every row that survived the filters.
    """
    pools = build_master_pools(picks_rows)
    rows, summary = filter_picks(
        pools,
        top_n=top_n,
        team=team,
        time_value=0,
        model_filter=model_filter,
        pitcher_target=pitcher_target,
        compact=compact,
    )

    # Elite overlap (STEP 5): how many ★-elite batters are anywhere on
    # today's slate, and how many of those also land in the model
    # consensus top-5 (the highest-confidence tier = elite ∩ consensus).
    # Consensus top-5 is computed globally (all models, no team/PxQ gate)
    # so the count is stable regardless of this view's active filters.
    elite_bids = {r["batter_id"] for r in picks_rows if r.get("elite")}
    cons5, _ = filter_picks(
        pools, top_n="5", team="", time_value=0,
        model_filter="all", pitcher_target="all", compact=True,
    )
    elite_in_cons5 = {r["batter_id"] for r in cons5 if r.get("elite")}
    elite_line = (f"elite batters on slate: {len(elite_bids)} "
                  f"({len(elite_in_cons5)} in consensus top-5)")
    # Custom --sort re-orders the FILTERED candidate set before the
    # display cap, so the user sees the top cap_rows by THEIR ordering
    # (filter_picks' own consensus→prob sort is the default when no
    # sort_specs is given).
    if sort_specs:
        rows = _console_sort_rows(rows, sort_specs)
    if cap_rows is not None:
        rows = rows[:cap_rows]

    # Title pieces — humanize the filter selections so the header
    # actually describes the table being shown.
    top_n_str = "Top all" if str(top_n).lower() == "all" else f"Top {top_n}"
    if cap_rows is not None and str(top_n).lower() != "all":
        top_n_str = f"Top {cap_rows}"
    target_label = {
        "all":            "All targets",
        "target":         "Target only",
        "target_opp":     "Target+Opp only",
        "exclude_avoid":  "Exclude Avoid",
    }.get(pitcher_target, pitcher_target)
    team_label  = f"Team {team}" if team else "All teams"
    model_label = "All models" if model_filter == "all" else f"Model {model_filter}"
    sort_label = (" · sort " + ",".join(f"{k}:{d}" for k, d in sort_specs)
                  if sort_specs else "")
    title = (f"CONSENSUS PICKS — {top_n_str} · {target_label} · {team_label} · "
             f"{model_label}{sort_label}")
    subtitle = (f"Slate {pd.Timestamp(slate_date).date()}"
                + ("  (expected lineups)" if expected else "")
                + f" · {summary}")

    # Column layout — mirrors the dashboard's Picks tab in the same
    # left-to-right order:
    #   # | Time | Prob | Agree |
    #   Batter (Team) | H/A | Hand | bPA | BA | b_L3 | OPS | b_Δ |
    #   PxQ |
    #   Pitcher (Team) | pPA | p_CSW | p_25 | p_Δ |
    #   H2H | AB | vsT
    # "Model" + "50 xwOBA" are omitted (compact mode picks one model
    # per batter; b_Δ already conveys the recent-vs-baseline trend).
    # bPA / pPA = 2026 regular-season PA totals (sample-size flags).
    HEADERS = [
        ("#",        2, ">"),
        ("Time",     8, "<"),
        ("Prob",     4, ">"),
        ("Agree",    5, ">"),
        ("Batter (Team)", 24, "<"),
        ("★",        1, "<"),
        ("H/A",      3, "<"),
        ("Hand",     7, "<"),
        ("bPA",      4, ">"),
        ("BA",       4, ">"),
        ("b_L3",     4, ">"),
        ("OPS",      5, ">"),
        ("b_Δ",      6, ">"),
        ("PxQ",      6, ">"),
        ("Pitcher (Team)", 24, "<"),
        ("pPA",      4, ">"),
        ("p_CSW",    5, ">"),
        ("p_25",     5, ">"),
        ("p_Δ",      6, ">"),
        ("H2H",      4, ">"),
        ("AB",       3, ">"),
        ("vsT",      4, ">"),
    ]

    def _cell(value: str, width: int, align: str) -> str:
        spec = f"{{:{align}{width}}}"
        return spec.format((value or "")[:width])

    def _hdr() -> str:
        return "  " + "  ".join(_cell(h, w, a) for h, w, a in HEADERS)

    def _row(i: int, r: dict) -> str:
        # Compose Batter (Team) and Pitcher (Team) labels.
        bn = r.get("batter_name") or ""
        bt = r.get("batter_team_abbr") or ""
        batter = f"{bn} ({bt})" if bt else bn
        # pitcher_name already carries team inline as "Name (TEAM)"
        pitcher = r.get("pitcher_name") or ""
        # H2H suppression: dashboard hides the BA when AB count is
        # below BA_DISPLAY_MIN_ABS; the row dict already nulled h2h_ba
        # in that case.
        # Values are positional — same left-to-right order as HEADERS
        # (including the ★ elite cell after Batter) — then zipped so the
        # layout stays correct if a column is added/removed.
        values = [
            str(i),
            r.get("game_time_mt") or "",
            _fmt_ba(r.get("prob")),
            r.get("agree") or "—",
            batter,
            "★" if r.get("elite") else "",
            r.get("home_away") or "—",
            r.get("hand_label") or "",
            _fmt_int(r.get("b_pa_26")),
            _fmt_ba(r.get("ba_ytd")),
            _fmt_ba(r.get("l3_ba")),
            _fmt_ops(r.get("ops_ytd")),
            _fmt_signed(r.get("b_xwoba_d")),
            r.get("pxq_disp") or r.get("pxq") or "—",
            pitcher,
            _fmt_int(r.get("p_pa_26")),
            _fmt_pct(r.get("p_csw")),
            _fmt_ba(r.get("p_25")),
            _fmt_signed(r.get("p_xwoba_d")),
            _fmt_ba(r.get("h2h_ba")),
            _fmt_int(r.get("h2h_abs")),
            _fmt_ba(r.get("vs_team_ba")),
        ]
        return "  " + "  ".join(
            _cell(v, w, a) for v, (_h, w, a) in zip(values, HEADERS))

    total_width = len(_hdr())

    print()
    print("=" * total_width)
    print(f"  {title}")
    print(f"  {subtitle}")
    print(f"  {elite_line}")
    print("=" * total_width)
    if not rows:
        print("  (no picks match these filters)")
        print("=" * total_width)
        return
    print(_hdr())
    print("  " + "-" * (total_width - 2))
    for i, r in enumerate(rows, 1):
        print(_row(i, r))
    print("=" * total_width)


# ────────────────────────────────────────────────────────────────────────────
# Standalone tests for filter_picks() — invoked via --test
# ────────────────────────────────────────────────────────────────────────────
def _build_test_fixture() -> dict[str, tuple[dict, ...]]:
    """Synthetic master_pools with deterministic, hand-pickable rows.

    Layout:
      - N pools (one per POOL_ORDER label, len(POOL_ORDER)), 10 rows each.
      - 30 unique batter_ids, recycled across pools so cross-pool
        consensus is testable.
      - Batter teams cycle through PHI / KC / NYY (bid % 5 → bucket).
      - PxQ tag rotates per pool so every tag (TGT/OPP/CAU/AVD/None)
        is represented.
      - Game times split into early (1:00 PM) and late (5:00 PM)
        buckets so the time filter has something to gate.
      - prob within each pool decreases monotonically with rank.
    """
    EARLY_TS = 1_779_316_800   # nominal "early game" timestamp
    LATE_TS  = 1_779_320_000   # nominal "late game" timestamp
    # One tag per pool in POOL_ORDER (LGBM-OPT, LGBM-26, P3-OPT, Rebuild).
    # LGBM-OPT must stay TGT (T7 asserts lgbm_opt + target keeps its rows);
    # including AVD lets T5b exercise exclude_avoid. Modulo-indexed so it
    # survives future pool-count changes.
    PXQ_BY_POOL = ["TGT", "OPP", "CAU", "AVD"]
    TEAMS = ["PHI", "KC", "NYY", "ATL", "SF"]
    rows: list[dict] = []
    for pool_idx, model_short in enumerate(POOL_ORDER):
        for rank in range(10):
            bid = 1000 + ((pool_idx * 3 + rank) % 30)
            rows.append({
                "model_short": model_short,
                "batter_id": bid,
                "batter_name": f"Batter {bid}",
                "batter_team_abbr": TEAMS[bid % len(TEAMS)],
                "prob": (10 - rank) / 10.0,
                "pxq": PXQ_BY_POOL[pool_idx % len(PXQ_BY_POOL)],
                "_game_time_ts": EARLY_TS if rank < 5 else LATE_TS,
                "game_time_mt": "1:00 PM" if rank < 5 else "5:00 PM",
                "rank": rank + 1,  # cosmetic; filter must NOT trust it
            })
    return build_master_pools(rows)


def _run_filter_tests() -> int:
    """Exercise filter_picks() against the synthetic fixture. Returns
    0 on success, 1 if any assertion fails. Prints a one-line OK / FAIL
    per scenario so the user can eyeball results."""
    pools = _build_test_fixture()
    expected_pools = len(POOL_ORDER)
    assert len(pools) == expected_pools, (
        f"fixture has {len(pools)} pools, want {expected_pools}"
    )

    failures: list[str] = []

    def check(label: str, cond: bool, detail: str = "") -> None:
        tag = "OK  " if cond else "FAIL"
        print(f"  {tag}  {label}" + (f"  ({detail})" if detail else ""))
        if not cond:
            failures.append(label)

    # T1. top_n=5, all defaults, compact OFF → exactly N × 5 rows where
    # N = len(POOL_ORDER).
    rows, _ = filter_picks(pools, top_n="5", team="", time_value=0,
                            model_filter="all", pitcher_target="all",
                            compact=False)
    expected_t1 = expected_pools * 5
    check(f"T1  top_n=5 compact=OFF → {expected_t1} rows",
          len(rows) == expected_t1, f"got {len(rows)}")

    # T1b. Same but compact ON → unique batters (≤ 45).
    rows, _ = filter_picks(pools, top_n="5", team="", time_value=0,
                            model_filter="all", pitcher_target="all",
                            compact=True)
    unique = len({r["batter_id"] for r in rows})
    check("T1b top_n=5 compact=ON  → 1 row per batter",
          len(rows) == unique and len(rows) <= expected_t1,
          f"rows={len(rows)}  unique={unique}")

    # T2. model_filter='LGBM-OPT' → only LGBM-OPT rows (single-pool
    # exact-match filter, post-pare to 3 models).
    rows, _ = filter_picks(pools, top_n="10", team="", time_value=0,
                            model_filter="LGBM-OPT", pitcher_target="all",
                            compact=False)
    pools_seen = {r["model_short"] for r in rows}
    check("T2  model_filter='LGBM-OPT' → only LGBM-OPT rows",
          pools_seen == {"LGBM-OPT"}, f"pools_seen={pools_seen}")

    # T3. model_filter='rebuild' (group containing the Rebuild pool only).
    rows, _ = filter_picks(pools, top_n="10", team="", time_value=0,
                            model_filter="rebuild", pitcher_target="all",
                            compact=False)
    pools_seen = {r["model_short"] for r in rows}
    expected_rebuild = MODEL_GROUPS["rebuild"]
    check("T3  model_filter='rebuild' → Rebuild pool only",
          pools_seen.issubset(expected_rebuild),
          f"pools_seen={pools_seen}")

    # T4. team='PHI' → only PHI batters (regardless of rank).
    rows, _ = filter_picks(pools, top_n="10", team="PHI", time_value=0,
                            model_filter="all", pitcher_target="all",
                            compact=False)
    teams_seen = {r["batter_team_abbr"] for r in rows}
    check("T4  team='PHI' → only PHI batters",
          teams_seen == {"PHI"} or not rows,
          f"teams_seen={teams_seen}")

    # T5. pitcher_target='target' → only TGT tags.
    rows, _ = filter_picks(pools, top_n="10", team="", time_value=0,
                            model_filter="all", pitcher_target="target",
                            compact=False)
    tags_seen = {r.get("pxq") for r in rows}
    check("T5  pitcher_target='target' → only TGT rows",
          tags_seen == {"TGT"} or not rows,
          f"tags_seen={tags_seen}")

    # T5b. pitcher_target='exclude_avoid' → no AVD tags present.
    rows, _ = filter_picks(pools, top_n="10", team="", time_value=0,
                            model_filter="all", pitcher_target="exclude_avoid",
                            compact=False)
    tags_seen = {r.get("pxq") for r in rows}
    check("T5b pitcher_target='exclude_avoid' → AVD absent",
          "AVD" not in tags_seen, f"tags_seen={tags_seen}")

    # T5c. STALE / DL pitchers must be excluded from every non-"all"
    # pitcher_target filter (target / target_opp / exclude_avoid),
    # regardless of how their underlying classification would have
    # tagged them. Inject a STALE row + a DL row into a fresh fixture.
    stale_pools = {pool: list(rows_) for pool, rows_ in pools.items()}
    stale_pools["LGBM-OPT"] = list(stale_pools["LGBM-OPT"]) + [{
        "model_short": "LGBM-OPT", "batter_id": 9991,
        "batter_name": "Stale Batter", "batter_team_abbr": "STL",
        "prob": 0.99, "pxq": "STALE",
        "_game_time_ts": 1_779_316_800, "game_time_mt": "1:00 PM",
        "rank": 99,
    }, {
        "model_short": "LGBM-OPT", "batter_id": 9992,
        "batter_name": "DL Batter", "batter_team_abbr": "STL",
        "prob": 0.98, "pxq": "DL",
        "_game_time_ts": 1_779_316_800, "game_time_mt": "1:00 PM",
        "rank": 100,
    }]
    # Re-sort the LGBM-OPT pool by prob so the new rows land in top-N.
    stale_pools["LGBM-OPT"].sort(key=lambda r: r["prob"], reverse=True)
    for pt in ("target", "target_opp", "exclude_avoid"):
        rows, _ = filter_picks(stale_pools, top_n="all", team="",
                                time_value=0, model_filter="all",
                                pitcher_target=pt, compact=False)
        tags_seen = {r.get("pxq") for r in rows}
        check(f"T5c STALE/DL excluded under pitcher_target='{pt}'",
              "STALE" not in tags_seen and "DL" not in tags_seen,
              f"tags_seen={tags_seen}")

    # T6. Time cutoff excludes early games.
    LATE_TS = 1_779_318_000  # between early (1779316800) and late (1779320000)
    rows, _ = filter_picks(pools, top_n="all", team="", time_value=LATE_TS,
                            model_filter="all", pitcher_target="all",
                            compact=False)
    bad = [r for r in rows if (r.get("_game_time_ts") or 0) < LATE_TS]
    check("T6  time cutoff → no rows before cutoff",
          not bad, f"{len(bad)} early rows leaked")

    # T7. Spec example combo: top_n=5 + PHI + TARGET + lgbm_opt group.
    rows, _ = filter_picks(pools, top_n="5", team="PHI", time_value=0,
                            model_filter="lgbm_opt", pitcher_target="target",
                            compact=True)
    teams_seen = {r["batter_team_abbr"] for r in rows}
    tags_seen = {r.get("pxq") for r in rows}
    pools_seen = {r["model_short"] for r in rows}
    combo_ok = (not rows) or (
        teams_seen == {"PHI"} and tags_seen == {"TGT"}
        and pools_seen.issubset(MODEL_GROUPS["lgbm_opt"])
    )
    check("T7  combo (PHI + TARGET + lgbm_opt + top_n=5)",
          combo_ok,
          f"teams={teams_seen}  tags={tags_seen}  pools={pools_seen}")

    # T8. Determinism: same inputs → identical output.
    args = dict(top_n="10", team="", time_value=0,
                model_filter="all", pitcher_target="all", compact=True)
    r1, s1 = filter_picks(pools, **args)
    r2, s2 = filter_picks(pools, **args)
    check("T8  deterministic (same inputs ⇒ same outputs)",
          r1 == r2 and s1 == s2)

    # T9. Per-pool independence: a batter at LGBM-OPT rank #1 should NOT
    # automatically be in P3-OPT's top-5 — each pool slices on its own
    # prob ordering.
    lgbm_top5_bids = {r["batter_id"] for r in pools["LGBM-OPT"][:5]}
    p3opt_top5_bids = {r["batter_id"] for r in pools["P3-OPT"][:5]}
    rows, _ = filter_picks(pools, top_n="5", team="", time_value=0,
                            model_filter="all", pitcher_target="all",
                            compact=False)
    emitted = {(r["model_short"], r["batter_id"]) for r in rows}
    for bid in lgbm_top5_bids - p3opt_top5_bids:
        check(f"T9  per-pool slice independence (bid {bid})",
              ("LGBM-OPT", bid) in emitted and ("P3-OPT", bid) not in emitted,
              "LGBM-OPT row present, P3-OPT row absent")

    print()
    if failures:
        print(f"{len(failures)} TEST(S) FAILED:")
        for name in failures:
            print(f"  - {name}")
        return 1
    print(f"ALL FILTER TESTS PASSED")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--expected", action="store_true",
                   help="Use mlbStats_predict_expected.parquet for the slate.")
    p.add_argument("--no-serve", action="store_true",
                   help="Write static HTML only, skip the Dash server.")
    p.add_argument("--no-open", action="store_true",
                   help="Skip the browser launch (only relevant with --no-serve).")
    p.add_argument("--port", type=int, default=None,
                   help="Port for the Dash app. Defaults to 8000 for the "
                        "regular slate and 8001 for --expected, so both can "
                        "be served at the same time.")
    p.add_argument("--test", action="store_true",
                   help="Run filter_picks() against synthetic fixtures and "
                        "exit. No data load, no Dash, no network — just "
                        "deterministic assertions.")
    p.add_argument("--console-picks", action="store_true",
                   help="Print the consensus Top-10 TGT-only picks to stdout "
                        "(after data build, before the Dash server / static "
                        "HTML branch). Used by run_pipeline.py --predict-only.")
    # --console = configurable variant of --console-picks. Honors the
    # same filter args the Dash UI exposes (--model / --top-n / --team /
    # --target) and exits after printing. No browser, no Dash server.
    p.add_argument("--console", action="store_true",
                   help="Print the filtered picks grid to stdout and exit. "
                        "Honors --model / --top-n / --team / --target. "
                        "Skips the Dash server entirely.")
    p.add_argument("--model", default="all",
                   help="Model filter for --console. Accepts a pool label "
                        "('LGBM-OPT' / 'P3-OPT' / 'Rebuild') or a group "
                        "key ('lgbm_opt' / 'p3_opt' / 'rebuild') or 'all'. "
                        "Default: all.")
    p.add_argument("--top-n", default="5",
                   help="Per-pool cap + final row cap for --console "
                        "(default 5). Accepts an integer or 'all'.")
    p.add_argument("--team", default="",
                   help="Team abbreviation filter for --console (e.g. PHI). "
                        "Default: all teams.")
    p.add_argument("--target", default="all",
                   choices=("all", "target", "target_opp", "exclude_avoid"),
                   help="PxQ filter for --console. Default: all.")
    p.add_argument("--sort", default=None,
                   help="--console sort order: comma-separated col[:asc|:desc] "
                        "(default :desc). Columns: h2h_abs, h2h, b_l3, p_l3, "
                        "ops, ba, prob, agree, delta/b_delta, p_delta (or any "
                        "raw row key). E.g. 'h2h_abs:desc,b_l3:desc'. "
                        "Default (omitted): consensus desc, prob desc.")
    args = p.parse_args()

    # Resolve the default port from the mode so the regular slate (8000) and
    # the --expected slate (8001) bind different ports and can be served
    # simultaneously. An explicit --port always wins.
    if args.port is None:
        args.port = 8001 if args.expected else 8000

    if args.test:
        return _run_filter_tests()

    t0 = time.time()

    # PARED-DOWN 3-MODEL DASHBOARD. Loads exactly three any-hit pools:
    #   1. LGBM-OPT  (data/hit_predictions_opt_anyhit.csv)
    #   2. P3-OPT    (data/hit_predictions_phase3_opt.csv)
    #   3. Rebuild   (data/hit_predictions_rebuild_v2_anyhit.csv → v2r_a)
    # The other 9 legacy pools (PROD/REB/v1*/v2*/P3) are NOT loaded,
    # even if their CSVs are still on disk. Each pool is gated on its
    # own CSV — a missing artifact for one model never blocks the others.
    opt_lgbm_rows: list[dict] = []
    opt_26_rows:   list[dict] = []
    opt_p3_rows:   list[dict] = []
    v2r_a_rows:    list[dict] = []
    # Canonical slate date from today's schedule. EVERY model CSV is sliced
    # to this date, so a model that failed to regenerate today (leaving a
    # prior-day CSV on disk, e.g. an un-retrained rebuild model) drops to
    # zero rows here instead of injecting yesterday's batters into today's
    # picks. Falls back (None) to each file's own max date when the
    # schedule file is unavailable.
    canonical_slate = _canonical_slate_date()
    if canonical_slate is not None:
        print(f"[dashboard] canonical slate (schedule_today): {canonical_slate.date()}")
    slate_date: pd.Timestamp | None = canonical_slate

    if LGBM_OPT_PREDS_CSV.exists():
        try:
            optl_top, optl_empty, optl_slate = _load_predictions(
                prod_path=LGBM_OPT_PREDS_CSV,
                rebuild_path=Path("/__nonexistent__"),
                slate_date=canonical_slate,
            )
            slate_date = slate_date or optl_slate
            print(f"[dashboard] LGBM-OPT slate={optl_slate.date()} "
                  f"rows={len(optl_top)}")
            if len(optl_top) == 0:
                print("[dashboard] LGBM-OPT: 0 rows on canonical slate — "
                      "stale/missing CSV, skipped")
            else:
                opt_lgbm_rows = build_picks_rows(
                    optl_top, optl_empty, optl_slate, args.expected,
                    target="any-hit", prod_short="LGBM-OPT",
                )
                print(f"[dashboard] {len(opt_lgbm_rows)} LGBM-OPT pick rows built")
        except Exception as e:
            print(f"[dashboard] LGBM-OPT picks build failed: {e}")

    # LGBM-26 — same single-CSV / hit_probability shape as LGBM-OPT.
    if OPT_26_PREDS_CSV.exists():
        try:
            o26_top, o26_empty, o26_slate = _load_predictions(
                prod_path=OPT_26_PREDS_CSV,
                rebuild_path=Path("/__nonexistent__"),
                slate_date=canonical_slate,
            )
            slate_date = slate_date or o26_slate
            print(f"[dashboard] LGBM-26 slate={o26_slate.date()} "
                  f"rows={len(o26_top)}")
            if len(o26_top) == 0:
                print("[dashboard] LGBM-26: 0 rows on canonical slate — "
                      "stale/missing CSV, skipped")
            else:
                opt_26_rows = build_picks_rows(
                    o26_top, o26_empty, o26_slate, args.expected,
                    target="any-hit", prod_short="LGBM-26",
                )
                print(f"[dashboard] {len(opt_26_rows)} LGBM-26 pick rows built")
        except Exception as e:
            print(f"[dashboard] LGBM-26 picks build failed: {e}")

    if PHASE3_OPT_PREDS_CSV.exists():
        try:
            optp_top, optp_empty, optp_slate = _load_phase3_predictions(
                PHASE3_OPT_PREDS_CSV, slate_date=canonical_slate,
            )
            slate_date = slate_date or optp_slate
            print(f"[dashboard] P3-OPT slate={optp_slate.date()} "
                  f"rows={len(optp_top)}")
            if len(optp_top) == 0:
                print("[dashboard] P3-OPT: 0 rows on canonical slate — "
                      "stale/missing CSV, skipped")
            else:
                opt_p3_rows = build_picks_rows(
                    optp_top, optp_empty, optp_slate, args.expected,
                    target="any-hit", prod_short="P3-OPT",
                )
                print(f"[dashboard] {len(opt_p3_rows)} P3-OPT pick rows built")
        except Exception as e:
            print(f"[dashboard] P3-OPT picks build failed: {e}")

    # v2r_a uses the rebuild-side any-hit CSV (`pred` column). Same
    # single-CSV shape as Phase 3 → load via _load_phase3_predictions.
    if V2_ANYHIT_REB_CSV.exists():
        try:
            v2r_top, v2r_empty, v2r_slate = _load_phase3_predictions(
                V2_ANYHIT_REB_CSV, slate_date=canonical_slate,
            )
            slate_date = slate_date or v2r_slate
            print(f"[dashboard] v2r_a slate={v2r_slate.date()} "
                  f"rows={len(v2r_top)}")
            if len(v2r_top) == 0:
                print("[dashboard] v2r_a (Rebuild): 0 rows on canonical slate — "
                      "stale/missing CSV, skipped (retrain rebuild_v2 + re-run "
                      "predict_hits_rebuild_v2 to refresh)")
            else:
                v2r_a_rows = build_picks_rows(
                    v2r_top, v2r_empty, v2r_slate, args.expected,
                    target="any-hit", prod_short="Rebuild",
                )
                print(f"[dashboard] {len(v2r_a_rows)} v2r_a (Rebuild) pick rows built")
        except Exception as e:
            print(f"[dashboard] v2r_a picks build failed: {e}")

    if slate_date is None:
        print("Error: no model CSVs found — run predict_hits_opt.py and "
              "predict_hits_rebuild_v2.py first.", file=sys.stderr)
        return 1

    picks_rows = opt_lgbm_rows + opt_26_rows + opt_p3_rows + v2r_a_rows

    # Stamp Mountain-Time game start on every pick row. One statsapi
    # call per dashboard launch; falls back to no Time column data if
    # the API is unreachable.
    game_times = fetch_game_times_mt(slate_date)
    print(f"[dashboard] fetched start times for {len(game_times)} games")
    for r in picks_rows:
        gid = r.get("game_id")
        if gid is not None and gid in game_times:
            label, ts = game_times[gid]
            r["game_time_mt"] = label
            r["_game_time_ts"] = ts
        else:
            r["game_time_mt"] = ""
            r["_game_time_ts"] = None

    # Pitcher exploitability classification (PxQ). The four labels come
    # from the trajectory of each pitcher's 25 / 50 / 100 / 150 PA
    # xwOBA-allowed (see classify_pitcher_trajectory):
    #   TGT  — getting more hittable / consistently hittable across windows
    #   OPP  — one good recent start but hittable overall
    #   CAU  — improving / one bad recent start but solid overall
    #   AVD  — dominant or locking in across windows
    #   AVD  — all three below mean (dominant on every horizon)
    #   None — mixed signal that doesn't match any of the above
    print("[dashboard] computing pitcher exploitability (PxQ)")

    # Slate cohort comes from the SHARED resolve_slate_cohort helper —
    # union of pitcher_ids in mlbStats_predict.parquet AND
    # mlbStats_predict_expected.parquet for the slate date. Union'd
    # with the picks_rows starters as a safety net so every pitcher
    # we'll render gets a tag even if the predict frames are
    # degenerate. Identical helper call as pitcher_landscape →
    # identical cohort → identical slate means → identical PxQ.
    from feature_helpers import (
        resolve_slate_cohort,
        pitcher_stale_status_map,
        latest_pitcher_xwoba,
        compute_slate_pxq,
    )
    canonical_cohort = resolve_slate_cohort(slate_date)
    picks_starters = {
        int(r["starter_id"]) for r in picks_rows if r.get("starter_id")
    }
    slate_starter_ids = canonical_cohort | picks_starters
    print(f"[pxq] slate cohort: {len(slate_starter_ids)} starters "
          f"(resolve_slate_cohort={len(canonical_cohort)} ∪ "
          f"picks_rows={len(picks_starters)})")

    # Recency overlay must precede PxQ so STALE / DL pitchers are
    # excluded from the slate-average computation.
    stale_by_pid: dict[int, str] = {}
    if slate_starter_ids and MLBSTATS_PATH.exists():
        ml_recency = pd.read_parquet(
            MLBSTATS_PATH,
            columns=["pitcher_id", "game_id", "game_date", "event",
                     "home_starter_id", "away_starter_id"],
        )
        stale_by_pid = pitcher_stale_status_map(
            ml_recency, slate_starter_ids, slate_date,
        )
        n_stale = sum(1 for v in stale_by_pid.values() if v == "STALE")
        n_dl    = sum(1 for v in stale_by_pid.values() if v == "DL")
        print(f"[pxq] recency overlay: {n_stale} STALE, {n_dl} DL "
              f"(of {len(slate_starter_ids)} starters)")

    pxq_by_pid: dict[int, str | None] = {}
    pattern_by_pid: dict[int, str | None] = {}
    if slate_starter_ids:
        sc_xwoba = pd.read_parquet(
            DATA_DIR / "statcast_raw.parquet",
            columns=["game_pk", "game_date", "at_bat_number", "pitcher",
                     "events", "woba_value", "woba_denom",
                     "estimated_woba_using_speedangle"],
        )
        # Trajectory classifier needs all four PA windows (25/50/100/150).
        pit_xwoba = latest_pitcher_xwoba(sc_xwoba, windows=(25, 50, 100, 150))
        pxq_by_pid, pattern_by_pid, means = compute_slate_pxq(
            pit_xwoba, slate_starter_ids, stale_by_pid,
        )
        print(f"[pxq] slate means (FRESH only): "
              f"100={means['m100']:.3f}  150={means['m150']:.3f}  "
              f"(n={means['n_fresh']} of {means['n_cohort']} starters)")

    pxq_counts = {"TGT": 0, "OPP": 0, "CAU": 0, "AVD": 0,
                  "STALE": 0, "DL": 0, "MIX": 0}
    for r in picks_rows:
        sid = r.get("starter_id")
        recency = stale_by_pid.get(sid) if sid is not None else None
        if recency in ("STALE", "DL"):
            tag, pattern = recency, None
        else:
            tag = pxq_by_pid.get(sid) if sid is not None else None
            pattern = pattern_by_pid.get(sid) if sid is not None else None
        r["pxq"] = tag                      # bare tier — drives tint/filter/gating
        r["pxq_pattern"] = pattern
        r["pxq_disp"] = pxq_trajectory_label(tag, pattern)   # "TGT ↘" for display
        pxq_counts[tag if tag else "MIX"] += 1
    print(f"[pxq] picks_rows tagged: {pxq_counts}")

    print("[dashboard] computing H2H matchup table")
    h2h_df = build_h2h_table(slate_date, args.expected)
    print(f"[dashboard] {len(h2h_df)} matchups in H2H table")

    # Always write static HTML fallbacks (mirrors prior behaviour; cheap)
    picks_html = write_picks_html(picks_rows, slate_date, args.expected)
    h2h_html   = write_h2h_html(h2h_df, slate_date, args.expected)
    print(f"[dashboard] wrote {picks_html.relative_to(PROJECT_ROOT)}")
    print(f"[dashboard] wrote {h2h_html.relative_to(PROJECT_ROOT)}")

    elapsed = time.time() - t0
    print(f"[dashboard] data built in {elapsed:.1f}s")

    # Console picks summary — same filter pipeline the Dash UI runs.
    # --console-picks: hardcoded Top-10 TGT-only consensus (used by
    #     run_pipeline.py --predict-only). Emitted before the serve /
    #     static branch so it appears regardless of which mode follows.
    # --console: user-configurable filters via --model / --top-n /
    #     --team / --target. Prints the table and EXITS (no Dash, no
    #     static HTML browser launch).
    if args.console_picks:
        _print_console_picks(picks_rows, slate_date, args.expected)

    if args.console:
        try:
            cap = None if str(args.top_n).lower() == "all" else int(args.top_n)
        except (TypeError, ValueError):
            print(f"Error: --top-n must be an integer or 'all', got {args.top_n!r}",
                  file=sys.stderr)
            return 1
        sort_specs = None
        if args.sort:
            try:
                sort_specs = parse_sort_spec(args.sort)
            except ValueError as e:
                print(f"Error: --sort {e}", file=sys.stderr)
                return 1
        _print_console_picks(
            picks_rows, slate_date, args.expected,
            top_n=str(args.top_n),
            team=args.team or "",
            model_filter=args.model,
            pitcher_target=args.target,
            compact=True,
            cap_rows=cap,
            sort_specs=sort_specs,
        )
        return 0

    if args.no_serve:
        if not args.no_open:
            # `open` respects the system default browser for file paths too.
            subprocess.call(["open", str(picks_html.resolve())])
        return 0

    serve_dash_app(picks_rows, h2h_df, slate_date,
                   expected=args.expected, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
