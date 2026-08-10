#!/usr/bin/env python3
"""
score_predictions.py — Score yesterday's predictions against actual results.

Pulls box scores from the MLB API, compares against saved predictions,
prints a summary, and appends to a running log.

Usage:
    python py/score_predictions.py              # score yesterday
    python py/score_predictions.py 2026-04-03   # score a specific date
"""

import argparse
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import statsapi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
HISTORY_DIR = DATA_DIR / "history"
LOG_PATH = DATA_DIR / "prediction_log.csv"
HIT_PREDICTIONS = DATA_DIR / "hit_predictions.csv"

# Parallel rebuild model (35-feature embedding baseline). Different target:
# the rebuild predicts STARTER-ONLY hits, scored against starter-only ground
# truth from mlbStats.parquet. Scoring runs only when the CSV exists.
REBUILD_PREDICTIONS = DATA_DIR / "hit_predictions_rebuild.csv"
REBUILD_LOG_PATH = DATA_DIR / "prediction_log_rebuild.csv"
MLBSTATS_PATH = DATA_DIR / "mlbStats.parquet"

# v1 (any-hit) parallel paths — scored against ANY-HIT ground truth (≥1 hit
# off any pitcher). Independent log files; nothing here overwrites the
# starter-only logs above.
V1_PREDICTIONS         = DATA_DIR / "hit_predictions_v1.csv"
V1_REBUILD_PREDICTIONS = DATA_DIR / "hit_predictions_rebuild_v1.csv"
V1_LOG_PATH            = DATA_DIR / "prediction_log_v1.csv"
V1_REBUILD_LOG_PATH    = DATA_DIR / "prediction_log_rebuild_v1.csv"

# v2 — 4 CSVs total (2 model families × 2 targets). Each v2 trainer
# writes its own joblib/keras artifact alongside v1's.
V2_STARTER_PROD_CSV    = DATA_DIR / "hit_predictions_v2_starter.csv"
V2_STARTER_REB_CSV     = DATA_DIR / "hit_predictions_rebuild_v2_starter.csv"
V2_ANYHIT_PROD_CSV     = DATA_DIR / "hit_predictions_v2_anyhit.csv"
V2_ANYHIT_REB_CSV      = DATA_DIR / "hit_predictions_rebuild_v2_anyhit.csv"
V2_STARTER_PROD_LOG    = DATA_DIR / "prediction_log_v2_starter.csv"
V2_STARTER_REB_LOG     = DATA_DIR / "prediction_log_rebuild_v2_starter.csv"
V2_ANYHIT_PROD_LOG     = DATA_DIR / "prediction_log_v2_anyhit.csv"
V2_ANYHIT_REB_LOG      = DATA_DIR / "prediction_log_rebuild_v2_anyhit.csv"

# Phase 3 — multi-pathway Keras, any-hit target.
PHASE3_PREDICTIONS = DATA_DIR / "hit_predictions_phase3.csv"
PHASE3_LOG_PATH    = DATA_DIR / "prediction_log_phase3.csv"

# Optuna-optimized any-hit models. LGBM opt produces the v2-style CSV
# (hit_probability column); Phase 3 opt produces the phase3-style CSV
# (pred column). Both are scored against the same any-hit truth.
LGBM_OPT_PREDICTIONS   = DATA_DIR / "hit_predictions_opt_anyhit.csv"
LGBM_OPT_LOG_PATH      = DATA_DIR / "prediction_log_opt_anyhit.csv"
OPT_26_PREDICTIONS     = DATA_DIR / "hit_predictions_opt_26.csv"
OPT_26_LOG_PATH        = DATA_DIR / "prediction_log_opt_26.csv"
PHASE3_OPT_PREDICTIONS = DATA_DIR / "hit_predictions_phase3_opt.csv"
PHASE3_OPT_LOG_PATH    = DATA_DIR / "prediction_log_phase3_opt.csv"
# 5th active model — v1 BA280 variant (single-LGBM v1 trained on entering-BA
# >= .280 rows). hit_probability column, any-hit truth, TERMINAL_TIERS bins.
V1_BA280_PREDICTIONS   = DATA_DIR / "hit_predictions_v1_ba280.csv"
V1_BA280_LOG_PATH      = DATA_DIR / "prediction_log_v1_ba280.csv"

HISTORY_DIR.mkdir(exist_ok=True)

LOG_COLUMNS = [
    "date", "hit_accuracy", "hit_precision", "hit_recall", "hit_auc",
    "top1_hits", "top1_rate",
    "top2_hits", "top2_rate",
    "top3_hits", "top3_rate",
    "top5_hits", "top5_rate",
    "top10_hits", "top10_rate",
    "top20_hits", "top20_rate",
    "top50_hits", "top50_rate",
    "bts_confidence", "slate_mean_prob",
    "notes",
    # Cross-model consensus metrics — populated by score_consensus() after
    # all 4 model logs have been appended. Truth = any-hit (the BTS rule).
    "consensus_n",
    "c4_batters", "c4_hits", "c4_rate",
    "c3_batters", "c3_hits", "c3_rate",
    "c2_batters", "c2_hits", "c2_rate",
    "c1_batters", "c1_hits", "c1_rate",
    "consensus_best_batter", "consensus_best_outcome",
]

# Tier sizes printed in the terminal summary / recorded in prediction_log.csv.
# Kept in sync so the log carries everything the terminal shows.
TERMINAL_TIERS = (1, 2, 3, 5, 10, 20, 50)
LOG_TIERS = TERMINAL_TIERS


# ── MLB API helpers ──────────────────────────────────────────────────


def fetch_game_results(game_id: int) -> dict | None:
    """Fetch box score + linescore for a finished game."""
    try:
        bs = statsapi.get("game_boxscore", {"gamePk": game_id})
        game = statsapi.get("game", {"gamePk": game_id})
        gd = game["gameData"]
        status = gd["status"]["detailedState"]

        if status not in ("Final", "Game Over"):
            return None

        # Batter results: {batter_id: hits}
        batter_hits = {}
        batters_who_played = set()
        for side in ("home", "away"):
            for pid_str, pdata in bs["teams"][side]["players"].items():
                pid = int(pid_str.replace("ID", ""))
                batting = pdata.get("stats", {}).get("batting", {})
                ab = batting.get("atBats", 0)
                if ab > 0 or pdata.get("battingOrder"):
                    batters_who_played.add(pid)
                    batter_hits[pid] = batting.get("hits", 0)

        return {
            "game_id": game_id,
            "home_team": gd["teams"]["home"]["name"],
            "away_team": gd["teams"]["away"]["name"],
            "batter_hits": batter_hits,
            "batters_who_played": batters_who_played,
        }
    except Exception as e:
        print(f"  Warning: failed to fetch game {game_id}: {e}")
        return None


def get_schedule(target_date: str) -> list[dict]:
    """Get all games for a date."""
    r = statsapi.get("schedule", {"sportId": 1, "date": target_date})
    games = []
    for d in r.get("dates", []):
        for g in d.get("games", []):
            games.append({
                "game_id": g["gamePk"],
                "status": g["status"]["detailedState"],
                "home": g["teams"]["home"]["team"]["name"],
                "away": g["teams"]["away"]["team"]["name"],
            })
    return games


# ── Scoring logic ────────────────────────────────────────────────────


def load_starter_hits_truth(target_date: str) -> tuple[dict, set] | None:
    """Build (batter_id -> hits_off_starter) lookup and set of batters who
    played, from mlbStats.parquet for `target_date`.

    Returns None when mlbStats has no rows for that date — caller treats this
    as "daily pipeline hasn't ingested yesterday's events, score later."

    Both production and rebuild now target starter-only hits, so this is the
    single source of truth for both scoring paths.
    """
    if not MLBSTATS_PATH.exists():
        return None
    ml = pd.read_parquet(MLBSTATS_PATH)
    ml["game_date"] = pd.to_datetime(ml["game_date"])
    day = ml[ml["game_date"] == pd.to_datetime(target_date)].copy()
    if day.empty:
        return None
    day["starter_id"] = np.where(
        day["is_home"] == 1, day["away_starter_id"], day["home_starter_id"]
    )
    day["is_vs_starter"] = day["pitcher_id"] == day["starter_id"]
    day["is_hit"] = day["event"].isin(HIT_EVENTS_ML)
    day["hit_off_starter"] = (day["is_vs_starter"] & day["is_hit"]).astype("int8")
    truth = (
        day.groupby("batter_id")["hit_off_starter"].sum().astype(int).to_dict()
    )
    played = set(int(b) for b in day["batter_id"].unique())
    return truth, played


def score_hits(hit_preds: pd.DataFrame, target_date: str) -> dict | None:
    """Score production hit predictions against STARTER-ONLY hits from
    mlbStats.parquet (post PA-rebuild target).

    `predicted_hit` column in the CSV is the model's slate-relative pick flag;
    `hit_probability` is now the regression output (expected starter-hits).
    Top-k tiers rank by `hit_probability` and count actual starter-hit
    successes — DNPs in the top-k count as zeros (BTS convention).

    Returns None when mlbStats has no rows for `target_date` yet.
    """
    truth_played = load_starter_hits_truth(target_date)
    if truth_played is None:
        return None
    truth, played = truth_played

    rows = []
    for _, pred in hit_preds.iterrows():
        bid = int(pred["batter_id"])
        if bid in played:
            actual_h = int(truth.get(bid, 0))
            got_hit = 1 if actual_h > 0 else 0
            rows.append({
                "batter_name": pred["batter_name"],
                "batter_team": pred.get("batter_team", ""),
                "pitcher_name": pred["pitcher_name"],
                "prob": pred["hit_probability"],
                "predicted": int(pred["predicted_hit"]),
                "actual_hits": actual_h,
                "actual": got_hit,
                "correct": int(pred["predicted_hit"] == got_hit),
                "status": "played",
            })
        else:
            rows.append({
                "batter_name": pred["batter_name"],
                "batter_team": pred.get("batter_team", ""),
                "pitcher_name": pred["pitcher_name"],
                "prob": pred["hit_probability"],
                "predicted": int(pred["predicted_hit"]),
                "actual_hits": None,
                "actual": None,
                "correct": None,
                "status": "did_not_play",
            })

    df = pd.DataFrame(rows)

    # Metrics on batters who played
    played_df = df[df["status"] == "played"]
    dnp_count = (df["status"] == "did_not_play").sum()

    if len(played_df) == 0:
        return {"df": df, "accuracy": None, "precision": None, "recall": None,
                "auc": None, "dnp": dnp_count, "n": 0,
                "tiers": {n: (None, None) for n in TERMINAL_TIERS}}

    correct = played_df["correct"].sum()
    accuracy = correct / len(played_df)

    # Precision / recall for predicted_hit == 1
    tp = ((played_df["predicted"] == 1) & (played_df["actual"] == 1)).sum()
    fp = ((played_df["predicted"] == 1) & (played_df["actual"] == 0)).sum()
    fn = ((played_df["predicted"] == 0) & (played_df["actual"] == 1)).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None

    # AUC if we have both classes
    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(played_df["actual"].astype(int), played_df["prob"])
    except Exception:
        auc = None

    # Tier metrics: rank ALL predictions (incl. DNPs) by prob desc, take top-N.
    # DNPs in your top-N count as 0 hits — that mirrors BTS reality where a
    # missed-game pick is effectively a lost slot.
    df_sorted = df.sort_values("prob", ascending=False).reset_index(drop=True)
    tiers = {}
    for n in TERMINAL_TIERS:
        if len(df_sorted) >= n:
            top = df_sorted.head(n)
            hits = int((top["actual"] == 1).sum())  # NaN-safe (DNPs fail !=1)
            tiers[n] = (hits, hits / n)
        else:
            tiers[n] = (None, None)

    return {"df": df, "accuracy": accuracy, "precision": precision,
            "recall": recall, "auc": auc, "dnp": dnp_count,
            "n": len(played_df), "tiers": tiers}


# ── Output ───────────────────────────────────────────────────────────


def append_log(target_date: str, hit_result: dict,
               notes: str = "",
               log_path=LOG_PATH,
               predictions_csv=HIT_PREDICTIONS):
    """Upsert a one-line summary for `target_date` into `log_path`.

    Reads-then-rewrites the whole CSV so newly-added columns (e.g. tier
    metrics) coexist cleanly with rows from before those columns existed —
    pandas fills missing fields with NaN, written as empty cells.

    If an entry for `target_date` already exists, it is replaced in place
    (preserving row order). Otherwise the new row is appended.

    `log_path` + `predictions_csv` are kwargs (default to the production
    paths) so the same function can be reused by any future A/B log.
    """
    tiers = hit_result.get("tiers", {})
    row = {c: "" for c in LOG_COLUMNS}
    row["date"]             = target_date
    row["hit_accuracy"]     = f"{hit_result['accuracy']:.4f}"  if hit_result["accuracy"]  is not None else ""
    row["hit_precision"]    = f"{hit_result['precision']:.4f}" if hit_result["precision"] is not None else ""
    row["hit_recall"]       = f"{hit_result['recall']:.4f}"    if hit_result["recall"]    is not None else ""
    row["hit_auc"]          = f"{hit_result['auc']:.4f}"       if hit_result["auc"]       is not None else ""
    for n in LOG_TIERS:
        h, rate = tiers.get(n, (None, None))
        row[f"top{n}_hits"] = str(h) if h is not None else ""
        row[f"top{n}_rate"] = f"{rate:.4f}" if rate is not None else ""
    row["notes"]            = notes

    # Pull slate_mean_prob + bts_confidence straight from the matching
    # predictions CSV. predict_hits.py writes bts_confidence as the same
    # value on every row, so first-row lookup is safe.
    if predictions_csv.exists():
        try:
            hp = pd.read_csv(predictions_csv)
            if len(hp) and "hit_probability" in hp.columns:
                row["slate_mean_prob"] = f"{float(hp['hit_probability'].mean()):.4f}"
            if len(hp) and "bts_confidence" in hp.columns:
                row["bts_confidence"] = str(hp["bts_confidence"].iloc[0])
        except Exception:
            pass  # leave the cells empty if the CSV is malformed

    if log_path.exists():
        existing = pd.read_csv(log_path, dtype=str).fillna("")
    else:
        existing = pd.DataFrame(columns=LOG_COLUMNS)

    new_row = pd.DataFrame([row])
    date_matches = existing["date"] == target_date if "date" in existing.columns else pd.Series([], dtype=bool)
    replaced = bool(date_matches.any())

    if replaced:
        # Replace the first matching row in place; drop any further duplicates
        # so older accidental dupes collapse to a single up-to-date row.
        first_idx = existing.index[date_matches][0]
        existing = existing.drop(existing.index[date_matches])
        above = existing.loc[existing.index < first_idx]
        below = existing.loc[existing.index > first_idx]
        combined = pd.concat([above, new_row, below], ignore_index=True)
    else:
        combined = pd.concat([existing, new_row], ignore_index=True)

    combined = combined.reindex(columns=LOG_COLUMNS, fill_value="")
    combined.to_csv(log_path, index=False)

    verb = "Replaced" if replaced else "Logged"
    print(f"\n  {verb} {target_date} in {log_path.name}")


def save_snapshots(target_date: str):
    """Copy each model's prediction CSV into data/history/ with a date-
    stamped name so per-pick state is preserved for later review.
    PROD has historically been saved as hits_<date>.csv; the 3 active
    models save under their own prefixes (opt_anyhit_<date>.csv,
    phase3_opt_<date>.csv, rebuild_v2_anyhit_<date>.csv).

    Called at the START of main() before retrain/inference can overwrite
    the day's hit_predictions_*.csv files. A missing source CSV is
    silently skipped (e.g. a model that wasn't run that day)."""
    target_dt = pd.to_datetime(target_date).date()
    targets = [
        (HIT_PREDICTIONS,         f"hits_{target_date}.csv"),
        (LGBM_OPT_PREDICTIONS,    f"opt_anyhit_{target_date}.csv"),
        (OPT_26_PREDICTIONS,      f"opt_26_{target_date}.csv"),
        (PHASE3_OPT_PREDICTIONS,  f"phase3_opt_{target_date}.csv"),
        (V2_ANYHIT_REB_CSV,       f"rebuild_v2_anyhit_{target_date}.csv"),
        (V1_BA280_PREDICTIONS,    f"v1_ba280_{target_date}.csv"),
    ]
    saved = skipped = 0
    for src, dst_name in targets:
        if not src.exists():
            continue
        # Defensive: only save when the CSV's game_date actually matches
        # target_date. If today's inference has already overwritten the
        # file, copying would save tomorrow's predictions under
        # target_date's filename — a silent contamination of history.
        try:
            head = pd.read_csv(src, nrows=1, usecols=lambda c: c == "game_date")
            if "game_date" in head.columns and len(head):
                csv_dt = pd.to_datetime(head["game_date"].iloc[0]).date()
                if csv_dt != target_dt:
                    skipped += 1
                    continue
        except Exception:
            skipped += 1
            continue
        dst = HISTORY_DIR / dst_name
        shutil.copy2(src, dst)
        saved += 1
    if saved:
        print(f"  [snapshot] saved {saved} model CSV(s) → "
              f"data/history/*_{target_date}.csv"
              + (f"  ({skipped} skipped — game_date mismatch)" if skipped else ""))
    elif skipped:
        print(f"  [snapshot] skipped — current CSVs aren't for {target_date} "
              f"(today's inference may have already overwritten)")


# Trigger threshold for the rolling-window accuracy-drift warning. Drop more
# than this many percentage points below the season average → print a
# warning. 0.10 == 10 pp.
ACCURACY_DRIFT_PP = 0.10
# Don't fire on thin data — wait until at least this many scored days are in
# the log.
ACCURACY_DRIFT_MIN_DAYS = 7
# Cold-start grace period after a retrain. The first
# `ACCURACY_DRIFT_COLD_START_DAYS` scored days are noise — too few rows
# for the rolling-7 vs season-mean comparison to be meaningful, and the
# log itself may be empty if the user just cleared it post-retrain. Keep
# the monitor silent until enough live data has accumulated.
ACCURACY_DRIFT_COLD_START_DAYS = 14

# Drift baselines are no longer hardcoded from a backfill window — they
# auto-derive from the live `prediction_log.csv` once the cold-start grace
# period passes. After a retrain, clear `prediction_log.csv` and let it
# accumulate genuine pre-game predictions over 2+ weeks; the drift monitor
# uses the dynamic season mean from that log rather than a stale constant.
# Setting to `None` documents "TBD — accumulating live data."
BASELINE_RETRAIN_DATE = "2026-05-12"
BASELINE_TOP1_RATE  = None  # TBD — accumulating live data
BASELINE_TOP5_RATE  = None
BASELINE_TOP10_RATE = None
BASELINE_TOP20_RATE = None
BASELINE_TOP50_RATE = None

def check_accuracy_drift():
    """Compare the rolling 7-day top-N hit rate against the season average and
    warn when the recent window has slipped more than ACCURACY_DRIFT_PP below
    the season mean. Reads the just-updated prediction_log.csv (run after
    `append_log` in main).

    Silent in three cases:
      1. The log doesn't exist or has no `date` column
      2. Fewer than `ACCURACY_DRIFT_COLD_START_DAYS` rows total — post-retrain
         grace period where dynamic-baseline statistics are too noisy
      3. The relevant top-N series has fewer than `ACCURACY_DRIFT_MIN_DAYS`
         non-null values (rare; happens on very early scored days)

    Doesn't auto-retrain — purely an alert so the user can decide whether to
    investigate or `python py/predict_hits.py --train`."""
    if not LOG_PATH.exists():
        return
    log = pd.read_csv(LOG_PATH)
    if "date" not in log.columns:
        return
    log = log.sort_values("date").reset_index(drop=True)
    if len(log) < ACCURACY_DRIFT_COLD_START_DAYS:
        # Cold start — log too thin for meaningful drift detection.
        return

    triggered = False
    for tier in (1, 5):
        col = f"top{tier}_rate"
        if col not in log.columns:
            continue
        series = pd.to_numeric(log[col], errors="coerce").dropna()
        if len(series) < ACCURACY_DRIFT_MIN_DAYS:
            continue
        rolling7 = series.tail(ACCURACY_DRIFT_MIN_DAYS).mean()
        season   = series.mean()
        gap_pp   = (rolling7 - season) * 100
        if gap_pp < -ACCURACY_DRIFT_PP * 100:
            if not triggered:
                print()  # blank line before the first warning
                triggered = True
            print(f"  ⚠ ACCURACY DROP: 7-day top-{tier} rate {rolling7*100:.1f}% "
                  f"vs season avg {season*100:.1f}% ({gap_pp:+.1f} pp). "
                  f"Consider retraining.")


# ── Rebuild scoring (parallel, starter-only target) ──────────────────


REBUILD_LOG_COLUMNS = [
    "date", "n_scored",
    "top1_hits", "top1_rate",
    "top2_hits", "top2_rate",
    "top3_hits", "top3_rate",
    "top5_hits", "top5_rate",
    "top10_hits", "top10_rate",
    "top20_hits", "top20_rate",
    "notes",
]
REBUILD_TIERS = (1, 2, 3, 5, 10, 20)

HIT_EVENTS_ML = {"Single", "Double", "Triple", "Home Run"}


def score_rebuild_starter_hits(rebuild_preds: pd.DataFrame,
                               target_date: str) -> dict | None:
    """Score rebuild predictions against starter-only hits.

    Shares the load_starter_hits_truth() source of truth with production —
    both models now target the same thing, so the only difference is the
    prediction column read from each CSV.
    """
    truth_played = load_starter_hits_truth(target_date)
    if truth_played is None:
        return None
    truth, played = truth_played

    preds = rebuild_preds.copy()
    # CSV can carry mixed date formats from earlier writes; force normalisation
    preds["game_date"] = pd.to_datetime(preds["game_date"], format="mixed").dt.normalize()
    preds = preds[preds["game_date"] == pd.to_datetime(target_date)]
    if preds.empty:
        return None
    preds["batter_id"] = preds["batter_id"].astype(int)
    preds["hits_off_starter"] = preds["batter_id"].map(truth).astype("Int64")
    preds["got_hit"] = (preds["hits_off_starter"].fillna(0) >= 1).astype("int8")
    preds["played"] = preds["batter_id"].isin(played)

    df_sorted = preds.sort_values("pred", ascending=False).reset_index(drop=True)
    tiers = {}
    for n in REBUILD_TIERS:
        if len(df_sorted) >= n:
            top = df_sorted.head(n)
            hits = int(top["got_hit"].sum())
            tiers[n] = (hits, hits / n)
        else:
            tiers[n] = (None, None)

    # AUC over batters who actually played — same restriction as
    # score_hits() so the production vs rebuild AUC comparison stays
    # apples-to-apples (DNPs would otherwise pile up at got_hit=0 and
    # depress AUC artificially).
    try:
        from sklearn.metrics import roc_auc_score
        played_only = df_sorted[df_sorted["played"]]
        if played_only["got_hit"].nunique() > 1:
            auc = float(roc_auc_score(played_only["got_hit"], played_only["pred"]))
        else:
            auc = None
    except Exception:
        auc = None

    return {
        "df": df_sorted,
        "n": int(preds["played"].sum()),
        "dnp": int((~preds["played"]).sum()),
        "tiers": tiers,
        "auc": auc,
    }


def _print_horizontal_table(title: str, rows: list) -> None:
    """Shared horizontal model-comparison table.

    `rows` is a list of (label, result) tuples — the same shape used by
    both the STARTER-ONLY table (v0 + v2) and the ANY-HIT table
    (v1 + v2). Each row prints label, AUC, then Top-k cells.
    """
    label_w = max(13, max((len(lbl) for lbl, _ in rows), default=13))
    hdr = (f"  {'Model':<{label_w}} {'AUC':<6} "
           + "  ".join(f"Top-{n:<3d}" for n in REBUILD_TIERS))
    print(f"\n{'=' * 80}")
    print(f"  {title}")
    print(f"{'=' * 80}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    def cells(result):
        if result is None:
            return ["N/A"] * len(REBUILD_TIERS)
        out = []
        for n in REBUILD_TIERS:
            h, _ = result.get("tiers", {}).get(n, (None, None))
            out.append(f"{h}/{n}" if h is not None else "N/A")
        return out

    def auc_cell(result):
        if result is None:
            return "N/A"
        a = result.get("auc")
        return f"{a:.3f}" if a is not None else "N/A"

    for label, result in rows:
        print(
            f"  {label:<{label_w}} {auc_cell(result):<6} "
            + "  ".join(f"{c:<6}" for c in cells(result))
        )


def print_side_by_side(prod_result: dict, rebuild_result: dict, target_date: str,
                       v2_prod_result: dict | None = None,
                       v2_reb_result: dict | None = None) -> None:
    """Starter-only side-by-side. v2 rows are appended whenever the
    corresponding v2 result is available (else N/A)."""
    rows = [
        ("Production",    prod_result),
        ("Rebuild",       rebuild_result),
    ]
    if v2_prod_result is not None or v2_reb_result is not None:
        rows += [
            ("Production v2", v2_prod_result),
            ("Rebuild v2",    v2_reb_result),
        ]
    _print_horizontal_table(f"STARTER-ONLY — {target_date}", rows)


def append_rebuild_log(target_date: str, rebuild_result: dict, notes: str = ""):
    """Upsert a row into prediction_log_rebuild.csv (same convention as production)."""
    tiers = rebuild_result.get("tiers", {})
    row = {c: "" for c in REBUILD_LOG_COLUMNS}
    row["date"] = target_date
    row["n_scored"] = str(rebuild_result.get("n", ""))
    for n in REBUILD_TIERS:
        h, rate = tiers.get(n, (None, None))
        row[f"top{n}_hits"] = str(h) if h is not None else ""
        row[f"top{n}_rate"] = f"{rate:.4f}" if rate is not None else ""
    row["notes"] = notes

    if REBUILD_LOG_PATH.exists():
        existing = pd.read_csv(REBUILD_LOG_PATH, dtype=str).fillna("")
    else:
        existing = pd.DataFrame(columns=REBUILD_LOG_COLUMNS)

    new_row = pd.DataFrame([row])
    date_matches = existing["date"] == target_date if "date" in existing.columns else pd.Series([], dtype=bool)
    replaced = bool(date_matches.any())
    if replaced:
        first_idx = existing.index[date_matches][0]
        existing = existing.drop(existing.index[date_matches])
        above = existing.loc[existing.index < first_idx]
        below = existing.loc[existing.index > first_idx]
        combined = pd.concat([above, new_row, below], ignore_index=True)
    else:
        combined = pd.concat([existing, new_row], ignore_index=True)
    combined = combined.reindex(columns=REBUILD_LOG_COLUMNS, fill_value="")
    combined.to_csv(REBUILD_LOG_PATH, index=False)
    verb = "Replaced" if replaced else "Logged"
    print(f"  {verb} {target_date} in {REBUILD_LOG_PATH.name}")


def score_rebuild_block(target_date: str, prod_result: dict,
                        v2_results: dict | None = None) -> dict | None:
    """Top-level rebuild scoring step. Returns the rebuild result for
    downstream consumers; returns None when the CSV doesn't exist or
    mlbStats has no rows for the date yet.

    Prints the starter-only horizontal table when production + rebuild
    are available. If `v2_results` is supplied, its starter entries
    (v2_prod_starter / v2_reb_starter) are appended as additional rows.
    """
    if not REBUILD_PREDICTIONS.exists():
        return None
    try:
        rebuild_preds = pd.read_csv(REBUILD_PREDICTIONS)
    except Exception as e:
        print(f"  (rebuild CSV unreadable: {e})")
        return None
    if rebuild_preds.empty:
        return None

    rebuild_result = score_rebuild_starter_hits(rebuild_preds, target_date)
    if rebuild_result is None:
        print(f"\n  (rebuild scoring skipped — mlbStats has no rows yet for {target_date})")
        return None

    v2_starter_prod = (v2_results or {}).get("v2_prod_starter")
    v2_starter_reb  = (v2_results or {}).get("v2_reb_starter")
    if prod_result.get("tiers"):
        print_side_by_side(prod_result, rebuild_result, target_date,
                           v2_prod_result=v2_starter_prod,
                           v2_reb_result=v2_starter_reb)
    append_rebuild_log(target_date, rebuild_result)
    return rebuild_result


# ── v1 (any-hit) scoring — parallel block ────────────────────────────


def load_anyhit_truth(target_date: str) -> tuple[dict, set] | None:
    """Build (batter_id -> got_hit_any) from mlbStats.parquet — 1 if the
    batter recorded ≥1 hit in the game off ANY pitcher (starter or
    bullpen). Returns None when mlbStats has no rows for that date.

    Used by both v1 scoring paths (production + rebuild) so they share a
    single source of any-hit truth.
    """
    if not MLBSTATS_PATH.exists():
        return None
    ml = pd.read_parquet(MLBSTATS_PATH)
    ml["game_date"] = pd.to_datetime(ml["game_date"])
    day = ml[ml["game_date"] == pd.to_datetime(target_date)].copy()
    if day.empty:
        return None
    day["is_hit"] = day["event"].isin(HIT_EVENTS_ML)
    hits_any = day.groupby("batter_id")["is_hit"].sum().astype(int)
    got_hit  = (hits_any >= 1).astype("int8").to_dict()
    played   = set(int(b) for b in day["batter_id"].unique())
    return got_hit, played


def _score_v1(preds: pd.DataFrame, target_date: str,
              prob_col: str, tiers: tuple) -> dict | None:
    """Shared v1 scoring core. `prob_col` is "hit_probability" for the
    production CSV format and "pred" for the rebuild CSV format."""
    truth_played = load_anyhit_truth(target_date)
    if truth_played is None:
        return None
    truth, played = truth_played

    df = preds.copy()
    if "game_date" in df.columns:
        df["game_date"] = pd.to_datetime(df["game_date"], format="mixed").dt.normalize()
        df = df[df["game_date"] == pd.to_datetime(target_date)]
    if df.empty:
        return None
    df["batter_id"] = df["batter_id"].astype(int)
    df["got_hit_any"] = df["batter_id"].map(truth).astype("Int64").fillna(0).astype("int8")
    df["played"] = df["batter_id"].isin(played)

    df_sorted = df.sort_values(prob_col, ascending=False).reset_index(drop=True)
    tier_out: dict[int, tuple[int | None, float | None]] = {}
    for n in tiers:
        if len(df_sorted) >= n:
            top = df_sorted.head(n)
            # DNPs count as 0 hits (BTS convention) — got_hit_any is already
            # 0 for missing batter_ids via the fillna above.
            hits = int(top["got_hit_any"].sum())
            tier_out[n] = (hits, hits / n)
        else:
            tier_out[n] = (None, None)
    try:
        from sklearn.metrics import roc_auc_score
        played_only = df_sorted[df_sorted["played"]]
        if played_only["got_hit_any"].nunique() > 1:
            auc = float(roc_auc_score(played_only["got_hit_any"], played_only[prob_col]))
        else:
            auc = None
    except Exception:
        auc = None
    return {
        "df": df_sorted, "tiers": tier_out, "auc": auc,
        "n": int(df["played"].sum()), "dnp": int((~df["played"]).sum()),
    }


def score_v1_prod(target_date: str) -> dict | None:
    if not V1_PREDICTIONS.exists():
        return None
    preds = pd.read_csv(V1_PREDICTIONS)
    if preds.empty:
        return None
    return _score_v1(preds, target_date, prob_col="hit_probability",
                     tiers=TERMINAL_TIERS)


def score_v1_rebuild(target_date: str) -> dict | None:
    if not V1_REBUILD_PREDICTIONS.exists():
        return None
    preds = pd.read_csv(V1_REBUILD_PREDICTIONS)
    if preds.empty:
        return None
    return _score_v1(preds, target_date, prob_col="pred",
                     tiers=REBUILD_TIERS)


def append_v1_log(target_date: str, result: dict, log_path: Path,
                  tiers: tuple, notes: str = "") -> None:
    """Same upsert pattern as the production / rebuild log functions."""
    cols = ["date", "n_scored", "auc"] + [
        f"top{n}_{kind}" for n in tiers for kind in ("hits", "rate")
    ] + ["notes"]
    tier_data = result.get("tiers", {})
    row = {c: "" for c in cols}
    row["date"] = target_date
    row["n_scored"] = str(result.get("n", ""))
    row["auc"] = f"{result['auc']:.4f}" if result.get("auc") is not None else ""
    for n in tiers:
        h, rate = tier_data.get(n, (None, None))
        row[f"top{n}_hits"] = str(h) if h is not None else ""
        row[f"top{n}_rate"] = f"{rate:.4f}" if rate is not None else ""
    row["notes"] = notes

    if log_path.exists():
        existing = pd.read_csv(log_path, dtype=str).fillna("")
    else:
        existing = pd.DataFrame(columns=cols)
    new_row = pd.DataFrame([row])
    date_matches = (
        existing["date"] == target_date if "date" in existing.columns
        else pd.Series([], dtype=bool)
    )
    replaced = bool(date_matches.any())
    if replaced:
        first_idx = existing.index[date_matches][0]
        existing = existing.drop(existing.index[date_matches])
        above = existing.loc[existing.index < first_idx]
        below = existing.loc[existing.index > first_idx]
        combined = pd.concat([above, new_row, below], ignore_index=True)
    else:
        combined = pd.concat([existing, new_row], ignore_index=True)
    combined = combined.reindex(columns=cols, fill_value="")
    combined.to_csv(log_path, index=False)
    verb = "Replaced" if replaced else "Logged"
    print(f"  {verb} {target_date} in {log_path.name}")


def score_phase3(target_date: str) -> dict | None:
    """Score Phase 3 predictions (single CSV, any-hit target, `pred`
    column). Uses the shared _score_v1 core."""
    if not PHASE3_PREDICTIONS.exists():
        return None
    try:
        preds = pd.read_csv(PHASE3_PREDICTIONS)
    except Exception as e:
        print(f"  (phase3 CSV unreadable: {e})")
        return None
    if preds.empty:
        return None
    return _score_v1(preds, target_date, prob_col="pred", tiers=REBUILD_TIERS)


def score_v2_reb_anyhit(target_date: str) -> dict | None:
    """Score JUST the v2 rebuild any-hit CSV (the v2r_a model). Same
    shape as score_phase3 — uses `_score_v1` against the any-hit truth.
    Extracted from score_v2_block so the pared-down 3-model pipeline
    doesn't waste cycles re-scoring the other 3 stale v2 CSVs."""
    if not V2_ANYHIT_REB_CSV.exists():
        return None
    try:
        preds = pd.read_csv(V2_ANYHIT_REB_CSV)
    except Exception as e:
        print(f"  (v2r_a CSV unreadable: {e})")
        return None
    if preds.empty:
        return None
    return _score_v1(preds, target_date, prob_col="pred", tiers=REBUILD_TIERS)


def score_lgbm_opt(target_date: str) -> dict | None:
    """Score the Optuna-optimized LightGBM any-hit CSV. Produces a v2-
    style row (hit_probability column, TERMINAL_TIERS bins)."""
    if not LGBM_OPT_PREDICTIONS.exists():
        return None
    try:
        preds = pd.read_csv(LGBM_OPT_PREDICTIONS)
    except Exception as e:
        print(f"  (lgbm-opt CSV unreadable: {e})")
        return None
    if preds.empty:
        return None
    return _score_v1(preds, target_date,
                     prob_col="hit_probability", tiers=TERMINAL_TIERS)


def score_opt_26(target_date: str) -> dict | None:
    """Score the 26-feature LGBM any-hit CSV. Same shape as score_lgbm_opt
    (hit_probability column, TERMINAL_TIERS bins)."""
    if not OPT_26_PREDICTIONS.exists():
        return None
    try:
        preds = pd.read_csv(OPT_26_PREDICTIONS)
    except Exception as e:
        print(f"  (lgbm-26 CSV unreadable: {e})")
        return None
    if preds.empty:
        return None
    return _score_v1(preds, target_date,
                     prob_col="hit_probability", tiers=TERMINAL_TIERS)


def score_phase3_opt(target_date: str) -> dict | None:
    """Score the Optuna-optimized Phase 3 any-hit CSV. Same shape as
    plain phase3 (pred column, REBUILD_TIERS bins)."""
    if not PHASE3_OPT_PREDICTIONS.exists():
        return None
    try:
        preds = pd.read_csv(PHASE3_OPT_PREDICTIONS)
    except Exception as e:
        print(f"  (phase3-opt CSV unreadable: {e})")
        return None
    if preds.empty:
        return None
    return _score_v1(preds, target_date, prob_col="pred", tiers=REBUILD_TIERS)


def score_v1_ba280(target_date: str) -> dict | None:
    """Score the v1 BA280 any-hit CSV. Same shape as score_lgbm_opt
    (hit_probability column, TERMINAL_TIERS bins)."""
    if not V1_BA280_PREDICTIONS.exists():
        return None
    try:
        preds = pd.read_csv(V1_BA280_PREDICTIONS)
    except Exception as e:
        print(f"  (v1-ba280 CSV unreadable: {e})")
        return None
    if preds.empty:
        return None
    return _score_v1(preds, target_date,
                     prob_col="hit_probability", tiers=TERMINAL_TIERS)


def score_v1_block(target_date: str,
                   prod_result: dict | None,
                   rebuild_result: dict | None,
                   v2_results: dict | None = None,
                   phase3_result: dict | None = None,
                   lgbm_opt_result: dict | None = None,
                   phase3_opt_result: dict | None = None) -> None:
    """Top-level v1 scoring step + the ANY-HIT horizontal table.

    `v2_results`, if provided, is the dict returned by `score_v2_block()`.
    Its any-hit entries (v2_prod_anyhit / v2_reb_anyhit) get appended as
    rows on the ANY-HIT table. `phase3_result` is the dict returned by
    `score_phase3()` — appended as a separate row when present.

    `lgbm_opt_result` / `phase3_opt_result` are the dicts returned by
    `score_lgbm_opt()` / `score_phase3_opt()` (Optuna-optimized any-hit
    variants). Each gets its own log line + row on the ANY-HIT table.
    """
    v1_prod = None
    v1_reb = None
    if V1_PREDICTIONS.exists():
        try:
            v1_prod = score_v1_prod(target_date)
        except Exception as e:
            print(f"  (v1 prod scoring failed: {e})")
    if V1_REBUILD_PREDICTIONS.exists():
        try:
            v1_reb = score_v1_rebuild(target_date)
        except Exception as e:
            print(f"  (v1 rebuild scoring failed: {e})")

    v2_any_prod = (v2_results or {}).get("v2_prod_anyhit")
    v2_any_reb  = (v2_results or {}).get("v2_reb_anyhit")

    have_any = any(r is not None for r in
                   (v1_prod, v1_reb, v2_any_prod, v2_any_reb,
                    phase3_result, lgbm_opt_result, phase3_opt_result))
    if not have_any:
        return  # no any-hit CSVs / nothing to score

    if v1_prod is not None:
        append_v1_log(target_date, v1_prod, V1_LOG_PATH, TERMINAL_TIERS)
    if v1_reb is not None:
        append_v1_log(target_date, v1_reb, V1_REBUILD_LOG_PATH, REBUILD_TIERS)
    if phase3_result is not None:
        append_v1_log(target_date, phase3_result, PHASE3_LOG_PATH, REBUILD_TIERS)
    if lgbm_opt_result is not None:
        append_v1_log(target_date, lgbm_opt_result, LGBM_OPT_LOG_PATH, TERMINAL_TIERS)
    if phase3_opt_result is not None:
        append_v1_log(target_date, phase3_opt_result, PHASE3_OPT_LOG_PATH, REBUILD_TIERS)

    rows = [
        ("Production v1", v1_prod),
        ("Rebuild v1",    v1_reb),
    ]
    if v2_any_prod is not None or v2_any_reb is not None:
        rows += [
            ("Production v2", v2_any_prod),
            ("Rebuild v2",    v2_any_reb),
        ]
    if phase3_result is not None:
        rows.append(("Phase 3", phase3_result))
    if lgbm_opt_result is not None:
        rows.append(("LGBM-OPT", lgbm_opt_result))
    if phase3_opt_result is not None:
        rows.append(("P3-OPT",   phase3_opt_result))
    _print_horizontal_table(f"ANY-HIT — {target_date}", rows)


# ── v2 scoring (cross-target, runs alongside v0/v1) ──────────────────


def score_v2_block(target_date: str) -> dict:
    """Score all 4 v2 prediction CSVs, append per-model logs, and return
    the four results in a dict keyed by:
        v2_prod_starter / v2_reb_starter / v2_prod_anyhit / v2_reb_anyhit
    Missing CSVs (e.g. before v2 training is run) map to None.

    Truth source per target: starter rows use the starter-hits truth
    (load_starter_hits_truth); any-hit rows use the any-hit truth
    (load_anyhit_truth). The shared `_score_v1` worker handles either
    via its `prob_col` + caller-provided truth lookup inside the v1
    helpers, so we mirror those paths here with a target-aware wrapper.
    """
    out: dict[str, dict | None] = {
        "v2_prod_starter": None,
        "v2_reb_starter":  None,
        "v2_prod_anyhit":  None,
        "v2_reb_anyhit":   None,
    }

    # Local target-aware scorer. Uses load_starter_hits_truth for the
    # starter CSVs and load_anyhit_truth for the any-hit CSVs.
    def _score(csv_path: Path, prob_col: str, target: str, tiers: tuple) -> dict | None:
        if not csv_path.exists():
            return None
        try:
            preds = pd.read_csv(csv_path)
        except Exception as e:
            print(f"  (v2 CSV unreadable: {csv_path.name}: {e})")
            return None
        if preds.empty:
            return None

        if target == "starter":
            truth_played = load_starter_hits_truth(target_date)
            truth_key = "starter_hits_target"  # interpretation only
        else:
            truth_played = load_anyhit_truth(target_date)
            truth_key = "any_hit_target"
        if truth_played is None:
            return None
        truth, played = truth_played

        df = preds.copy()
        if "game_date" in df.columns:
            df["game_date"] = pd.to_datetime(df["game_date"], format="mixed").dt.normalize()
            df = df[df["game_date"] == pd.to_datetime(target_date)]
        if df.empty:
            return None
        df["batter_id"] = df["batter_id"].astype(int)
        if target == "starter":
            df["hits_off_starter"] = df["batter_id"].map(truth).astype("Int64")
            df["got_hit"] = (df["hits_off_starter"].fillna(0) >= 1).astype("int8")
            label_col = "got_hit"
        else:
            df["got_hit_any"] = df["batter_id"].map(truth).astype("Int64").fillna(0).astype("int8")
            label_col = "got_hit_any"
        df["played"] = df["batter_id"].isin(played)
        df_sorted = df.sort_values(prob_col, ascending=False).reset_index(drop=True)

        tier_out: dict[int, tuple[int | None, float | None]] = {}
        for n in tiers:
            if len(df_sorted) >= n:
                top = df_sorted.head(n)
                hits = int(top[label_col].sum())
                tier_out[n] = (hits, hits / n)
            else:
                tier_out[n] = (None, None)

        try:
            from sklearn.metrics import roc_auc_score
            played_only = df_sorted[df_sorted["played"]]
            if played_only[label_col].nunique() > 1:
                auc = float(roc_auc_score(played_only[label_col], played_only[prob_col]))
            else:
                auc = None
        except Exception:
            auc = None

        return {
            "df": df_sorted, "tiers": tier_out, "auc": auc,
            "n": int(df["played"].sum()),
            "dnp": int((~df["played"]).sum()),
            "target": target,
        }

    # 4 (csv, prob_col, target, tiers, log_path, out_key) combos
    jobs = [
        (V2_STARTER_PROD_CSV, "hit_probability", "starter", REBUILD_TIERS, V2_STARTER_PROD_LOG, "v2_prod_starter"),
        (V2_STARTER_REB_CSV,  "pred",            "starter", REBUILD_TIERS, V2_STARTER_REB_LOG,  "v2_reb_starter"),
        (V2_ANYHIT_PROD_CSV,  "hit_probability", "anyhit",  TERMINAL_TIERS, V2_ANYHIT_PROD_LOG,  "v2_prod_anyhit"),
        (V2_ANYHIT_REB_CSV,   "pred",            "anyhit",  REBUILD_TIERS, V2_ANYHIT_REB_LOG,   "v2_reb_anyhit"),
    ]
    for csv_path, prob_col, target, tiers, log_path, out_key in jobs:
        result = _score(csv_path, prob_col, target, tiers)
        if result is not None:
            append_v1_log(target_date, result, log_path, tiers)
            out[out_key] = result
    return out


# ── Consensus scoring (cross-model) ──────────────────────────────────


CONSENSUS_DEFAULT_TOP_N = 10
# Same model-shortname order the dashboard uses. Each entry is
# (label, predictions_csv, prob_column).
CONSENSUS_POOLS = [
    ("PROD",    HIT_PREDICTIONS,         "hit_probability"),
    ("REB",     REBUILD_PREDICTIONS,     "pred"),
    ("v1 PROD", V1_PREDICTIONS,          "hit_probability"),
    ("v1 REB",  V1_REBUILD_PREDICTIONS,  "pred"),
]


def _load_pool_for_date(path: Path, prob_col: str,
                        target_date: str) -> pd.DataFrame | None:
    """Read a predictions CSV and slice to `target_date`. Returns None
    when the CSV is absent, empty, or has no rows for the date."""
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if df.empty or prob_col not in df.columns:
        return None
    if "game_date" in df.columns:
        df["game_date"] = pd.to_datetime(df["game_date"], format="mixed").dt.normalize()
        df = df[df["game_date"] == pd.to_datetime(target_date)]
    if df.empty:
        return None
    return df.sort_values(prob_col, ascending=False).reset_index(drop=True)


def score_consensus(target_date: str,
                    top_n: int = CONSENSUS_DEFAULT_TOP_N) -> dict | None:
    """Score the dashboard's consensus signal at `top_n`. Truth = any-hit
    (≥1 hit any pitcher, the actual BTS rule). Returns None when no model
    CSVs are loadable or mlbStats has no rows for the date."""
    pools: dict[str, pd.DataFrame] = {}
    prob_cols: dict[str, str] = {}
    for label, path, prob_col in CONSENSUS_POOLS:
        df = _load_pool_for_date(path, prob_col, target_date)
        if df is not None:
            pools[label] = df
            prob_cols[label] = prob_col
    if not pools:
        return None

    truth_played = load_anyhit_truth(target_date)
    if truth_played is None:
        return None
    truth, played = truth_played

    # Top-N batter_ids per pool.
    top_ids: dict[str, set[int]] = {}
    for label, df in pools.items():
        top_ids[label] = set(df["batter_id"].head(top_n).astype(int).tolist())
    union: set[int] = set().union(*top_ids.values()) if top_ids else set()

    def consensus(bid: int) -> int:
        return sum(1 for s in top_ids.values() if bid in s)

    # Per-batter max prob across pools (for the "best pick" tiebreak) and
    # a name lookup.
    max_prob: dict[int, float] = {}
    name_of: dict[int, str] = {}
    for label, df in pools.items():
        col = prob_cols[label]
        for _, row in df.iterrows():
            bid = int(row["batter_id"])
            p = float(row[col])
            if bid not in max_prob or p > max_prob[bid]:
                max_prob[bid] = p
            if bid not in name_of and "batter_name" in df.columns:
                name_of[bid] = str(row["batter_name"])

    # Bucket batters by consensus level (1..4) and score against any-hit truth.
    buckets: dict[int, dict] = {}
    for level in (4, 3, 2, 1):
        bids = [bid for bid in union if consensus(bid) == level]
        n = len(bids)
        hits = sum(int(truth.get(bid, 0)) for bid in bids)
        rate = (hits / n) if n > 0 else None
        buckets[level] = {"n": n, "hits": hits, "rate": rate, "batter_ids": bids}

    # Best consensus pick: highest consensus, ties broken by max prob desc.
    best_pick = None
    if union:
        best_bid = max(union, key=lambda b: (consensus(b), max_prob.get(b, 0.0)))
        if best_bid in played:
            outcome = "HIT" if int(truth.get(best_bid, 0)) >= 1 else "miss"
        else:
            outcome = "DNP"
        best_pick = {
            "batter_id":   best_bid,
            "batter_name": name_of.get(best_bid, f"?{best_bid}"),
            "consensus":   consensus(best_bid),
            "max_prob":    max_prob[best_bid],
            "outcome":     outcome,
        }

    return {
        "top_n":     top_n,
        "n_pools":   len(pools),
        "pool_labels": list(pools.keys()),
        "buckets":   buckets,
        "best_pick": best_pick,
        "n_total":   len(union),
    }


def print_consensus(result: dict, target_date: str) -> None:
    """One block, fixed-width, formatted to match the user spec."""
    print(f"\n{'=' * 80}")
    print(f"  CONSENSUS SCORING — {target_date}")
    print(f"{'=' * 80}")
    n_pools = result["n_pools"]
    pools_note = ""
    if n_pools < 4:
        pools_note = f" · {n_pools}/4 model CSVs available — max consensus capped at {n_pools}/4"
    print(f"  Top-N used: {result['top_n']}{pools_note}")
    print()
    for level in (4, 3, 2, 1):
        b = result["buckets"][level]
        n, hits, rate = b["n"], b["hits"], b["rate"]
        suffix = "only" if level == 1 else "agree"
        if n == 0:
            print(f"  {level}/4 {suffix}:  0 batters")
        else:
            print(f"  {level}/4 {suffix}:  {n} batters — {hits} hits ({rate*100:.1f}%)")

    pick = result.get("best_pick")
    if pick:
        print()
        print(f"  Best consensus pick: {pick['batter_name']} "
              f"({pick['consensus']}/4, P={pick['max_prob']:.3f}) — {pick['outcome']}")


def append_consensus_to_log(target_date: str, result: dict) -> None:
    """Upsert consensus columns onto the matching date row of
    prediction_log.csv. The log must exist (append_log() already created
    it earlier in main); if it doesn't, we silently skip."""
    if not LOG_PATH.exists():
        return
    log = pd.read_csv(LOG_PATH, dtype=str).fillna("")
    if "date" not in log.columns or not (log["date"] == target_date).any():
        # No matching date row yet — leave alone; the next append_log run
        # will create one and we'll fill consensus then. Quiet skip.
        return
    log = log.reindex(columns=LOG_COLUMNS, fill_value="")
    mask = log["date"] == target_date
    log.loc[mask, "consensus_n"] = str(result["top_n"])
    for level, key in ((4, "c4"), (3, "c3"), (2, "c2"), (1, "c1")):
        b = result["buckets"][level]
        log.loc[mask, f"{key}_batters"] = str(b["n"])
        log.loc[mask, f"{key}_hits"] = str(b["hits"])
        log.loc[mask, f"{key}_rate"] = f"{b['rate']:.4f}" if b["rate"] is not None else ""
    pick = result.get("best_pick")
    if pick:
        log.loc[mask, "consensus_best_batter"] = pick["batter_name"]
        log.loc[mask, "consensus_best_outcome"] = pick["outcome"]
    log.to_csv(LOG_PATH, index=False)


# ── Time-grouped scoring ─────────────────────────────────────────────
# Mountain-Time windows over `game_time` (the picks_enrichment-emitted
# column on every active prediction CSV; format "4:45 PM"). Each window
# is half-open on the right so the boundaries don't double-count games
# that start exactly at 12:00, 2:30, or 6:30 PM MT.
TIME_WINDOWS = [
    ("Before 12 PM",   None,           (12 * 60)),
    ("12-2:30 PM",     (12 * 60),      (14 * 60 + 30)),
    ("2:30-6:30 PM",   (14 * 60 + 30), (18 * 60 + 30)),
    ("After 6:30 PM",  (18 * 60 + 30), None),
]

# Active 4-model pools (same set as the ANY-HIT scoring table). Kept
# local so this section doesn't depend on the legacy CONSENSUS_POOLS
# list shape. LGBM-26 uses the same hit_probability column as LGBM-OPT.
TIME_GROUPED_POOLS = [
    ("LGBM-OPT", LGBM_OPT_PREDICTIONS,   "hit_probability"),
    ("LGBM-26",  OPT_26_PREDICTIONS,     "hit_probability"),
    ("P3-OPT",   PHASE3_OPT_PREDICTIONS, "pred"),
    ("v2r_a",    V2_ANYHIT_REB_CSV,      "pred"),
]


def _gtime_to_min(value) -> int | None:
    """Parse '4:45 PM' (or '16:45') → minutes-since-midnight. Returns
    None for missing / unparseable values so the caller can drop them."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip()
    if not s:
        return None
    for fmt in ("%I:%M %p", "%H:%M"):
        try:
            t = pd.to_datetime(s, format=fmt)
            return int(t.hour) * 60 + int(t.minute)
        except Exception:
            continue
    return None


def _window_label(mins: int | None) -> str | None:
    """Map minutes-since-midnight to a TIME_WINDOWS label."""
    if mins is None:
        return None
    for label, lo, hi in TIME_WINDOWS:
        if (lo is None or mins >= lo) and (hi is None or mins < hi):
            return label
    return None


def _merge_schedule_game_time(df: pd.DataFrame,
                              target_date: str) -> pd.DataFrame:
    """Defensive fallback: when a prediction CSV lacks game_time (older
    runs, before picks_enrichment), merge it from schedule_today.parquet
    on game_id. The schedule file only carries the current slate, so the
    merge only succeeds when target_date == today's schedule date —
    otherwise we silently return the frame unchanged."""
    sched_path = DATA_DIR / "schedule_today.parquet"
    if "game_time" in df.columns or not sched_path.exists():
        return df
    try:
        sch = pd.read_parquet(sched_path)
    except Exception:
        return df
    if "game_id" not in sch.columns or "game_id" not in df.columns:
        return df
    # Possible time columns in schedule_today (varies by build).
    time_col = next((c for c in ("game_time_mt", "game_time", "start_time_mt")
                     if c in sch.columns), None)
    if time_col is None:
        return df
    g = sch[["game_id", time_col]].drop_duplicates("game_id")
    g["game_id"] = pd.to_numeric(g["game_id"], errors="coerce").astype("Int64")
    out = df.copy()
    out["game_id"] = pd.to_numeric(out["game_id"], errors="coerce").astype("Int64")
    out = out.merge(g.rename(columns={time_col: "game_time"}),
                    on="game_id", how="left")
    return out


def score_time_grouped_per_model(target_date: str) -> list[dict]:
    """Per-model, per-window top-3 / top-5 any-hit rate. Returns a list
    of {label, windows} dicts (one per active model). `windows` is None
    when the model's CSV isn't loadable for `target_date`."""
    truth_played = load_anyhit_truth(target_date)
    if truth_played is None:
        return []
    truth, _played = truth_played

    out: list[dict] = []
    for label, path, prob_col in TIME_GROUPED_POOLS:
        df = _load_pool_for_date(path, prob_col, target_date)
        if df is None:
            out.append({"label": label, "windows": None})
            continue
        if "game_time" not in df.columns:
            df = _merge_schedule_game_time(df, target_date)
        df = df.copy()
        df["__mins"]   = df.get("game_time").apply(_gtime_to_min) if "game_time" in df.columns else None
        df["__window"] = df["__mins"].apply(_window_label) if "__mins" in df.columns else None

        windows: list[dict] = []
        for win_label, _, _ in TIME_WINDOWS:
            wf = df[df["__window"] == win_label].sort_values(
                prob_col, ascending=False
            ).reset_index(drop=True)
            n_batters = len(wf)
            n_games = (wf["game_id"].nunique()
                       if "game_id" in wf.columns and n_batters else 0)
            t3 = wf.head(3)
            t5 = wf.head(5)
            hits3 = sum(int(truth.get(int(b), 0)) for b in t3["batter_id"])
            hits5 = sum(int(truth.get(int(b), 0)) for b in t5["batter_id"])
            windows.append({
                "label":     win_label,
                "n_games":   int(n_games),
                "n_batters": int(n_batters),
                "top3_hits": int(hits3), "top3_n": int(min(3, n_batters)),
                "top5_hits": int(hits5), "top5_n": int(min(5, n_batters)),
            })
        out.append({"label": label, "windows": windows})
    return out


def score_time_grouped_consensus(
    target_date: str, top_n: int = CONSENSUS_DEFAULT_TOP_N,
) -> list[dict]:
    """Per-window consensus over the active model set (TIME_GROUPED_POOLS).
    For each window returns the best consensus pick (highest agree-count,
    max prob tiebreak) and its any-hit outcome (HIT / miss / DNP)."""
    pools: dict[str, pd.DataFrame] = {}
    prob_cols: dict[str, str] = {}
    for label, path, prob_col in TIME_GROUPED_POOLS:
        df = _load_pool_for_date(path, prob_col, target_date)
        if df is None:
            continue
        if "game_time" not in df.columns:
            df = _merge_schedule_game_time(df, target_date)
        if "game_time" not in df.columns:
            continue
        df = df.copy()
        df["__mins"]   = df["game_time"].apply(_gtime_to_min)
        df["__window"] = df["__mins"].apply(_window_label)
        pools[label] = df
        prob_cols[label] = prob_col
    if not pools:
        return []
    truth_played = load_anyhit_truth(target_date)
    if truth_played is None:
        return []
    truth, played = truth_played

    out: list[dict] = []
    for win_label, _, _ in TIME_WINDOWS:
        # Top-N within window per pool, then build the union + consensus map.
        top_ids: dict[str, set[int]] = {}
        for label, df in pools.items():
            wf = df[df["__window"] == win_label].sort_values(
                prob_cols[label], ascending=False
            )
            top_ids[label] = set(wf["batter_id"].head(top_n).astype(int).tolist())
        union = set().union(*top_ids.values()) if top_ids else set()
        if not union:
            out.append({"label": win_label, "best_pick": None,
                        "n_pools": len(pools), "n_total": 0})
            continue

        def _consensus(bid: int) -> int:
            return sum(1 for s in top_ids.values() if bid in s)

        max_prob: dict[int, float] = {}
        name_of:  dict[int, str]   = {}
        for label, df in pools.items():
            col = prob_cols[label]
            wf  = df[df["__window"] == win_label]
            for _, row in wf.iterrows():
                bid = int(row["batter_id"])
                p   = float(row[col])
                if bid not in max_prob or p > max_prob[bid]:
                    max_prob[bid] = p
                if bid not in name_of and "batter_name" in df.columns:
                    name_of[bid] = str(row["batter_name"])

        best_bid = max(union, key=lambda b: (_consensus(b),
                                             max_prob.get(b, 0.0)))
        if best_bid in played:
            outcome = "HIT" if int(truth.get(best_bid, 0)) >= 1 else "miss"
        else:
            outcome = "DNP"
        out.append({
            "label":   win_label,
            "n_pools": len(pools),
            "n_total": len(union),
            "best_pick": {
                "batter_id":   best_bid,
                "batter_name": name_of.get(best_bid, f"?{best_bid}"),
                "consensus":   _consensus(best_bid),
                "max_prob":    max_prob[best_bid],
                "outcome":     outcome,
            },
        })
    return out


def print_time_grouped(per_model: list[dict],
                       consensus: list[dict],
                       target_date: str) -> None:
    """Render the time-grouped section after the existing per-model table.
    One block per model showing per-window top-3 / top-5 hit rate, then a
    consensus block showing the best per-window pick + outcome."""
    print(f"\n{'=' * 80}")
    print(f"  TIME-GROUPED SCORING — {target_date}")
    print(f"{'=' * 80}")

    for m in per_model:
        label = m["label"]
        windows = m.get("windows")
        print(f"\n  {label}")
        if not windows:
            print("    (no predictions loaded)")
            continue
        for w in windows:
            head = f"    {w['label']:<14s}"
            if w["n_batters"] == 0:
                print(f"{head} (0 games, 0 batters)")
                continue
            print(f"{head} ({w['n_games']} games, {w['n_batters']} batters)"
                  f"  Top-3: {w['top3_hits']}/{w['top3_n']}"
                  f"  Top-5: {w['top5_hits']}/{w['top5_n']}")

    if consensus:
        n_pools = max((c.get("n_pools", 0) for c in consensus), default=0)
        print(f"\n  CONSENSUS (all {n_pools} models)")
        for c in consensus:
            head = f"    {c['label']:<14s}"
            pick = c.get("best_pick")
            if pick is None:
                print(f"{head} (no batters in window)")
                continue
            print(f"{head} {pick['consensus']}/{n_pools} agree: "
                  f"{pick['batter_name']} — {pick['outcome']}")


def consensus_block(target_date: str, top_n: int) -> None:
    """Top-level entry — quiet if no model CSVs are loadable or mlbStats
    hasn't ingested the date yet."""
    try:
        result = score_consensus(target_date, top_n=top_n)
    except Exception as e:
        print(f"  (consensus scoring failed: {e})")
        return
    if result is None:
        return
    print_consensus(result, target_date)
    append_consensus_to_log(target_date, result)


# ── Main ─────────────────────────────────────────────────────────────


def main():
    """ACTIVE-MODEL SCORING (5 models).

    Scores the active models:
        - LGBM-OPT           → hit_predictions_opt_anyhit.csv
        - LGBM-26            → hit_predictions_opt_26.csv
        - P3-OPT             → hit_predictions_phase3_opt.csv
        - v2r_a              → hit_predictions_rebuild_v2_anyhit.csv
        - Production v1 BA280 → hit_predictions_v1_ba280.csv

    The other models' CSVs are left on disk untouched; their
    prediction_log_*.csv files freeze at their last update. All the
    legacy scoring functions (score_hits, score_v2_block,
    score_rebuild_block, score_phase3, score_v1_block, consensus_block)
    remain defined above for reference but are NOT invoked here.
    """
    parser = argparse.ArgumentParser(
        description="Score the 3 active any-hit models against actuals")
    parser.add_argument("date", nargs="?", default=None,
                        help="Date to score (YYYY-MM-DD, default: yesterday)")
    args = parser.parse_args()

    if args.date:
        target_date = args.date
    else:
        target_date = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")

    print(f"\n  Scoring predictions for {target_date}  "
          f"(5-model active pipeline)")

    # Forward-save per-pick snapshots BEFORE any later step (retrain /
    # inference in run_pipeline) overwrites hit_predictions_*.csv, so the
    # day's per-pick state is preserved in data/history/ for later review.
    try:
        save_snapshots(target_date)
    except Exception as e:
        print(f"  (snapshot save failed: {e})")

    # Each scorer is independent — failures on one don't sink the others.
    lgbm_opt_result   = None
    phase3_opt_result = None
    v2r_a_result      = None
    opt_26_result     = None
    v1_ba280_result   = None
    try:
        lgbm_opt_result = score_lgbm_opt(target_date)
    except Exception as e:
        print(f"\n  (lgbm-opt scoring failed: {e})")
    try:
        opt_26_result = score_opt_26(target_date)
    except Exception as e:
        print(f"\n  (lgbm-26 scoring failed: {e})")
    try:
        phase3_opt_result = score_phase3_opt(target_date)
    except Exception as e:
        print(f"\n  (phase3-opt scoring failed: {e})")
    try:
        v2r_a_result = score_v2_reb_anyhit(target_date)
    except Exception as e:
        print(f"\n  (v2r_a scoring failed: {e})")
    try:
        v1_ba280_result = score_v1_ba280(target_date)
    except Exception as e:
        print(f"\n  (v1-ba280 scoring failed: {e})")

    # Per-model log lines (forward-only logs, one row per scored date).
    if lgbm_opt_result is not None:
        append_v1_log(target_date, lgbm_opt_result, LGBM_OPT_LOG_PATH, TERMINAL_TIERS)
    if opt_26_result is not None:
        append_v1_log(target_date, opt_26_result, OPT_26_LOG_PATH, TERMINAL_TIERS)
    if phase3_opt_result is not None:
        append_v1_log(target_date, phase3_opt_result, PHASE3_OPT_LOG_PATH, REBUILD_TIERS)
    if v2r_a_result is not None:
        append_v1_log(target_date, v2r_a_result, V2_ANYHIT_REB_LOG, REBUILD_TIERS)
    if v1_ba280_result is not None:
        append_v1_log(target_date, v1_ba280_result, V1_BA280_LOG_PATH, TERMINAL_TIERS)

    rows = [
        ("LGBM-OPT", lgbm_opt_result),
        ("LGBM-26",  opt_26_result),
        ("P3-OPT",   phase3_opt_result),
        ("v2r_a",    v2r_a_result),
        ("Production v1 BA280", v1_ba280_result),
    ]
    have_any = any(r is not None for _, r in rows)
    if have_any:
        _print_horizontal_table(f"ANY-HIT — {target_date}", rows)
    else:
        print(f"\n  No predictions found for {target_date} — "
              f"check that predict_hits_opt.py and predict_hits_rebuild_v2.py "
              f"have run and that mlbStats has ingested the date.")

    # Time-grouped scoring — same 3-model set, sliced into MT game-time
    # windows so you can tell whether an apparent hit-rate was driven by
    # the early slate (which you can actually pick from in the morning)
    # vs the late-night games (where lineups posted hours after you'd
    # have made picks). Non-fatal: any failure prints a one-liner and
    # leaves the existing per-model table intact above.
    if have_any:
        try:
            per_model_tg = score_time_grouped_per_model(target_date)
            consensus_tg = score_time_grouped_consensus(target_date)
            if any(m.get("windows") for m in per_model_tg):
                print_time_grouped(per_model_tg, consensus_tg, target_date)
        except Exception as e:
            print(f"\n  (time-grouped scoring failed: {e})")

    print()


if __name__ == "__main__":
    main()
