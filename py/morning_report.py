#!/usr/bin/env python3
"""
morning_report.py — self-contained HTML morning report.

Replaces the terminal dump of yesterday's scored predictions. Two
sections:

  1. Today's consensus top-10, with four context columns (vs starter,
     vs bullpen, park factor, day/night).
  2. How yesterday's consensus top-10 actually did.

CONSENSUS SCOPE — read this before comparing to the dashboard.
The live dashboard ranks on 4 pools (bts_dashboard.POOL_ORDER). This
report adds BA280 as a 5th pool, which shifts the agreement thresholds
from (3,2) to (4,3). It does that WITHOUT modifying bts_dashboard.py:
`filter_picks()` derives every consensus quantity from the pools dict it
is handed, so passing a 5-key dict is sufficient. POOL_ORDER is never
touched and the live Picks grid stays 4-pool.

Usage:
    python py/morning_report.py                 # renders the CSV slate
    python py/morning_report.py --open          # ...and opens a browser
    python py/morning_report.py --out PATH      # custom output path
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
HISTORY_DIR = DATA_DIR / "history"
LOOKUPS = DATA_DIR / "lookups"
sys.path.insert(0, str(PROJECT_ROOT / "py"))

from bts_dashboard import (  # noqa: E402  (path bootstrap above)
    BA_DISPLAY_MIN_ABS,
    build_master_pools,
    filter_picks,
)
from feature_helpers import HIT_EVENTS_ML, load_h2h_career  # noqa: E402

OUT_DEFAULT = DATA_DIR / "morning_report.html"

# (pool label, live prediction CSV, history-snapshot prefix). Order is
# the live POOL_ORDER followed by BA280 — the report-only 5th pool.
MODELS: tuple[tuple[str, str, str], ...] = (
    ("LGBM-OPT", "hit_predictions_opt_anyhit.csv",       "opt_anyhit"),
    ("LGBM-26",  "hit_predictions_opt_26.csv",           "opt_26"),
    ("P3-OPT",   "hit_predictions_phase3_opt.csv",       "phase3_opt"),
    ("Rebuild",  "hit_predictions_rebuild_v2_anyhit.csv", "rebuild_v2_anyhit"),
    ("BA280",    "hit_predictions_v1_ba280.csv",         "v1_ba280"),
)
REPORT_ONLY_POOL = "BA280"
TOP_N = 10

# Probability column preference. The enrichment step copies the native
# column into `prob`; both are identical where both exist, so `prob`
# first keeps enriched and raw CSVs on one code path.
PROB_COLS = ("prob", "hit_probability", "pred")


def _prob_col(df: pd.DataFrame) -> str | None:
    for c in PROB_COLS:
        if c in df.columns:
            return c
    return None


def _rows_from_frame(df: pd.DataFrame, label: str) -> list[dict]:
    """Model CSV/snapshot → filter_picks-shaped row dicts.

    Only batter_id + prob are load-bearing for the consensus vote; the
    rest are carried through for display. BA280's raw CSV has no
    enrichment columns, so those keys simply stay absent and every
    consumer below treats missing as blank.
    """
    pc = _prob_col(df)
    if pc is None or df.empty:
        return []
    rows = []
    for rec in df.to_dict("records"):
        p = rec.get(pc)
        if p is None or (isinstance(p, float) and np.isnan(p)):
            continue
        rows.append({
            "model_short": label,
            "batter_id": int(rec["batter_id"]),
            "prob": float(p),
            "batter_name": rec.get("batter_name"),
            "pitcher_name": rec.get("pitcher_name"),
            "pitcher_id": rec.get("pitcher_id"),
            "game_id": rec.get("game_id"),
            "batter_team_abbr": rec.get("batter_team"),
            "elite": bool(rec.get("elite", False)),
            # enrichment-only; absent on BA280
            "h2h_ba": rec.get("h2h_ba"),
            "h2h_abs": rec.get("h2h_abs"),
            "pxq": rec.get("pxq"),
            "game_time": rec.get("game_time"),
        })
    return rows


def _load_slate(source: str, date: str | None = None
                ) -> tuple[dict[str, list[dict]], str | None]:
    """Load every model for one slate.

    source="live"    → data/hit_predictions_*.csv (today)
    source="history" → data/history/<prefix>_<date>.csv (a past slate)

    Returns ({label: rows}, slate_date). Missing models are skipped, so
    the consensus denominator reflects what actually loaded.
    """
    per_model: dict[str, list[dict]] = {}
    slate: str | None = date
    for label, csv_name, prefix in MODELS:
        path = (DATA_DIR / csv_name if source == "live"
                else HISTORY_DIR / f"{prefix}_{date}.csv")
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"  [warn] {label}: unreadable ({e}) — skipped")
            continue
        if df.empty:
            continue
        if "game_date" in df.columns:
            d = str(pd.to_datetime(df["game_date"]).max().date())
            slate = slate or d
            df = df[pd.to_datetime(df["game_date"]).dt.date
                    == pd.to_datetime(slate).date()]
        rows = _rows_from_frame(df, label)
        if rows:
            per_model[label] = rows
    return per_model, slate


def _canonical_display(per_model: dict[str, list[dict]]) -> dict[int, dict]:
    """batter_id → the best display fields available across pools.

    BA280's raw CSV spells teams out ("San Diego Padres") and omits the
    "(TEAM)" suffix on pitcher names, while the four enriched CSVs use
    abbreviations. compact=True keeps whichever model won the batter, so
    without this a BA280-won row renders differently from its neighbours.
    Enriched pools are preferred; BA280 only fills genuine gaps.
    """
    out: dict[int, dict] = {}
    order = [lbl for lbl, _, _ in MODELS if lbl != REPORT_ONLY_POOL]
    order.append(REPORT_ONLY_POOL)
    for label in reversed(order):          # preferred pools written last
        for r in per_model.get(label, []):
            d = out.setdefault(r["batter_id"], {})
            for k in ("batter_name", "batter_team_abbr", "pitcher_name",
                      "pitcher_id", "game_id"):
                v = r.get(k)
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    d[k] = v
    return out


def _consensus(per_model: dict[str, list[dict]]) -> tuple[list[dict], str, int]:
    """4-pool build_master_pools() + BA280 bolted on = 5-pool consensus.

    bts_dashboard is imported, never modified: build_master_pools filters
    by POOL_ORDER (4 labels), so BA280 is added as an extra dict key
    afterwards. filter_picks reads n_active off the dict it receives.
    """
    flat = [r for label, rows in per_model.items()
            if label != REPORT_ONLY_POOL for r in rows]
    pools = build_master_pools(flat)                      # exactly 4
    extra = per_model.get(REPORT_ONLY_POOL) or []
    if extra:
        pools[REPORT_ONLY_POOL] = tuple(
            sorted(extra, key=lambda r: -(r.get("prob") or 0.0))
        )
    if not pools:
        return [], "no model CSVs loaded", 0

    rows, summary = filter_picks(
        pools, str(TOP_N), "", 0, "all", "all", compact=True,
    )

    # Blended prob = mean across the pools that ranked this batter, which
    # is the requested tiebreak (filter_picks itself tiebreaks on
    # max-prob). Models are NOT calibrated to a common scale, so this is
    # an ordering device only — never present it as a probability.
    by_bid: dict[int, list[float]] = {}
    for pool in pools.values():
        for r in pool[:TOP_N]:
            by_bid.setdefault(r["batter_id"], []).append(r.get("prob") or 0.0)
    for r in rows:
        ps = by_bid.get(r["batter_id"]) or [r.get("prob") or 0.0]
        r["_blended"] = sum(ps) / len(ps)
        r["_pool_hits"] = sorted(
            label for label, pool in pools.items()
            if any(x["batter_id"] == r["batter_id"] for x in pool[:TOP_N])
        )
    canon = _canonical_display(per_model)
    for r in rows:
        r.update(canon.get(r["batter_id"], {}))

    rows.sort(key=lambda r: (-r["_consensus"], -r["_blended"],
                             r.get("batter_name") or ""))
    return rows[:TOP_N], summary, len(pools)


# ── context columns ──────────────────────────────────────────────────


def _add_context(picks: list[dict], slate: str) -> None:
    """Attach the four context columns in place. Every lookup fails soft
    to None so one missing file blanks a column instead of killing the
    report."""
    slate_ts = pd.to_datetime(slate)

    # 1. vs starter — career H2H, strict < slate_date (no same-day leak).
    try:
        h2h = load_h2h_career(slate_ts, DATA_DIR / "mlbStats.parquet")
        idx = {(int(r.batter_id), int(r.pitcher_id)): r
               for r in h2h.itertuples()}
    except Exception as e:
        print(f"  [warn] H2H unavailable ({e})")
        idx = {}
    for p in picks:
        rec = idx.get((p["batter_id"], int(p.get("pitcher_id") or -1)))
        abs_ = int(getattr(rec, "h2h_abs", 0) or 0) if rec else 0
        hits = int(getattr(rec, "h2h_hits", 0) or 0) if rec else 0
        # Same guard the dashboard applies: P3 demands a 10-AB sample,
        # everything else 3. Below that we show the AB count and no BA —
        # a 1-for-2 lifetime line is not a batting average.
        floor = 10 if p.get("model_short") in ("P3", "P3-OPT") else BA_DISPLAY_MIN_ABS
        p["h2h_abs"] = abs_
        p["h2h_ba"] = (hits / abs_) if abs_ >= floor and abs_ > 0 else None

    # 2. vs bullpen — opposing team's trailing-30g bullpen HIT RATE.
    #    Not ERA, not xwOBA. Opposing team = the starter's team.
    #
    #    TWO lookups, and the second is the load-bearing one. An exact
    #    (game_id, pitcher_id) match is right for a slate that has
    #    already been played, but pitcherYTD is built FROM box scores —
    #    so for today's games it holds nothing at all and every cell
    #    blanks. The fallback resolves the starter's team from their most
    #    recent appearance, which covers a forward-looking slate. That is
    #    still API-sourced (not the stale roster_master team labels) and
    #    self-corrects once a traded pitcher appears for his new club.
    #    Team resolution order matters. roster_master.json is synced from
    #    the API's currentTeam by run_pipeline's roster step, so it is the
    #    only source that is right the day after a trade. The box-score
    #    fallbacks below it lag until the pitcher appears for his new club
    #    — using them first put Chicago's bullpen against a Toronto start.
    try:
        bp = pd.read_parquet(LOOKUPS / "bullpen_hitrate.parquet")
        brate = dict(zip(bp.team_id.astype(int), bp.bullpen_hitrate_30g))
    except Exception as e:
        print(f"  [warn] bullpen rates unavailable ({e})")
        brate = {}
    current: dict[int, int] = {}
    try:
        roster = json.loads((DATA_DIR / "roster_master.json").read_text())
        for pid_s, info in roster.items():
            tid = info.get("team_id")
            if tid:
                current[int(pid_s)] = int(tid)
    except Exception as e:
        print(f"  [warn] roster team map unavailable ({e})")
    recent: dict[int, int] = {}
    try:
        pit = pd.read_parquet(DATA_DIR / "mlbStats_pitcherYTD.parquet",
                              columns=["game_date", "pitcher_id",
                                       "pitcher_team_id"])
        pit = pit.dropna(subset=["pitcher_team_id"])
        pit["game_date"] = pd.to_datetime(pit["game_date"])
        last = (pit.sort_values("game_date")
                   .drop_duplicates("pitcher_id", keep="last"))
        recent = {int(r.pitcher_id): int(r.pitcher_team_id)
                  for r in last.itertuples()}
    except Exception as e:
        print(f"  [warn] pitcher team fallback unavailable ({e})")
    n_stale = 0
    for p in picks:
        pid = int(p.get("pitcher_id") or -1)
        tid = current.get(pid)
        if tid is None:
            tid = recent.get(pid)
        elif recent.get(pid) is not None and recent[pid] != tid:
            n_stale += 1
        p["bullpen"] = brate.get(tid) if tid is not None else None
    if n_stale:
        print(f"  [ctx] bullpen: {n_stale} starter(s) recently traded — "
              "used current team, not last-appearance team")

    # 3+4. Slate file supplies game_id → (venue, day_night) for both the
    #      park join and the day/night flag. Read once, matched to the
    #      slate date so a stale file can't leak the wrong day.
    #      MERGE both slate files, don't stop at the first match. The
    #      real-lineup file only covers games whose lineups have posted
    #      (12 of 14 today), while the expected file covers the whole
    #      slate — breaking on the first hit blanked venue/day-night for
    #      every game the real file hadn't reached yet. Expected is laid
    #      down first so the real file overwrites it where both have a
    #      game.
    venue_of: dict[int, str] = {}
    dn: dict[int, str] = {}
    for fn in ("mlbStats_today_expected.parquet", "mlbStats_today.parquet"):
        fp = DATA_DIR / fn
        if not fp.exists():
            continue
        try:
            t = pd.read_parquet(fp, columns=["game_id", "game_date",
                                             "venue", "day_night"])
        except Exception:
            continue
        if str(pd.to_datetime(t["game_date"]).max().date()) != slate:
            continue                      # stale slate file — ignore it
        for r in t.itertuples():
            venue_of[int(r.game_id)] = r.venue
            dn[int(r.game_id)] = r.day_night

    # park_latest is keyed one row PER VENUE (45 venues, each carrying a
    # representative game_id) — NOT per slate game. Joining on game_id
    # matches nothing; venue is the real key.
    try:
        pk = pd.read_parquet(LOOKUPS / "park_latest.parquet")
        park_by_venue = dict(zip(pk.venue, pk.park_hits_factor))
    except Exception as e:
        print(f"  [warn] park factors unavailable ({e})")
        park_by_venue = {}
    for p in picks:
        gid = int(p.get("game_id") or -1)
        v = venue_of.get(gid)
        p["venue"] = v
        p["park"] = park_by_venue.get(v) if v else None
        p["day_night"] = dn.get(gid)


# ── yesterday ────────────────────────────────────────────────────────


def _latest_scored_slate() -> str | None:
    """Most recent past slate that has BOTH a history snapshot and
    ingested game events — i.e. the newest day we can actually score.

    This is deliberately NOT keyed to the prediction-CSV slate. The
    default pipeline flow no longer runs inference, so those CSVs sit a
    day behind while scoring has already moved on; anchoring here on
    "slate minus one" showed results two days stale. Keying off what was
    actually scored keeps this section current no matter how old the
    picks board is.

    Capped strictly before today so a slate whose games are still in
    progress can never be presented as a finished result.
    """
    dates = set()
    for _, _, prefix in MODELS:
        for f in HISTORY_DIR.glob(f"{prefix}_*.csv"):
            dates.add(f.stem.rsplit("_", 1)[-1])
    if not dates:
        return None
    p = DATA_DIR / "mlbStats.parquet"
    if not p.exists():
        return None
    try:
        ml = pd.read_parquet(p, columns=["game_date"])
        played = {str(d) for d in
                  pd.to_datetime(ml["game_date"]).dt.date.unique()}
    except Exception:
        return None
    cutoff = datetime.now().strftime("%Y-%m-%d")
    ok = sorted(d for d in dates if d in played and d < cutoff)
    return ok[-1] if ok else None


def _outcomes(date: str) -> tuple[dict[int, int], set[int]] | None:
    """(batter_id → hits, batters who played) for `date`. Any-hit truth,
    the actual BTS rule. None when the events aren't ingested yet."""
    p = DATA_DIR / "mlbStats.parquet"
    if not p.exists():
        return None
    ml = pd.read_parquet(p, columns=["game_date", "batter_id", "event"])
    ml["game_date"] = pd.to_datetime(ml["game_date"])
    day = ml[ml["game_date"] == pd.to_datetime(date)]
    if day.empty:
        return None
    hits = (day.assign(h=day["event"].isin(HIT_EVENTS_ML))
               .groupby("batter_id")["h"].sum().astype(int).to_dict())
    return {int(k): int(v) for k, v in hits.items()}, \
           {int(b) for b in day["batter_id"].unique()}


def _yesterday(today: str) -> dict | None:
    date = _latest_scored_slate()
    if not date:
        return None
    per_model, _ = _load_slate("history", date)
    if not per_model:
        return None
    picks, summary, npools = _consensus(per_model)
    truth = _outcomes(date)
    if truth is None:
        for p in picks:
            p["outcome"] = None
        return {"date": date, "picks": picks, "summary": summary,
                "npools": npools, "scored": False, "hits": 0, "n": len(picks)}
    hits, played = truth
    for p in picks:
        bid = p["batter_id"]
        p["outcome"] = ("HIT" if hits.get(bid, 0) >= 1 else "miss") \
            if bid in played else "DNP"
    n_hit = sum(1 for p in picks if p["outcome"] == "HIT")
    return {"date": date, "picks": picks, "summary": summary,
            "npools": npools, "scored": True, "hits": n_hit, "n": len(picks)}


# ── rendering ────────────────────────────────────────────────────────

CSS = """
:root{--bg:#fff;--fg:#1a1a1a;--mut:#6b7280;--line:#e5e7eb;--head:#f9fafb;
--hit:#059669;--miss:#dc2626;--dnp:#9ca3af;--accent:#1d4ed8;--warn:#92400e;
--warnbg:#fffbeb;--warnline:#fcd34d}
@media(prefers-color-scheme:dark){:root{--bg:#0f1115;--fg:#e5e7eb;
--mut:#9ca3af;--line:#272b33;--head:#171a20;--hit:#34d399;--miss:#f87171;
--dnp:#6b7280;--accent:#93b4ff;--warn:#fcd34d;--warnbg:#231d0c;
--warnline:#57430f}}
*{box-sizing:border-box}
body{margin:0;padding:28px 22px 60px;background:var(--bg);color:var(--fg);
font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1180px;margin:0 auto}
h1{font-size:21px;margin:0 0 2px;letter-spacing:-.01em}
h2{font-size:15px;margin:34px 0 10px;text-transform:uppercase;
letter-spacing:.06em;color:var(--mut)}
.sub{color:var(--mut);font-size:13px;margin:0 0 18px}
.note{background:var(--warnbg);border:1px solid var(--warnline);
border-left:3px solid var(--warn);color:var(--warn);padding:9px 12px;
border-radius:5px;font-size:12.5px;margin:0 0 20px}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;width:100%;font-size:13px;min-width:720px}
th{background:var(--head);text-align:left;font-weight:600;font-size:11px;
text-transform:uppercase;letter-spacing:.04em;color:var(--mut);
padding:8px 9px;border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:8px 9px;border-bottom:1px solid var(--line);white-space:nowrap}
tr:last-child td{border-bottom:none}
.num{text-align:right;font-variant-numeric:tabular-nums}
.rank{color:var(--mut);width:26px;text-align:right}
.name{font-weight:600}
.dim{color:var(--mut)}
.agree{font-weight:700;color:var(--accent)}
.HIT{color:var(--hit);font-weight:700}
.miss{color:var(--miss);font-weight:600}
.DNP{color:var(--dnp);font-style:italic}
.pill{display:inline-block;padding:1px 7px;border:1px solid var(--line);
border-radius:99px;font-size:11px;color:var(--mut)}
.tot{margin:10px 0 0;font-size:13px}
footer{margin-top:40px;padding-top:14px;border-top:1px solid var(--line);
color:var(--mut);font-size:11.5px}
"""


def _e(v) -> str:
    return html.escape("" if v is None else str(v))


def _f(v, spec: str, blank: str = "<span class='dim'>&mdash;</span>") -> str:
    """Format or fall back to a dash. Blank cells are intentional — an
    absent value is shown as nothing, never as 'N/A' clutter."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return blank
    try:
        return format(v, spec)
    except (TypeError, ValueError):
        return _e(v)


def _today_table(picks: list[dict], npools: int) -> str:
    head = ("<tr><th></th><th>Batter</th><th>Tm</th><th>Opposing starter</th>"
            "<th class='num'>Agree</th><th class='num'>Blend</th>"
            "<th class='num'>vs Starter</th><th class='num'>AB</th>"
            "<th class='num'>Opp pen</th><th class='num'>Park</th>"
            "<th>D/N</th></tr>")
    body = []
    for i, p in enumerate(picks, 1):
        pen = p.get("bullpen")
        body.append(
            f"<tr><td class='rank'>{i}</td>"
            f"<td class='name'>{_e(p.get('batter_name'))}</td>"
            f"<td class='dim'>{_e(p.get('batter_team_abbr'))}</td>"
            f"<td>{_e(p.get('pitcher_name'))}</td>"
            f"<td class='num agree'>{p['_consensus']}/{npools}</td>"
            f"<td class='num'>{_f(p.get('_blended'), '.3f')}</td>"
            f"<td class='num'>{_f(p.get('h2h_ba'), '.3f')}</td>"
            f"<td class='num dim'>{_f(p.get('h2h_abs'), 'd')}</td>"
            f"<td class='num'>{_f(pen * 100 if pen is not None else None, '.1f')}"
            f"{'%' if pen is not None else ''}</td>"
            f"<td class='num'>{_f(p.get('park'), '.3f')}</td>"
            f"<td class='dim'>{_e(p.get('day_night'))}</td></tr>"
        )
    return (f"<div class='scroll'><table>{head}{''.join(body)}</table></div>")


def _yest_table(y: dict) -> str:
    npools = y["npools"]
    head = ("<tr><th></th><th>Batter</th><th>Tm</th><th>Opposing starter</th>"
            "<th class='num'>Agree</th><th class='num'>Blend</th>"
            "<th class='num'>vs Starter</th><th>Result</th></tr>")
    body = []
    for i, p in enumerate(y["picks"], 1):
        oc = p.get("outcome")
        cell = f"<span class='{oc}'>{oc}</span>" if oc else \
            "<span class='dim'>not scored</span>"
        # BA280 snapshots carry 12 columns, so h2h_ba is simply absent —
        # rendered as a blank cell rather than an "N/A".
        h = p.get("h2h_ba")
        body.append(
            f"<tr><td class='rank'>{i}</td>"
            f"<td class='name'>{_e(p.get('batter_name'))}</td>"
            f"<td class='dim'>{_e(p.get('batter_team_abbr'))}</td>"
            f"<td>{_e(p.get('pitcher_name'))}</td>"
            f"<td class='num agree'>{p['_consensus']}/{npools}</td>"
            f"<td class='num'>{_f(p.get('_blended'), '.3f')}</td>"
            f"<td class='num'>{_f(h, '.3f', blank='')}</td>"
            f"<td>{cell}</td></tr>"
        )
    return f"<div class='scroll'><table>{head}{''.join(body)}</table></div>"


def render(slate: str, picks: list[dict], summary: str, npools: int,
           yest: dict | None, stale: bool) -> str:
    gen = datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>BTS morning report — {_e(slate)}</title>",
        f"<style>{CSS}</style></head><body><div class='wrap'>",
        f"<h1>BTS morning report</h1>",
        f"<p class='sub'>Slate {_e(slate)} &middot; generated {_e(gen)}</p>",
        "<div class='note'><strong>This report's ranking includes a 5th "
        "model (BA280) not present in the live dashboard &mdash; rankings "
        "may differ from <code>--console-picks</code>.</strong> Agreement "
        f"is out of {npools}; the dashboard's is out of 4.</div>",
    ]
    if stale:
        parts.append(
            "<div class='note'>Prediction CSVs are for "
            f"{_e(slate)}, which is not today. Re-run "
            "<code>run_pipeline.py --expected</code> (or "
            "<code>--predict-only</code>) to refresh the slate.</div>"
        )
    parts.append("<h2>Today &mdash; consensus top 10</h2>")
    if picks:
        parts.append(_today_table(picks, npools))
        parts.append(f"<p class='tot dim'>{_e(summary)}</p>")
    else:
        parts.append("<p class='dim'>No picks — no model CSVs loaded.</p>")

    parts.append("<h2>Yesterday &mdash; how the picks did</h2>")
    if not yest:
        parts.append("<p class='dim'>No prior slate snapshot found in "
                     "data/history/.</p>")
    elif not yest["scored"]:
        parts.append(f"<p class='dim'>Snapshot for {_e(yest['date'])} found, "
                     "but its game events aren't ingested yet — nothing to "
                     "score.</p>")
        parts.append(_yest_table(yest))
    else:
        rate = yest["hits"] / yest["n"] * 100 if yest["n"] else 0
        parts.append(f"<p class='sub'>Slate {_e(yest['date'])} &middot; "
                     f"<strong>{yest['hits']}/{yest['n']}</strong> picks got a "
                     f"hit ({rate:.0f}%)</p>")
        parts.append(_yest_table(yest))

    parts.append(
        "<footer>Agree = how many model pools ranked this batter in their "
        f"own top-{TOP_N}. Blend = mean probability across the pools that "
        "ranked them; models are not calibrated to a shared scale, so it "
        "orders picks but is not a probability. vs Starter = career batting "
        "average against today's starter, 2022&ndash;present, shown only at "
        f"&ge;{BA_DISPLAY_MIN_ABS} AB (&ge;10 for P3); the AB column gives "
        "the sample. Opp pen = opposing bullpen's hit rate allowed over its "
        "trailing 30 games &mdash; not ERA, not xwOBA. Park = park hit "
        "factor, 1.000 neutral.</footer></div></body></html>"
    )
    return "".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--open", action="store_true", dest="do_open",
                    help="Open the rendered report in a browser.")
    a = ap.parse_args()

    per_model, slate = _load_slate("live")
    if not per_model or slate is None:
        print("ERROR: no prediction CSVs found in data/ — run "
              "`run_pipeline.py --expected` first.", file=sys.stderr)
        return 1
    print(f"[report] slate {slate} · pools loaded: "
          f"{', '.join(sorted(per_model))}")

    picks, summary, npools = _consensus(per_model)
    _add_context(picks, slate)
    print(f"[report] consensus top-{len(picks)} over {npools} pools")

    yest = _yesterday(slate)
    if yest:
        print(f"[report] yesterday {yest['date']}: "
              + (f"{yest['hits']}/{yest['n']} hit" if yest["scored"]
                 else "not scored yet"))
    else:
        print("[report] no prior slate snapshot found")

    stale = slate != datetime.now().strftime("%Y-%m-%d")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(render(slate, picks, summary, npools, yest, stale))
    print(f"[report] wrote {a.out} ({a.out.stat().st_size // 1024} KB)")
    if a.do_open:
        webbrowser.open(a.out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
