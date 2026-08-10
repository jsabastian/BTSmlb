# BTSmlb — Architecture Overview

High-level map of the system. For day-to-day commands see
[WORKFLOW.md](WORKFLOW.md); for the feature catalog see
[FEATURE_GLOSSARY.md](FEATURE_GLOSSARY.md).

---

## What the system does

Predicts which MLB batters get **at least one hit today**, for the "Beat the
Streak" game. **Five models** score every batter × probable-starter matchup on
the slate; a dashboard surfaces cross-model consensus picks. Predictions are
written each morning, scored against the previous day's results the next
morning, and the rolling hit rate feeds a drift monitor.

---

## 1. Data pipeline flow

All raw I/O is centralized in `run_pipeline.py` and `src/`. Two external
sources feed one canonical training frame plus a per-day slate frame.

```
                ┌──────────────────────────┐
                │  pybaseball / Statcast   │  pitch-level (2022 → today)
                │  src/statcast.py         │
                └────────────┬─────────────┘
                             │
  ┌──────────────────────────┴──────────────────────────┐
  │  src/scrapers.py                                    │
  │  ├─ MLB Stats API  (schedule, lineups, box scores)  │
  │  └─ Park / ump / weather derivation                 │
  └──────────────────────────┬──────────────────────────┘
                             ▼
              ┌──────────────────────────┐
              │  run_pipeline.py         │  orchestrator
              │  build_ml_frame()        │ → mlb_ts.parquet   (training, 2022→)
              │  build_predict_frame()   │ → mlbStats_predict*.parquet (slate)
              └──────────────────────────┘
```

Both sources are public and unauthenticated — no API keys anywhere in this
repo.

### Canonical artifacts written to `data/`

| File | Purpose |
|---|---|
| `statcast_raw.parquet` | Pitch-level Statcast events (long history) |
| `statcast_batter_rolling.parquet` | Per-batter PA-window rollups |
| `statcast_pitcher_rolling.parquet` | Per-pitcher PA-window rollups |
| `mlbStats.parquet` | Per-PA game ledger; H2H + platoon-split source |
| `mlb_ts.parquet` | Final training frame (target + features + game_date) |
| `mlbStats_predict.parquet` | Today's slate, post-lineup (actual lineup cards) |
| `mlbStats_predict_expected.parquet` | Today's slate, pre-lineup (synthesized) |
| `mlbStats_today*.parquet` | Per-batter today snapshot |
| `mlbStats_batterYTD` / `_pitcherYTD.parquet` | Per-(player, game) YTD totals |
| `roster_master.json` | Player ID ↔ name ↔ **current** team |
| `schedule_today.parquet` | Today's game states |
| `lookups/*.parquet` | Pre-computed lookups (park, ump, bullpen, matchup, …) |

> **`mlbStats_batterYTD.parquet` is the RAW, pre-shift frame** — its `avgYTD`
> and `hitsYTD` *include* the current game. The leak-free, shifted values live
> in `mlb_ts.parquet`. Never use the batterYTD columns directly as a pre-game
> stat. The two production consumers are safe: training reaches it via
> `merge_asof(..., allow_exact_matches=False)`, and inference uses
> latest-per-batter, where the current game hasn't happened yet.

### Slate modes — same code, different lineup source

- `run_pipeline.py` (no flag) → refreshes data, scores yesterday, retrains.
  **Does not build a slate.**
- `--expected` → synthesizes each team's likely lineup card via
  `expected_lineups.py` (most recent game vs a same-handed starter);
  ~85–90% accurate, used for morning planning before lineups post.
- `--predict-only` → uses real posted lineups; filters out started games.

---

## 2. Feature engineering pipeline

All feature computation lives in **`py/feature_helpers.py`** — one module
imported by every training and inference script. Single source of truth.

### The merge_asof contract

Every feature is a **per-(player_id, game_date) snapshot** of what was known
*before* that game:

```python
pd.merge_asof(
    target.sort_values("game_date"),
    feature_snapshot.sort_values("game_date"),
    by="player_id",
    on="game_date",
    direction="backward",
    allow_exact_matches=False,   # critical: prevents leakage
)
```

This keeps training and inference distributions identical and stops future
information leaking across the join.

### Feature groups

See [FEATURE_GLOSSARY.md](FEATURE_GLOSSARY.md) for the authoritative
inventory, including which features have been retired.

| Group | Helper |
|---|---|
| Categorical / context | inline |
| Batter PA-rolling (xwOBA, EV, hit-rate + same-window deltas) | `compute_rolling_window_features` |
| Pitcher PA-rolling (xwOBA, EV, hit-rate + deltas) | `compute_rolling_window_features` |
| Pitcher put-away | `compute_pitcher_putaway` |
| Bullpen aggregates | `compute_bullpen_aggregates` |
| Batter vs pitch-type | `compute_batter_pitchtype_features` |
| Pitcher last-3-starts BA | `compute_pitcher_l3_ba` |
| Times-Through-Order | `compute_pitcher_tto_snapshot` / `compute_batter_tto_snapshot` |
| Zone discipline | `compute_batter_zone_discipline` / `compute_pitcher_zone_attack` |
| Platoon splits | `compute_batter_platoon_splits` / `compute_pitcher_platoon_splits` |
| H2H career (P3 only) | `load_h2h_career` |
| Slate-relative pitcher xwOBA (P3 only) | `latest_pitcher_xwoba` |

**Retired helpers** — still defined and importable so legacy scripts resolve,
but **called by no active builder**: `compute_team_ba_7d` (`team_ba_7d`),
`compute_batter_walk_rate`, `compute_pitcher_contact_rate`, and
`compute_lineup_protection` (raises if called). `team_ba_7d` in particular is
absent from both `mlb_ts.parquet` and `_slate_features.parquet` — it is dead
code, not a live feature.

### Inference mirrors training

`py/build_slate_features.py` builds `data/_slate_features.parquet` **once** per
run; each inference script slices its own `FEATURE_COLS` out of that shared
frame (falling back to its own builder if the cache is absent).

---

## 3. The five models

All predict a per-batter probability of "at least one hit today"
(`got_hit_any`), train on `mlb_ts.parquet` over **2022–2026**, and use the
merge_asof contract above for leak freedom.

| Code | Architecture | Features | Trainer | Artifact | Predict script | Output CSV | Scoring log |
|---|---|---:|---|---|---|---|---|
| **LGBM-OPT** | LightGBM binary (Optuna-tuned) | **79** | `modeling/train_production_opt_anyhit.py` | `hit_model.opt_anyhit.joblib` | `py/predict_hits_opt.py` | `hit_predictions_opt_anyhit.csv` | `prediction_log_opt_anyhit.csv` |
| **LGBM-26** | LightGBM binary, reduced feature set | **26** | `modeling/train_production_opt_26.py` | `hit_model.opt_26.joblib` | `py/predict_hits_opt_26.py` | `hit_predictions_opt_26.csv` | `prediction_log_opt_26.csv` |
| **P3-OPT** | Keras three-pathway numeric, no embeddings | **84** | `modeling/train_phase3_opt.py` | `phase3_opt_anyhit.keras` | `py/predict_hits_opt.py` | `hit_predictions_phase3_opt.csv` | `prediction_log_phase3_opt.csv` |
| **Rebuild** (v2r_a) | Keras embedding + sigmoid | **77** | `modeling/rebuild_embedding_v2_anyhit.py` | `rebuild_embedding_v2_anyhit.keras` | `py/predict_hits_rebuild_v2.py` | `hit_predictions_rebuild_v2_anyhit.csv` | `prediction_log_rebuild_v2_anyhit.csv` |
| **BA280** | LightGBM binary, entering-BA ≥ .280 rows | **77** | `modeling/train_production_v1_ba280.py` | `hit_model.v1_anyhit_ba280.joblib` | `py/predict_hits_v1_ba280.py` | `hit_predictions_v1_ba280.csv` | `prediction_log_v1_ba280.csv` |

`predict_hits_opt.py` runs LGBM-OPT and P3-OPT in one pass (each slices its own
`FEATURE_COLS` from the shared slate).

**Only the first four are retrained by the daily flow** (`TRAIN_SCRIPTS`).
BA280 is predicted with but not auto-retrained; run its trainer directly when
you want to refresh it.

P3-OPT's 84 features split across pathways: **RECENCY 27 · PITCHER 37 ·
CONTEXT 20**. Feature counts are asserted at train time — e.g.
`assert len(FEATURE_COLS) == 79` — so a drifted list fails loudly.

Keras runs on the **PyTorch** backend (`KERAS_BACKEND="torch"`).

---

## 4. Dashboard components

`py/bts_dashboard.py` is a single Dash app with two tabs, consuming the
prediction CSVs at startup.

### Picks tab — a **4-pool** consensus

`POOL_ORDER = ("LGBM-OPT", "LGBM-26", "P3-OPT", "Rebuild")`. For each pool the
app re-sorts by `prob` descending and assigns a within-pool rank (the upstream
`rank` column is **not trusted**). Filters then apply in a pure, deterministic
order through the module-level `filter_picks()`.

> **BA280 is not a dashboard pool.** It produces a CSV and a scoring log, and
> it participates in the morning report's 5-pool ranking, but the live grid,
> the Agree counts and the tint thresholds are all 4-pool. The two rankings can
> and do differ.

| Filter | Logic |
|---|---|
| Top-N | Within-pool prob rank ≤ N (5 / 10 / 15 / 20 / All) |
| Team | Batter team == selection |
| Model | Pool ∈ selection. Groups: `lgbm_opt`, `lgbm_26`, `p3_opt`, `rebuild` |
| Pitcher target (PxQ) | Opposing starter's trajectory tier |
| Time | Game start at/after a Mountain-Time cutoff |
| Compact | Dedup to one row per batter (highest-prob row) |
| Elite | View-only overlay; does **not** change consensus counts |

#### Consensus column ("Agree")

`X/N` where N = active pools after the model filter, X = how many have this
batter in their top-N. Thresholds adapt to N:

- `most = max(1, N − max(1, N // 4))`
- `some = max(1, (N + 1) // 2)`

For N=4 that is `(3, 2)`. Sort: consensus desc → max-prob desc → name asc.

`python py/bts_dashboard.py --test` exercises `filter_picks()` against
synthetic fixtures — no Dash, no data load.

#### PxQ classifier — absolute trajectory, not slate-relative

`classify_pitcher_trajectory()` in `py/feature_helpers.py` reads the starter's
**25 / 50 / 100 / 150 PA** rolling xwOBA-allowed and pattern-matches a
trajectory (COLLAPSING, SURGING, CONSISTENTLY_BAD, …), first match wins. Tiers
run **TGT → OPP → CAU → AVD**, most exploitable to least. Classification is
**absolute**, against fixed xwOBA thresholds — it is *not* a percentile rank
against the rest of the slate. The full pattern table is in
[WORKFLOW.md](WORKFLOW.md).

`latest_pitcher_xwoba(sc, windows=(100, 150))` supplies the snapshot; it is a
display/classifier input only and never a training feature.

#### Player team labels

Team labels resolve from `roster_master.json`, which `run_pipeline.py` syncs
against the MLB API's `currentTeam` on every run. This matters at the trade
deadline: box-score-derived team ids lag until a traded player actually appears
for his new club, so a pitcher traded Tuesday and starting Thursday would
otherwise display his old club. The dashboard prefers the synced roster and
falls back to the box-score value for anyone the roster doesn't know.

### H2H Context tab

Career H2H BA / ABs for the matchup, pitcher's last-3-start BA allowed, and
per-pitch-type breakdowns. H2H comes from `load_h2h_career()` with a strict
`<` date cutoff. Note `mlbStats.parquet` begins 2022-04-07, so "career" means
2022-forward — most matchups carry very few ABs, and the display guards below
`BA_DISPLAY_MIN_ABS`.

### Standalone HTML artifacts (not Dash)

| File | Produced by |
|---|---|
| `data/morning_report.html` | `py/morning_report.py` — consensus picks + yesterday's results |
| `data/bts_heatmap*.html` | `bts_dashboard.py` static fallback (Picks) |
| `data/h2h_context*.html` | `bts_dashboard.py` static fallback (H2H) |
| `data/statcast_trends.html` | `pitcher_landscape.py` — 2D xwOBA trajectory scatter |
| `data/pitcher_landscape_3d.html` | `pitcher_landscape.py` — 3D variant |

`*_expected.html` variants are written when the slate is the synthesized one.

---

## 5. Scoring system

`py/score_predictions.py` runs each morning as step 8 of the default flow.

```
history snapshots              Yesterday's box scores
(data/history/*_<date>.csv)    (mlbStats.parquet, refreshed this run)
        │                              │
        └──────────────┬───────────────┘
                       ▼
            join on (game_date, batter_id)
                       ▼
              got_hit_any = (H ≥ 1)
                       ▼
        per-model AUC + Top-1/2/3/5/10/20/50
                       ▼
              append to prediction_log_*.csv
```

Per-pick snapshots are copied into `data/history/` at the **start** of the
scoring run, before inference can overwrite the day's CSVs, and are guarded by
a `game_date` match so a stale board can't be filed under the wrong date.

### Logs maintained

One forward-only log per model: `prediction_log_opt_anyhit.csv`,
`prediction_log_opt_26.csv`, `prediction_log_phase3_opt.csv`,
`prediction_log_rebuild_v2_anyhit.csv`, `prediction_log_v1_ba280.csv`.

> The drift monitor `check_accuracy_drift()` gates on a top-level
> `data/prediction_log.csv`, which **no longer exists** — only the per-model
> logs do. The monitor is therefore currently inert. Same for
> `score_consensus()`, whose `CONSENSUS_POOLS` still points at four retired
> CSVs (`hit_predictions.csv`, `_rebuild.csv`, `_v1.csv`, `_rebuild_v1.csv`);
> with none present it returns `None` and the consensus block never prints.
> Both are known-dead paths, left documented rather than silently misleading.

### Metrics files

Each trainer writes `data/<model>_metrics.json` (val AUC / log-loss, feature
importance summary, training-universe range) alongside its artifact. These are
regenerated on every retrain and are not versioned.

---

## 6. Daily orchestration

`run_pipeline.py` default flow, 10 steps:

| Step | What |
|---|---|
| 1–7 | Data refresh: statcast, mlbStats, YTD frames, all `data/lookups/`, roster sync |
| 8 | Score yesterday's predictions (stdout suppressed — see step 10) |
| 9 | Retrain the 4 `TRAIN_SCRIPTS` models |
| **10** | Render `data/morning_report.html` and open it |

Step 10 is best-effort and fully isolated: any failure prints a one-line
`⚠ Morning report failed to generate: …` and the run still succeeds, because
scoring and the retrained models are already durable by then.

The slate, dashboard and pitcher landscapes are **opt-in** via `--expected`.
See [WORKFLOW.md](WORKFLOW.md) for the full command set.

---

## Project layout

Only what ships in this repo. Generated data, trained model artifacts,
experimental sweeps and retired scripts are gitignored.

```
BTSmlb/
├── README.md                   # setup + cold-start warning
├── WORKFLOW.md                 # daily commands + dashboard guide
├── WORKFLOW_OVERVIEW.md        # this file — architecture
├── FEATURE_GLOSSARY.md         # complete feature catalog
├── requirements.txt
├── run_pipeline.py             # orchestrator (all modes)
│
├── src/
│   ├── scrapers.py             # MLB Stats API + park/ump/weather
│   └── statcast.py             # pybaseball wrapper, incremental cache
│
├── py/
│   ├── feature_helpers.py      # ★ canonical feature module
│   ├── build_slate_features.py # shared _slate_features.parquet
│   ├── picks_enrichment.py     # display enrichment for prediction CSVs
│   ├── bts_dashboard.py        # Dash app (Picks + H2H tabs)
│   ├── morning_report.py       # morning_report.html generator
│   ├── score_predictions.py    # scoring + history snapshots
│   ├── pitcher_landscape.py    # 2D + 3D xwOBA trajectory scatter
│   ├── expected_lineups.py     # synthesize lineup cards pre-post
│   ├── check_lineups.py        # which games have lineups yet
│   ├── early_games.py          # early-slate viewer
│   ├── bbe_filter.py           # per-season BBE qualification filter
│   ├── _v1_retired_features.py # feature list shared by the BA280 path
│   ├── predict_hits_opt.py         # LGBM-OPT + P3-OPT
│   ├── predict_hits_opt_26.py      # LGBM-26
│   ├── predict_hits_rebuild_v2.py  # Rebuild (v2r_a)
│   └── predict_hits_v1_ba280.py    # BA280
│
├── modeling/                   # the 5 active trainers
│   ├── train_production_opt_anyhit.py
│   ├── train_production_opt_26.py
│   ├── train_phase3_opt.py
│   ├── rebuild_embedding_v2_anyhit.py
│   └── train_production_v1_ba280.py
│
└── data/                       # gitignored EXCEPT:
    ├── lookups/                # park, ump, bullpen, matchup, … (shipped)
    └── roster_master.json      # player → name → current team (shipped)
```

Everything else under `data/` — `statcast_raw.parquet`, `mlb_ts.parquet`, the
`history/` snapshots, prediction CSVs and logs — is generated locally by
`python run_pipeline.py`.
