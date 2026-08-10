# BTSmlb Workflow

Practical game-day guide. Pairs with
[FEATURE_GLOSSARY.md](FEATURE_GLOSSARY.md) (feature catalog) and
[WORKFLOW_OVERVIEW.md](WORKFLOW_OVERVIEW.md) (architecture).

The pipeline runs **5 active any-hit models** — LGBM-OPT, LGBM-26,
Phase 3 opt (P3-OPT), the v2 rebuild any-hit (v2r_a, "Rebuild"), and
BA280. The first four are retrained by the daily flow; BA280 is
predicted with but not auto-retrained. Legacy trainers and predict
scripts are excluded from this repo. The 2+ hits / parlay-backtest paths
have been removed entirely.

**The dashboard's consensus is 4-pool** (LGBM-OPT, LGBM-26, P3-OPT,
Rebuild) — BA280 is deliberately not a dashboard pool. The morning report
ranks over all 5, so its top-10 can differ from the grid's.

---

## Daily commands at a glance

| When | Command | What runs |
|---|---|---|
| **Morning, step 1** | `python run_pipeline.py` | Data refresh + score yesterday + retrain the 4 auto-retrained models, then render `data/morning_report.html` and open it in the browser. No slate, no dashboard, no landscapes — nothing blocks the terminal. |
| **Morning, step 2** | `python run_pipeline.py --expected` | Renders **both** pitcher landscapes (`statcast_trends.html` + `pitcher_landscape_3d.html`), synthesizes "expected" lineups, builds shared slate features, runs the 4 inference scripts, launches the dashboard (blocks until Ctrl-C). |
| **Check lineups** | `python py/check_lineups.py` | Which games have real lineups posted yet (+ probable pitchers). Decides whether it's worth running `--predict-only`. |
| **After lineups post** | `python run_pipeline.py --predict-only` | Skip ingest + retrain. Pull real lineups, rebuild the slate, re-run the 4 inference scripts, relaunch the dashboard on the actual slate. |
| **Morning report (ad-hoc)** | `python py/morning_report.py [--open]` | Regenerate `data/morning_report.html` from whatever slate the prediction CSVs currently hold. |
| **Console picks (ad-hoc)** | `python py/bts_dashboard.py --console [filters]` | Print the consensus picks table to stdout with configurable filters — no Dash server. See "Console picks". |
| **Score yesterday** | `python run_pipeline.py --score` | Score the 5 active models against actuals; print the ANY-HIT table and the time-grouped breakdown. |

Modifiers: append **`--no-open`** to write static HTML and skip the Dash
server; **`--no-retrain`** to skip the retrain step; **`--retrain-only`**
to only retrain.

**`--expected` is now opt-in.** A bare `run_pipeline.py` does data +
score + retrain and stops; the expected-lineup slate, the dashboard and
the two pitcher landscapes only render when you ask for them. (The old
`--no-expected` flag is retired — it's the default now, and is still
accepted as a no-op so old invocations don't break.)

All commands operate on the same `data/` dir and share the model
artifacts in `modeling/`.

---

## Full daily flow

1. **Morning (~7:30 AM MT) — data, scoring, retrain**
   ```
   python run_pipeline.py
   ```
   - Pulls schedule + box scores via `statsapi`; refreshes
     `statcast_raw`, `mlbStats`, all `data/lookups/`, and syncs
     `roster_master.json` against the API's current teams.
   - Scores yesterday's predictions (see the scoring caveat in step 4).
     Its stdout is suppressed — the morning report replaces it.
   - **Retrains the 4 auto-retrained models** (LGBM-OPT + LGBM-26 first,
     ~40s each; Phase 3 opt + v2 rebuild then train **in parallel**,
     ~4–6 min each). BA280 is not retrained here.
   - **Step 10:** renders `data/morning_report.html` and opens it. This
     step is best-effort — a failure prints a one-line warning and the
     pipeline still completes.
   - **Rough wall time:** ~8–12 min, dominated by ingest + retrain.

   **Then, when you want to look at the day:**
   ```
   python run_pipeline.py --expected
   ```
   - Renders both pitcher landscapes (`statcast_trends.html` and
     `pitcher_landscape_3d.html`).
   - Synthesizes probable lineups via `expected_lineups.py` →
     `mlbStats_today_expected.parquet`.
   - Builds `data/_slate_features.parquet` once, then runs the 4
     inference scripts against the expected slate.
   - Launches the Dash app (blocks until Ctrl-C).

2. **Check whether real lineups are up**
   ```
   python py/check_lineups.py
   ```
   - Lists each game's first-pitch time (MT), lineup state, and probable
     pitcher; prints how many are actionable and which the predict step
     would skip. Run it before deciding to re-predict on real lineups.

3. **After lineups post (~30 min before first pitch)**
   ```
   python run_pipeline.py --predict-only
   ```
   - Skips ingest + retrain. Reads real `mlbStats_today.parquet`,
     rebuilds the shared slate, re-runs the 4 inference scripts, and
     relaunches the dashboard on the locked-in slate.
   - **Rough wall time:** ~1–2 min (slate build + 4 inferences).

4. **Scoring yesterday (next morning, folded into the default run)**
   ```
   python run_pipeline.py --score      # or: python py/score_predictions.py [date]
   ```
   - Pulls yesterday's box scores, scores the 5 models against any-hit
     truth, prints the tables below. **Wall time:** under a minute.

---

## Active models (5)

All trained on 2022–2026 PA data with strict pre-cutoff `merge_asof`
joins for leak freedom. The 6 lineup-derived features
(`lineup`, `p_tto_decay_x_lineup`, `protection_ba`, `protection_ops`,
`surrounding_ba`, `b_walk_rate_50pa_x_protection_ba`) were removed in the
clean lineup ablation — see [FEATURE_GLOSSARY.md](FEATURE_GLOSSARY.md).
Feature counts below are asserted at train time, so they cannot drift
silently.

| Code | Target | Filter | Architecture | Features | Dashboard pool? | Auto-retrained? |
|---|---|---|---|---:|:---:|:---:|
| **LGBM-OPT** | got_hit_any | per-season BBE | LightGBM binary classifier (Optuna-tuned) | **79** | yes | yes |
| **LGBM-26** | got_hit_any | per-season BBE | LightGBM binary, reduced feature set | **26** | yes | yes |
| **P3-OPT** | got_hit_any | none at train time | Keras three-pathway numeric (no embeddings, Optuna-tuned) | **84** | yes | yes |
| **Rebuild** (v2r_a) | got_hit_any | static 250 career PA | Keras embedding + sigmoid | **77** | yes | yes |
| **BA280** | got_hit_any | entering-BA ≥ .280 rows | LightGBM binary | **77** | **no** | **no** |

| Code | Trainer | Artifact | Predict script | Output CSV | Scoring log |
|---|---|---|---|---|---|
| LGBM-OPT | `modeling/train_production_opt_anyhit.py` | `modeling/hit_model.opt_anyhit.joblib` | `py/predict_hits_opt.py` | `data/hit_predictions_opt_anyhit.csv` | `data/prediction_log_opt_anyhit.csv` |
| LGBM-26 | `modeling/train_production_opt_26.py` | `modeling/hit_model.opt_26.joblib` | `py/predict_hits_opt_26.py` | `data/hit_predictions_opt_26.csv` | `data/prediction_log_opt_26.csv` |
| P3-OPT | `modeling/train_phase3_opt.py` | `modeling/phase3_opt_anyhit.keras` | `py/predict_hits_opt.py` | `data/hit_predictions_phase3_opt.csv` | `data/prediction_log_phase3_opt.csv` |
| Rebuild | `modeling/rebuild_embedding_v2_anyhit.py` | `modeling/rebuild_embedding_v2_anyhit.keras` | `py/predict_hits_rebuild_v2.py` | `data/hit_predictions_rebuild_v2_anyhit.csv` | `data/prediction_log_rebuild_v2_anyhit.csv` |
| BA280 | `modeling/train_production_v1_ba280.py` | `modeling/hit_model.v1_anyhit_ba280.joblib` | `py/predict_hits_v1_ba280.py` | `data/hit_predictions_v1_ba280.csv` | `data/prediction_log_v1_ba280.csv` |

`predict_hits_opt.py` runs both LGBM-OPT and P3-OPT in one pass (each
slices its own `feature_cols` out of the shared slate);
`predict_hits_opt_26.py`, `predict_hits_rebuild_v2.py` and
`predict_hits_v1_ba280.py` each run one model.

P3-OPT's 84 features split **RECENCY 27 · PITCHER 37 · CONTEXT 20**.

---

## Console picks

Two ways to get the picks as text instead of the browser grid:

- **`--console-picks`** — a hardcoded Top-10 TGT-only consensus, passed by
  `run_pipeline.py --predict-only`. The default flow no longer launches the
  dashboard, so it prints nothing there — use the morning report instead.
- **`--console`** — the configurable variant for ad-hoc use:
  ```
  python py/bts_dashboard.py --console [filters]
  ```

| Filter | Values | Effect |
|---|---|---|
| `--model` | `all`, a pool label (`LGBM-OPT` / `LGBM-26` / `P3-OPT` / `Rebuild`), or a group key (`lgbm_opt` / `lgbm_26` / `p3_opt` / `rebuild`) | Restrict the active pool set; the consensus denominator rescales. |
| `--top-n` | integer or `all` (default 10) | Per-pool cap + final row cap. |
| `--team` | team abbr (e.g. `PHI`) | Show every qualified batter for that team. |
| `--target` | `all`, `TGT`, etc. | PxQ trajectory-tier filter on the opposing starter. |
| `--sort` | `col[:asc|:desc],…` | Custom sort order. |

Filters compose. `python py/bts_dashboard.py --test` runs `filter_picks`
against synthetic fixtures (no Dash / data load) — use it after any
filter change.

---

## Dashboard (`py/bts_dashboard.py`)

Two tabs: **Picks** (the 4 dashboard pools in one grid) and **H2H
Context** (per-matchup career H2H scanner). Launched by `--expected` and
`--predict-only` only — **not** by the default flow. Standalone via
`python py/bts_dashboard.py --port 8050`.

BA280 is not a dashboard pool: the Agree counts and tint thresholds are
always 4-pool. Only `py/morning_report.py` ranks over all 5.

### Picks-tab filters

All five compose through one pure function (`filter_picks`):

| Filter | Values | Effect |
|---|---|---|
| **Top-N picks** | 5, 10, 15, 20, All | Per pool, keep only that pool's top-N by its own probability ordering. |
| **Filter by team** | All + every team on the slate | Show every qualified batter for the selected team across pools. |
| **Filter by model** | All + each of the 4 pools + group keys | Restrict the active pool set; consensus denominator rescales. |
| **Pitcher target** (PxQ) | All / TARGET only / TARGET + OPPORTUNITY / Exclude AVOID | Filter rows by the opposing starter's trajectory tier (below). |
| **Games at or after** | All + each first-pitch time | Filter by Mountain-Time game start. Useful for late picks. |
| **Compact** (checkbox) | on / off | Dedup to one row per batter (highest-prob row across pools). |

### Consensus column ("Agree")

`X/N` where N = active pools (after the model filter, max 4) and X = how
many have this batter in their top-N. With all 4 active the tier cutoffs
are `(most, some) = (3, 2)`. Tints: cornflower blue `X==N`, green
"most", yellow "some". Default sort: consensus desc → max-prob desc →
batter name asc.

---

## Trajectory-based pitcher classification (PxQ)

Each starter on the slate gets a **trajectory tier + arrow** from
`classify_pitcher_trajectory` (in `py/feature_helpers.py`), computed on
the pitcher's **25 / 50 / 100 / 150 PA** rolling xwOBA-allowed. Higher
xwOBA allowed = more hittable = better for a hit pick. Classification is
**absolute** (not slate-relative): the short windows (25/50) are the
recent stretch, the long windows (100/150) the baseline. Patterns are
checked in order, first match wins (`tol = 0.015`):

| Pattern | Condition (xwOBA windows) | Tier | Arrow |
|---|---|---|---|
| COLLAPSING | 25 > 50 AND 50 > 100 (getting worse everywhere) | **TGT** | ↘ |
| SURGING | 25 > 50 AND 25 > 100, with 100 ≥ 150 | **TGT** | ↗ |
| CONSISTENTLY_BAD | 25, 50, 100 all ≥ .320 | **TGT** | = |
| ONE_BAD_GAME | 25 > 50+.040 but 50 & 100 < .310 | **CAU** | → |
| ONE_GOOD_GAME | 25 < 50−.040 but 50 & 100 ≥ .310 | **OPP** | ← |
| IMPROVING | 25 < 50 AND 50 < 100 (getting better everywhere) | **CAU** | ↗ |
| COOLING | 25 < 50 AND 25 < 100, with 100 ≤ 150 | **AVD** | ↗ |
| CONSISTENTLY_GOOD | 25, 50, 100 all < .290 | **AVD** | = |
| NEUTRAL | none above → absolute tier on 100 PA: ≥.349 TGT, ≥.319 OPP, ≥.289 CAU, else AVD | tier | (none) |

Tiers, most-exploitable → least: **TGT** (target) → **OPP** (opportunity)
→ **CAU** (caution) → **AVD** (avoid). Debut / no-history starters return
no classification and are handled by the STALE/DL overlay upstream. The
same classifier drives the dashboard PxQ column, the `--console`
`--target` filter, and `py/pitcher_landscape.py` (2D + 3D xwOBA scatter).

---

## Scoring output

`python run_pipeline.py --score` (or `python py/score_predictions.py
[date]`) prints, in order:

1. `Scoring predictions for YYYY-MM-DD`
2. Per-pick history snapshots saved to `data/history/` (forward-only).
3. **ANY-HIT table** — each model's AUC + Top-1/2/3/5/10/20 hit rates:

   ```
   ================================================================
   ANY-HIT — 2026-05-19
   ================================================================
     Model      AUC    Top-1  Top-2  Top-3  Top-5  Top-10  Top-20
     -------------------------------------------------------------
     LGBM-OPT   0.69x  1/1    2/2    3/3    5/5    9/10    13/20
     P3-OPT     0.6xx  1/1    1/2    2/3    4/5    8/10    15/20
     v2r_a      0.6xx  1/1    2/2    2/3    4/5    7/10    14/20
   ```

4. **Time-grouped breakdown** — the same models sliced into MT
   game-time windows, so you can tell whether a hit-rate came from the
   early slate (pickable in the morning) vs the late-night games.
5. Per-model forward-only logs updated (one per active model):
   `prediction_log_opt_anyhit.csv`, `prediction_log_opt_26.csv`,
   `prediction_log_phase3_opt.csv`, `prediction_log_rebuild_v2_anyhit.csv`,
   `prediction_log_v1_ba280.csv`.

### Drift monitor

After scoring, `check_accuracy_drift()` compares each model's rolling
7-day top-1 / top-5 rate against its season mean. A recent window > 10 pp
below season mean (with > 14 scored rows) prints a one-line
`⚠ ACCURACY DROP:` warning — consider retraining.

---

## Retraining

Folded into the default `python run_pipeline.py`. To retrain only:

```
python run_pipeline.py --retrain-only
```

Or invoke a trainer directly:

```
python modeling/train_production_opt_anyhit.py   # LGBM-OPT  (79 feats)
python modeling/train_production_opt_26.py       # LGBM-26   (26 feats)
python modeling/train_phase3_opt.py              # P3-OPT    (84 feats)
python modeling/rebuild_embedding_v2_anyhit.py   # Rebuild   (77 feats)
python modeling/train_production_v1_ba280.py     # BA280     (77 feats)
```

| Model | Time |
|---|---|
| LGBM-OPT + LGBM-26 (LightGBM, train first) | ~40s each |
| P3-OPT + Rebuild (Keras, train in parallel) | ~4–6 min each |

After retraining, the matching `predict_hits_*` script reads the new
artifact on the next run — no flag flip. Re-run `build_slate_features.py`
(the default pipeline does this) so `_slate_features.parquet` matches the
retrained feature sets.

---

## Useful side scripts

| Script | Purpose |
|---|---|
| `py/check_lineups.py [date]` | Which games have lineups posted yet, with probable pitchers + actionable count. Decide whether to run `--predict-only`. |
| `py/early_games.py` | Early-slate viewer (sorts by first-pitch time). |
| `py/pitcher_landscape.py` | Standalone pitcher xwOBA trajectory scatter (2D + 3D). Called automatically by `run_pipeline.py`. |
| `py/expected_lineups.py` | Synthesizes `mlbStats_today_expected.parquet` from probable starters + recent batting orders. |
| `py/build_slate_features.py` | Builds the shared `_slate_features.parquet` consumed by all 4 inference scripts. |
| `py/morning_report.py [--open]` | Rebuilds `data/morning_report.html` (5-pool consensus + yesterday's results). Run by the default flow as step 10. |
| `py/bts_dashboard.py --test` | Run `filter_picks()` against synthetic fixtures — deterministic, no Dash/data load. |

---

## Data layout

Everything the pipeline writes lives in `data/`. Key files:

| File | What |
|---|---|
| `data/mlbStats.parquet` | Per-PA history 2022 → today. The H2H + platoon-split source. |
| `data/statcast_raw.parquet` | Per-pitch statcast; source for all PA-window rolling features + the trajectory windows. |
| `data/mlbStats_today.parquet` | Today's locked lineups. |
| `data/mlbStats_today_expected.parquet` | Today's synthesized (probable) lineups. |
| `data/mlbStats_pitcherYTD.parquet` | Per-(pitcher, game) YTD with `pitcher_team_id`, used by bullpen aggregates. |
| `data/_slate_features.parquet` | Shared per-(batter, game) feature frame built once per run; the 3 inference scripts read it (fast-path). |
| `data/roster_master.json` | Player ID → name → **current** team. Synced against the MLB API's `currentTeam` every run, so a traded player's label is right immediately rather than lagging until he next appears in a box score. |
| `data/hit_predictions_*.csv` | Daily slates per active model (see model table above). |
| `data/prediction_log_*.csv` | Per-model forward-only scoring history. |
| `data/history/*_YYYY-MM-DD.csv` | Date-stamped per-pick snapshots saved at score time. |
| `data/morning_report.html` | Morning report — 5-pool consensus top-10 + how yesterday's picks did. Written by step 10. |
| `data/bts_heatmap*.html`, `data/h2h_context*.html`, `data/pitcher_landscape*.html` | Static fallbacks for offline viewing. |

> `data/mlbStats_batterYTD.parquet` previously fed the lineup-protection
> features; those are **retired**, so it is no longer read by any active
> model.

---

## When something's wrong

| Symptom | Likely cause / fix |
|---|---|
| Filter behaves wrong in browser | `python py/bts_dashboard.py --test`. If it passes, the logic is fine and the issue is dropdown wiring or row data; if it fails, the failing test names the broken gate. |
| Inference fails with "Missing features: …" | A feature was added to a trainer but not the matching inference builder, or `_slate_features.parquet` is stale. Re-run `build_slate_features.py`; check the helper's `merge_asof` call site. |
| Feature-count assert fires on retrain | A feature list drifted from its asserted count (79 / 26 / 84 / 77 / 77). Check the `FEATURE_COLS` / pathway lists against [FEATURE_GLOSSARY.md](FEATURE_GLOSSARY.md). |
| Drift warning fires for one model | Check that model's `prediction_log_*.csv` rolling top-1 / top-5 window. If the data truly drifted (e.g. a new pitcher class), retrain. |
| H2H counts look low for a known matchup | `mlbStats.parquet` starts 2022-04-07; pre-2022 PAs are missing. `load_h2h_career` is correct; the data window is the limit. |
