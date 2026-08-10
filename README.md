# BTSmlb — MLB Batter Hit Prediction

A daily pipeline for MLB's **Beat the Streak**, which asks a single question:
which batter is most likely to record at least one hit today?

It ingests Statcast pitch-level data and StatsAPI box scores back to 2022,
engineers ~150 batter / pitcher / park / matchup features, and trains four
production models — two LightGBM variants, a multi-pathway Keras network, and
an embedding model — each predicting a batter's probability of an any-hit
outcome. Picks are ranked by **cross-model consensus**: how many models
independently place a batter in their own top-N. Results are surfaced through
an interactive Dash board, a pitcher-matchup landscape, and a morning HTML
report, and every slate is scored against actual results the next day.

---

## Setup

```bash
git clone <your-fork-url>
cd BTSmlb

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires **Python 3.11+**. Keras runs on the **PyTorch** backend
(`KERAS_BACKEND="torch"` is set in code) — TensorFlow is not used.

---

## ⚠️ Cold start — read this before your first run

**What ships with this repo:** code only, plus two small runtime inputs —
`data/lookups/` (~2 MB) and `data/roster_master.json` (~0.3 MB).

**What does not ship:**

- **Historical/training data.** `data/statcast_raw.parquet` alone is ~466 MB,
  with `mlb_ts.parquet` (~50 MB) and the rolling Statcast parquets (~30 MB)
  on top. All of it is derived from public APIs and is rebuilt by the
  pipeline.
- **Trained model artifacts.** No `.joblib` or `.keras` files are included.
  A clone retrains locally (see *Retraining* below).

**Your first full pipeline run will trigger a multi-hour Baseball Savant pull
via `pybaseball`,** fetching pitch-level data from 2022 forward in chunks. Plan
for it to run unattended, and be considerate of the upstream API.

> **Not verified end-to-end.** The cold-start path is written — 
> `fetch_statcast_incremental()` in `src/statcast.py` starts from an empty
> cache and chunks forward from `START_YEAR = 2022` — but it **has not been
> executed from a genuinely empty `data/` directory**. Treat the first run as
> untested: expect to debug it, and don't assume a clean bootstrap. If you hit
> problems, the incremental fetch is resumable, so re-running picks up from the
> last completed chunk rather than starting over.

Because model artifacts are absent, the predict and dashboard steps will not
produce output until at least one training run has completed.

---

## Daily use

The workflow is two commands, deliberately split.

**1. Morning — data, scoring, retrain:**

```bash
python run_pipeline.py
```

Refreshes Statcast + StatsAPI data, scores yesterday's predictions against
actual results, retrains the production models, and writes
`data/morning_report.html` (opening it in your browser). It stops there — no
slate is built and nothing blocks the terminal.

**2. When you want today's board:**

```bash
python run_pipeline.py --expected
```

Renders both pitcher landscapes, synthesizes expected lineups, builds shared
slate features, runs the inference scripts, and launches the interactive Dash
dashboard (blocks until Ctrl-C).

**3. After real lineups post:**

```bash
python py/check_lineups.py              # how many games are actionable yet
python run_pipeline.py --predict-only   # re-predict on real lineups
```

### Useful flags

| Flag | Effect |
|---|---|
| `--score` | Re-score only; no fetch, no retrain |
| `--retrain-only` | Retrain the production models only |
| `--no-retrain` | Data refresh + scoring, skip retrain |
| `--no-open` | Write static HTML instead of serving the Dash app |

---

## Retraining

Trained artifacts are intentionally not versioned. The default daily flow
retrains automatically, or you can invoke the trainers directly:

```
modeling/train_production_opt_anyhit.py     # LightGBM (any-hit)
modeling/train_production_opt_26.py         # LightGBM (26-feature)
modeling/train_phase3_opt.py                # Keras, multi-pathway
modeling/rebuild_embedding_v2_anyhit.py     # Keras, embedding
modeling/train_production_v1_ba280.py       # LightGBM (BA280 variant)
```

Outputs land in `modeling/` as `.joblib` / `.keras` and are gitignored.

---

## Layout

| Path | Purpose |
|---|---|
| `run_pipeline.py` | Single entry point; orchestrates every step |
| `src/` | Data acquisition — StatsAPI scrapers, Statcast ingest |
| `py/` | Feature building, inference, scoring, dashboard, report |
| `modeling/` | Training scripts |
| `data/` | Generated data (gitignored except `lookups/` + roster) |
| `FEATURE_GLOSSARY.md` | Feature definitions |
| `WORKFLOW.md` / `WORKFLOW_OVERVIEW.md` | Detailed operational docs |

---

## Data sources

Both are public and unauthenticated — no API keys or credentials are needed,
and none are stored in this repo.

- [MLB-StatsAPI](https://github.com/toddrob99/MLB-StatsAPI) — schedules,
  box scores, rosters, probable pitchers
- [pybaseball](https://github.com/jldbc/pybaseball) — Baseball Savant
  Statcast pitch-level data

This project is unaffiliated with MLB. Please respect the terms of use of the
upstream data sources.
