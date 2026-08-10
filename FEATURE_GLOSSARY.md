# FEATURE_GLOSSARY.md

Complete inventory of every feature this project has used. For the
architecture overview and dataflow see
[WORKFLOW_OVERVIEW.md](WORKFLOW_OVERVIEW.md); for daily commands see
[WORKFLOW.md](WORKFLOW.md).

> **⚠️ Read the model codes carefully.** The `v0p / v0r / v1p / v1r /
> v2p_s / v2p_a / v2r_s / v2r_a / P3` codes used throughout this document
> are the **historical nine-model lineup**. Most of those models are
> retired and their scripts are not part of this repo. The tables below
> are kept as the record of where each feature came from and which
> bundles ever carried it.
>
> **The 5 models actually in production today:**
>
> | Code | Architecture | Features | Notes |
> |---|---|---:|---|
> | **LGBM-OPT** | LightGBM binary (Optuna-tuned) | **79** | Successor to the `v2p_a` lineage |
> | **LGBM-26** | LightGBM binary, reduced set | **26** | Deliberately minimal feature set |
> | **P3-OPT** | Keras three-pathway numeric | **84** | RECENCY 27 · PITCHER 37 · CONTEXT 20 |
> | **Rebuild** (`v2r_a`) | Keras embedding + sigmoid | **77** | The one code below that is still live |
> | **BA280** | LightGBM binary, entering-BA ≥ .280 | **77** | Predict-only; not auto-retrained |
>
> Every count is asserted at train time (e.g.
> `assert len(FEATURE_COLS) == 79` in
> `modeling/train_production_opt_anyhit.py`), so these figures cannot
> drift silently from the code. Where the banners below say "the **3
> active models**", read that as LGBM-OPT / P3-OPT / Rebuild — the
> ablation history they describe predates LGBM-26 and BA280.

> **⚠️ RETIRED — clean lineup ablation (2026-06).** Six lineup-derived
> features were removed from the **3 active models** (LGBM-OPT, Phase 3
> opt, Rebuild v2): `lineup`, `p_tto_decay_x_lineup`, `protection_ba`,
> `protection_ops`, `surrounding_ba`, `b_walk_rate_50pa_x_protection_ba`.
> Active feature counts drop accordingly: **LGBM-OPT 76 → 70**,
> **Phase 3 78 → 72**, **Rebuild v2 74 → 68**. The `compute_lineup_protection`
> helper is retired (kept importable for the legacy scripts, raises if
> called). Rows for the retired features below are tagged **RETIRED**;
> the legacy/non-active model columns are left as historical record.

> **⚠️ Pitcher window swap — 250 PA → 150 PA (2026-06).** In the **3
> active models** the pitcher rolling window was changed from 250 PA to
> 150 PA. This renames 6 features (same count, replacements not
> additions): `p_xwoba_250pa`→`p_xwoba_150pa`, `p_ev_250pa`→`p_ev_150pa`,
> `p_k_250pa`→`p_k_150pa`, `p_hit_250pa`→`p_hit_150pa`,
> `p_k_250pa_x_same_hand`→`p_k_150pa_x_same_hand`,
> `p_xwoba_250pa_x_park`→`p_xwoba_150pa_x_park` (plus P3's
> `p_xwoba_250_vs_slate`→`p_xwoba_150_vs_slate`). The trajectory PxQ
> classifier now reads 25/50/100/**150** PA. **250 PA pitcher windows are
> retired** for the active models (active counts stay **70 / 72 / 68**).
> The static **250-career-PA qualification filter** and
> `compute_pitcher_putaway(primary_window=250)` are unrelated and
> unchanged. The 8 legacy trainers still use the 250 PA window.

> **➕ Same-window rolling deltas (2026-06).** Every rolling-window stat now
> also has a **same-window trend delta** added as a MODEL TRAINING FEATURE
> (not just dashboard display): `{prefix}_{stat}_{N}pa_delta` = the current
> N-PA window mean minus the same-size window shifted back N PAs (the N PAs
> immediately before it). Positive = the recent window is hotter than the
> prior one. NaN until ~2N PAs exist → filled with **0 (= neutral / no
> trend)**. Leak-free by the same merge_asof + `allow_exact_matches=False`
> contract. Computed once in
> `feature_helpers.compute_rolling_window_features` (and
> `compute_pitcher_xwoba_25pa` for the 25 PA pitcher window); see
> "Same-window rolling deltas" below. **Active counts: LGBM-OPT 70 → 95,
> Phase 3 72 → 101, Rebuild v2 68 → 93** (these supersede the 70/72/68
> figures in the older banners). The dashboard `b_Δ` / `p_Δ` columns
> already showed this exact same-window 50 PA delta and are unchanged.

> **⚠️ RETIRED — v2 / Group B context (2026-06).** Three low-value context
> features were removed from the **3 active models**: `b_walk_rate_50pa`
> (redundant with xwOBA), `p_contact_rate_50pa` (redundant with p_k +
> xwOBA), and `team_ba_7d` (near-zero gain). LGBM-OPT & Rebuild v2 carried
> all three (−3 each); Phase 3 carried only `b_walk_rate_50pa` + `team_ba_7d`
> (−2; it never used `p_contact_rate_50pa`). **Active counts: LGBM-OPT 95 →
> 92, Phase 3 101 → 99, Rebuild v2 93 → 90** (CURRENT). The helpers
> `compute_batter_walk_rate` / `compute_team_ba_7d` /
> `compute_pitcher_contact_rate` stay defined in `feature_helpers.py` (legacy
> scripts import them) but are no longer called by any active builder.

> **⚠️ RETIRED — rolling K-rate features (2026-06).** The rolling
> strikeout-rate windows and their deltas were removed from the **3 active
> models**: batter `b_k_{N}pa` + `b_k_{N}pa_delta` (windows 12/50/100 for
> LGBM-OPT & Rebuild v2; 12/20/50/150 for Phase 3), pitcher `p_k_{N}pa` +
> `p_k_{N}pa_delta` (50/100/150, all), and the `p_k_150pa_x_same_hand`
> interaction. `compute_rolling_window_features` now emits only xwoba / ev /
> hit (+ deltas); `is_k` is still used by `p_bullpen_krate_50pa`, the
> put-away features, and H2H, so those are unaffected. **Active counts:
> LGBM-OPT 92 → 79, Phase 3 99 → 84, Rebuild v2 90 → 77** (CURRENT).

## Legend

**Model codes** used in the "Models" column:

| Code | Model | Target | Filter | Architecture | File |
|------|-------|--------|--------|--------------|------|
| `v0p` | v0 production | starter-only hits | per-season BBE | LightGBM regression | `modeling/train_production_pa.py` → `modeling/hit_model.joblib` |
| `v0r` | v0 rebuild | starter-only hits | static 250 career PA | Keras embedding (regression) | `modeling/rebuild_embedding_v2.py` → `modeling/rebuild_embedding_v2.keras` |
| `v1p` | v1 production (any-hit) | got_hit_any (binary) | per-season BBE | LightGBM binary classifier | `modeling/train_production_v1_anyhit.py` → `modeling/hit_model.v1_anyhit.joblib` |
| `v1r` | v1 rebuild (any-hit) | got_hit_any (binary) | static 250 career PA | Keras embedding + sigmoid | `modeling/rebuild_embedding_v1_anyhit.py` → `modeling/rebuild_embedding_v1_anyhit.keras` |
| `v2p_s` | v2 production starter | starter-only hits | per-season BBE | LightGBM regression | `modeling/train_production_v2_starter.py` → `modeling/hit_model.v2_starter.joblib` |
| `v2p_a` | v2 production any-hit | got_hit_any (binary) | per-season BBE | LightGBM binary classifier | `modeling/train_production_v2_anyhit.py` → `modeling/hit_model.v2_anyhit.joblib` |
| `v2r_s` | v2 rebuild starter | starter-only hits | static 250 career PA | Keras embedding (regression) | `modeling/rebuild_embedding_v2_starter.py` → `modeling/rebuild_embedding_v2_starter.keras` |
| `v2r_a` | v2 rebuild any-hit | got_hit_any (binary) | static 250 career PA | Keras embedding + sigmoid | `modeling/rebuild_embedding_v2_anyhit.py` → `modeling/rebuild_embedding_v2_anyhit.keras` |
| `P3`  | Phase 3 (any-hit) | got_hit_any (binary) | **none** at train time; <250 PA → shared idx-0 embedding (deprecated — Phase 3 currently uses no embeddings) | Keras three-pathway numeric | `modeling/train_phase3.py` → `modeling/phase3_anyhit.keras` |

**"Added" tag** (chronological):

| Tag | Meaning |
|---|---|
| `baseline` | Present since the original v0 production model. |
| `v0 promote` | Promoted during the v0 rollup (interactions + plate discipline). |
| `Tier 1` | Added with the v1 any-hit fork (bullpen / pitch-type / put-away). |
| `v2` | Added in v2 (Group B context). |
| `lineup_protection` | Added when lineup-protection features were lifted into all models. |
| `pl3` | Added when `p_l3_ba` was lifted from the dashboard into all training scripts. |
| `phase3` | Added only for Phase 3 (slate-relative pitcher landscape, H2H direct features). |
| `tto` | Added when Times-Through-Order features (pitcher fade + batter adjustment within a game) were lifted into all 9 models. |
| `zone` | Added when batter / pitcher zone-discipline rates + their interactions were added across all 9 models. |
| `day_home` | Added when `is_day_game` (all 9) and `is_home` (P3, already in other 8) were lifted into the context layer of every model. |
| `platoon` | Added when season-to-date BA + OPS splits by opposing hand (resolved to "vs opp_hand") + their cross-side BA interaction were added across all 9 models. |
| `RETIRED` | Removed from the 3 active models in the clean lineup ablation (2026-06). Kept in this table as historical record. |

---

## Categorical / situational context

| Feature | Defines | Source | Window | Models | Added |
|---|---|---|---|---|---|
| `bat_side` | Batter handedness (L/R/S → cat codes). | `mlbStats.parquet` | — | v0p, v1p, v2p_s, v2p_a, v0r, v1r, v2r_s, v2r_a | baseline |
| `starter_hand` | Opposing starter's throwing hand. | `mlbStats.parquet` | — | v0p, v1p, v2p_s, v2p_a, v0r, v1r, v2r_s, v2r_a | baseline |
| `same_hand` | 1 if `bat_side == starter_hand` (platoon disadvantage). | derived | — | **all 9** | baseline |
| `lineup` | Batter's 1-9 batting-order slot. **RETIRED** from the 3 active models (clean lineup ablation); raw column still passed through for display but is no longer a model feature. | `mlbStats.parquet` / `mlbStats_today.parquet` | — | ~~all 9~~ → RETIRED | baseline → RETIRED |
| `is_home` | 1 if batter's team is home. | `mlbStats.parquet` | — | **all 9** | baseline (added to **P3** in `day_home` round) |
| `day_night` | Day (0) vs night (1) game, MLB's classification, encoded as cat code. | `mlbStats.parquet` | — | v0p, v1p, v2p_s, v2p_a, v0r, v1r, v2r_s, v2r_a | baseline |
| `is_day_game` | Clean 1/0 binary: 1 if MLB-classified day game, 0 if night. Derived from raw `day_night` string BEFORE cat-encoding overwrites it. NOTE: no game-start-time column is persisted in mlbStats, so this uses MLB's day_night classification rather than a strict "<5pm local" threshold. Functionally equivalent for the vast majority of games; differs only at the boundary (games near 5pm). | derived from `day_night` | — | **all 9** | day_home |
| `series_game_number` | Game # within the current series (1/2/3/…). | `mlbStats.parquet` | — | v0p, v1p, v2p_s, v2p_a, v0r, v1r, v2r_s, v2r_a | baseline |
| `park_hits_factor` | Park's hit-rate / league-mean hit-rate from training PAs. | computed (train-only) | season | v0p, v1p, v2p_s, v2p_a, **P3** | v0 promote |
| `umpire_krate` | Plate-umpire K-rate from training PAs. | computed (train-only) | season | v0p, v1p, v2p_s, v2p_a | v0 promote |
| `team_ba_7d` | Trailing 7-day BA of the batter's team. **RETIRED** (near-zero gain) from the 3 active models. | `compute_team_ba_7d(sc)` | 7 calendar days | ~~v2p_s, v2p_a, v2r_s, v2r_a, P3~~ → RETIRED | RETIRED |

---

## Batter PA-rolling windows

Each window N exposes 3 features in the 3 active models: `b_xwoba_Npa`,
`b_ev_Npa`, `b_hit_Npa` (+ same-window deltas). `b_k_Npa` is **RETIRED**.
Computed by `compute_rolling_window_features(pa, "batter", windows, "b")`.

| Window | Models | Note |
|---|---|---|
| 12 PA | **all 9** | Always present. |
| 20 PA | **P3 only** | Highest-weight recency bucket for Phase 3. |
| 50 PA | **all 9** | Primary recency in every model. |
| 100 PA | v0p, v1p, v0r, v1r, v2p_s, v2p_a, v2r_s, v2r_a | Phase 3 swapped 100 → 150 to widen mid-term view. |
| 150 PA | **P3 only** | Replaced 100 PA in Phase 3. |
| 250 PA | v0p, v1p, v0r, v1r | **Dropped on the batter side** in v2 and P3. On the pitcher side it was **replaced by 150 PA** in the 3 active models (see Pitcher PA-rolling windows below). |

| Stat | Definition |
|---|---|
| `b_xwoba_Npa` | Mean of `xwoba_pa` (estimated wOBA falling back to `woba_value` for K/BB/HBP) over last N PAs. |
| `b_ev_Npa` | Mean of `launch_speed` (NaN-tolerant) over last N PAs. |
| ~~`b_k_Npa`~~ | Strikeout rate over last N PAs. **RETIRED** from the 3 active models (+ its delta). |
| `b_hit_Npa` | Hit rate (1B/2B/3B/HR) over last N PAs. |

---

## Pitcher PA-rolling windows

Each window N produces 3 features in the 3 active models: `p_xwoba_Npa`,
`p_ev_Npa`, `p_hit_Npa` (+ same-window deltas). `p_k_Npa` is **RETIRED**.
Computed by `compute_rolling_window_features(pa, "pitcher", windows, "p")`.

| Window | Models | Note |
|---|---|---|
| 50 PA  | **all 9** | Short-term form. |
| 100 PA | **all 9** | Mid-range. |
| 150 PA | **3 active** (LGBM-OPT, P3-OPT, v2r_a) | **Replaced the 250 PA pitcher window** in the 150-PA swap — more responsive to current form while still steadier than the 50/100 PA windows. Produces `p_xwoba_150pa`, `p_ev_150pa`, `p_hit_150pa` (+ deltas; `p_k_150pa` RETIRED). |
| ~~250 PA~~ | ~~all 9~~ → legacy only | **RETIRED on the pitcher side** for the 3 active models (replaced by 150 PA). The 8 legacy trainers still compute it. |

Stats are pitcher-side equivalents of the batter stats (xwOBA/EV/K/hit allowed).

---

## Same-window rolling deltas

A MODEL TRAINING FEATURE for every rolling-window stat: the **same-window
trend**, i.e. how the most recent N-PA window compares to the N PAs right
before it.

**Computation** (`feature_helpers.compute_rolling_window_features`, and
`compute_pitcher_xwoba_25pa` for the 25 PA pitcher window):

```
current  = rolling(N, min_periods=max(5, N//5)).mean()      # PAs 1..N
previous = current.shift(N)   (within each entity)          # PAs N+1..2N
delta    = current − previous                               # → fillna(0)
```

- Positive delta = recent window hotter than the prior one (improving /
  more hittable trend); negative = cooling.
- NaN until ~2N PAs of history exist; **filled with 0** (= neutral / "no
  recent change") instead of median-imputed, so thin-history entities read
  as no trend. The absolute `{prefix}_{stat}_{N}pa` features keep their
  NaN → median-imputation behavior.
- Leak-free: per-PA rolling reduced to the last pre-game value per
  (entity, game_date); callers `merge_asof` backward with
  `allow_exact_matches=False` (same contract as the absolute features).

**Feature names** — one delta per (window, stat), `stat ∈ {xwoba, ev,
hit}` (the `k` delta is RETIRED with the rolling K-rate features):

| Side | Windows | Delta features | Count |
|---|---|---|---|
| Batter (LGBM-OPT, Rebuild v2) | 12 / 50 / 100 | `b_{stat}_{N}pa_delta` | 9 |
| Batter (Phase 3) | 12 / 20 / 50 / 150 | `b_{stat}_{N}pa_delta` | 12 |
| Pitcher (all 3 active) | 50 / 100 / 150 | `p_{stat}_{N}pa_delta` | 9 |
| Pitcher 25 PA (all 3 active) | 25 | `p_xwoba_25pa_delta` (xwOBA only) | 1 |

Per-model delta totals: **LGBM-OPT +19** (9 batter + 9 pitcher + 1),
**Rebuild v2 +19**, **Phase 3 +22** (12 batter + 9 pitcher + 1). In
Phase 3, batter deltas go in the **RECENCY** pathway and pitcher deltas
(incl. `p_xwoba_25pa_delta`) in the **PITCHER** pathway. (Counts shown net
of the retired `k` delta.)

The dashboard `b_Δ` / `p_Δ` columns show the 50 PA same-window delta
(`b_xwoba_50pa_delta` / `p_xwoba_50pa_delta`) — identical definition,
recomputed from statcast in `bts_dashboard.py`.

---

## Pitcher discipline + interactions

| Feature | Defines | Source | Window | Models | Added |
|---|---|---|---|---|---|
| `p_z_contact_allowed_100pa` | Pitcher's in-zone contact-allowed rate (z_contact/z_swing). | `compute_p_z_contact_snapshot(sc)` | 100 PA | **all 9** | v0 promote |
| `p_z_contact_100pa_x_same_hand` | Interaction: `p_z_contact_allowed_100pa × same_hand` (platoon-discipline). | inline | 100 PA × 1 | v0p, v1p, v2p_s, v2p_a, v0r, v1r, v2r_s, v2r_a | v0 promote |
| `p_k_150pa_x_same_hand` | Interaction: `p_k_150pa × same_hand` (platoon-K). **RETIRED** from the 3 active models with the rolling K-rate features (`p_k_150pa` no longer computed). | inline | 150 PA × 1 | ~~all 9~~ → RETIRED | RETIRED |
| `p_xwoba_150pa_x_park` | Interaction: `p_xwoba_150pa × park_hits_factor` (hittability × park). Was `p_xwoba_250pa_x_park` before the swap. | inline | 150 PA × season | **all 9** (150 PA in the 3 active models) | v0 promote |

---

## Tier 1 — pitcher put-away (50 PA)

`compute_pitcher_putaway(sc, primary_window=250, putaway_window=50)`
identifies each pitcher's top-2 pitch types by usage in their last
250 PAs faced, then computes the fraction of the last 50 PAs that
ended on that pitch as an out (K or otherwise).

| Feature | Defines | Window | Models | Added |
|---|---|---|---|---|
| `p_putaway_primary_50pa`   | % of last 50 PAs ending on the primary pitch AS an out. | 50 PA | v1p, v1r, v2p_a, v2r_a, **P3** | Tier 1 |
| `p_putaway_secondary_50pa` | Same for the secondary pitch. | 50 PA | v1p, v1r, v2p_a, v2r_a, **P3** | Tier 1 |

---

## Tier 1 — bullpen aggregates (50 PA, per opposing team)

`compute_bullpen_aggregates(sc, ml, pyd, window=50)` aggregates last 50
non-starter PAs faced by each team's bullpen, keyed by the opposing
team_id the batter will face if the starter gets pulled.

| Feature | Defines | Window | Models | Added |
|---|---|---|---|---|
| `p_bullpen_xwoba_50pa`   | Bullpen xwOBA allowed, last 50 PAs faced. | 50 PA | v1p, v1r, v2p_a, v2r_a, **P3** | Tier 1 |
| `p_bullpen_hitrate_50pa` | Bullpen hit rate allowed, last 50 PAs faced. | 50 PA | v1p, v1r, v2p_a, v2r_a, **P3** | Tier 1 |
| `p_bullpen_krate_50pa`   | Bullpen K rate, last 50 PAs faced. | 50 PA | v1p, v1r, v2p_a, v2r_a, **P3** | Tier 1 |

---

## Tier 1 — batter vs pitch-type splits (100 PA)

`compute_batter_pitchtype_features(sc, window=100)` classifies each
PA by the ending pitch's group:

| Pitch group | Statcast `pitch_type` codes |
|---|---|
| fastball | FF, SI, FT, FA |
| breaking | SL, SV, ST, FC, CU, KC |
| offspeed | CH, CS, FS |

| Feature | Defines | Window | Models | Added |
|---|---|---|---|---|
| `b_ba_vs_fastball_100pa`     | Batter BA on fastball-ended PAs over last 100. | 100 PA | v1p, v1r, v2p_a, v2r_a, **P3** | Tier 1 |
| `b_xwoba_vs_fastball_100pa`  | Batter xwOBA on fastball-ended PAs. | 100 PA | same | Tier 1 |
| `b_ba_vs_breaking_100pa`     | Same for breaking. | 100 PA | same | Tier 1 |
| `b_xwoba_vs_breaking_100pa`  | Same. | 100 PA | same | Tier 1 |
| `b_ba_vs_offspeed_100pa`     | Same for offspeed. | 100 PA | same | Tier 1 |
| `b_xwoba_vs_offspeed_100pa`  | Same. | 100 PA | same | Tier 1 |

---

## v2 — Group B (context) — **RETIRED from the 3 active models**

`team_ba_7d` is also a v2 addition but is listed in the categorical
section above. All three v2/Group-B context features were **RETIRED**
from the 3 active models (2026-06) as redundant / near-zero-gain. They
remain in the 8 legacy bundles.

| Feature | Defines | Source | Window | Models | Added |
|---|---|---|---|---|---|
| `b_walk_rate_50pa` | Batter walk rate (walks + IBB) over last 50 PAs. **RETIRED** (redundant with xwOBA). | `compute_batter_walk_rate(sc, window=50)` | 50 PA | ~~v2p_s, v2p_a, v2r_s, v2r_a, P3~~ → RETIRED | RETIRED |
| `p_contact_rate_50pa` | Pitcher BIP rate (1 − K rate − BB rate) over last 50 PAs faced. **RETIRED** (redundant with p_k + xwOBA). | `compute_pitcher_contact_rate(sc, window=50)` | 50 PA | ~~v2p_s, v2p_a, v2r_s, v2r_a~~ → RETIRED | RETIRED |

---

## Lineup protection (4 features) — **RETIRED (clean lineup ablation)**

**RETIRED from the 3 active models (2026-06).** Originally lifted from the
dashboard into every model. `compute_lineup_protection(slate, batter_ytd)`
looked up the on-deck hitter (slot N+1, wraps at slot 9 → 1) and the
flanking slot (slot N-1) and pulled their YTD BA / OPS as of strictly
before the game. The helper is now retired (kept importable, raises if
called) and none of the 4 features below is computed for the active models.

| Feature | Defines | Source | Window | Models | Added |
|---|---|---|---|---|---|
| `protection_ba`  | On-deck hitter's YTD batting average. | `mlbStats_batterYTD.parquet` (asof backward) | YTD | ~~all 9~~ → RETIRED | RETIRED |
| `protection_ops` | On-deck hitter's YTD OPS. | same | YTD | ~~all 9~~ → RETIRED | RETIRED |
| `surrounding_ba` | Mean YTD BA of slot N-1 and slot N+1. | same | YTD | ~~all 9~~ → RETIRED | RETIRED |
| `b_walk_rate_50pa_x_protection_ba` | Interaction: walk rate × protection BA. High walk + weak protection ≈ pitched around. | inline; walk-rate computed on the fly in v0/v1 (not exposed as a standalone feature) | 50 PA × YTD | ~~all 9~~ → RETIRED | RETIRED |

---

## Pitcher last-3-starts BA-allowed (1 feature, all 9 models)

| Feature | Defines | Source | Window | Models | Added |
|---|---|---|---|---|---|
| `p_l3_ba` | BA allowed over the pitcher's last 3 STARTER appearances ending on or before this game. Reliever cameos excluded. | `compute_pitcher_l3_ba(ml)` | last 3 starts (calendar-based) | **all 9** | pl3 |

---

## Phase 3 only — slate-relative pitcher landscape

| Feature | Defines | Source | Window | Models | Added |
|---|---|---|---|---|---|
| `p_xwoba_50_vs_slate`  | Starter's `p_xwoba_50pa` minus the slate mean across all starters on this date. | derived per-slate | 50 PA | **P3 only** | phase3 |
| `p_xwoba_100_vs_slate` | Same at 100 PA. | per-slate | 100 PA | **P3 only** | phase3 |
| `p_xwoba_150_vs_slate` | Same at 150 PA (was `p_xwoba_250_vs_slate` before the pitcher-window swap). | per-slate | 150 PA | **P3 only** | phase3 |

Positive value = pitcher allows above-slate-average xwOBA tonight — an exploitable matchup.

---

## H2H — direct features (Phase 3 only)

| Feature | Defines | Source | Window | Models | Added |
|---|---|---|---|---|---|
| `h2h_ba` | Career BA between this (batter, starter) pair (NaN if < 3 ABs). | `load_h2h_career(slate_date, mlbStats.parquet)` | career (strict `<` cutoff) | **P3 only** | phase3 |
| `h2h_abs` | Career AB count for the pair (0 if no history). | same | career | **P3 only** | phase3 |

H2H is **not** a training feature in v0/v1/v2 — those models consume H2H only through the dashboard's H2H Context tab.

---

## Times-Through-Order (TTO) features

Each batter sees the same starter 2-3+ times over the course of a game; the
pitcher's same pitches become more familiar each look, and the batter gets to
calibrate against them. The TTO feature group splits the pitcher's BA-allowed
(and batter's BA) by `tto ∈ {1, 2, 3+}` and rolls each bucket independently.

The bucket assignment for a PA is built from
`(game_pk, batter, pitcher)` ordered by `at_bat_number`: 1st PA → `tto=1`,
2nd → `tto=2`, 3rd or later → `tto=3` (capped). Helpers
`compute_pitcher_tto_snapshot(sc, window=150)` and
`compute_batter_tto_snapshot(sc, window=50)` produce per-(entity, game_date)
snapshots that merge_asof leak-free.

| Feature | Defines | Source | Window | Models | Added |
|---|---|---|---|---|---|
| `p_ba_tto1_150pa` | Pitcher BA-allowed on 1st-time-through PAs only, last 150 such PAs. | `compute_pitcher_tto_snapshot(sc, 150)` | 150 PA (TTO=1) | **all 9** | tto |
| `p_ba_tto3_150pa` | Pitcher BA-allowed on 3rd-look-or-later PAs only, last 150 such PAs. | same | 150 PA (TTO≥3) | **all 9** | tto |
| `p_tto_decay` | Ratio `p_ba_tto3_150pa / p_ba_tto1_150pa`. >1 = pitcher fades late; ≈1 = sustains; 1.0 sentinel when TTO1 is 0. | derived | — | **all 9** | tto |
| `b_ba_tto1_50pa` | Batter BA on 1st-time-through PAs only, last 50 such PAs. | `compute_batter_tto_snapshot(sc, 50)` | 50 PA (TTO=1) | **all 9** | tto |
| `b_ba_tto3_50pa` | Batter BA on 3rd-look-or-later PAs only, last 50 such PAs. | same | 50 PA (TTO≥3) | **all 9** | tto |
| `b_tto_improvement` | Ratio `b_ba_tto3_50pa / b_ba_tto1_50pa`. >1 = batter adjusts after seeing the pitcher; 1.0 sentinel when TTO1 is 0. | derived | — | **all 9** | tto |
| `p_tto_decay_x_lineup` | `p_tto_decay × 1[lineup ≤ 3]`. Captures the high-decay-pitcher × top-of-order-batter matchup — slots 1-3 are the only ones likely to bat 3+ times. **RETIRED** (clean lineup ablation) — depends on `lineup`. | derived | — | ~~all 9~~ → RETIRED | RETIRED |

In Phase 3, pitcher TTO (3 features) goes in PITCHER_FEATURES; batter TTO
(3) goes in CONTEXT_FEATURES. (The `p_tto_decay_x_lineup` interaction that
previously also sat in CONTEXT is **RETIRED** in the clean lineup ablation.)

---

## Zone-discipline features

Statcast `zone` numbering: 1-9 = inside the strike zone (the 3×3 grid),
11-14 = the buffer ring just outside. A "swing" is any `description`
indicating bat motion (`swinging_strike`, `foul`, `foul_tip`,
`foul_bunt`, `missed_bunt`, `hit_into_play`); "contact" is a swing that
made contact (`hit_into_play`, `foul`, `foul_tip`).

Helpers `compute_batter_zone_discipline(sc, window=50)` and
`compute_pitcher_zone_attack(sc, window=50)` roll pitch-level rates at
the PA-end frontier (one snapshot per `(entity, game_date)`).

| Feature | Defines | Source | Window | Models | Added |
|---|---|---|---|---|---|
| `b_zone_swing_rate_50pa` | Batter's swing rate on in-zone pitches. High = aggressive on strikes → more balls in play. | `compute_batter_zone_discipline(sc, 50)` | 50 PA | **all 9** | zone |
| `b_zone_contact_rate_50pa` | Batter's contact rate on in-zone swings. High = makes contact when swinging at strikes. | same | 50 PA | **all 9** | zone |
| `b_chase_rate_50pa` | Batter's swing rate on out-of-zone pitches. High = chases → more Ks, weak contact, bad for BTS. | same | 50 PA | **all 9** | zone |
| `p_zone_rate_50pa` | Pitcher's in-zone pitch rate (in-zone / total). High = attacks the zone → more hittable pitches for batters. | `compute_pitcher_zone_attack(sc, 50)` | 50 PA | **all 9** | zone |
| `p_chase_induced_50pa` | Fraction of pitcher's out-of-zone pitches the batter swings at. High = exploits undisciplined batters. | same | 50 PA | **all 9** | zone |
| `b_zone_swing_x_p_zone_rate` | `b_zone_swing_rate_50pa × p_zone_rate_50pa`. High × high = aggressive batter facing a zone-attacking pitcher → lots of balls in play, **good for BTS**. | derived | — | **all 9** | zone |
| `b_chase_x_p_chase_induced` | `b_chase_rate_50pa × p_chase_induced_50pa`. High × high = undisciplined batter facing a chase-inducing pitcher → bad for BTS. | derived | — | **all 9** | zone |

In Phase 3, batter zone (3 features) goes in RECENCY_FEATURES; pitcher
zone (2) goes in PITCHER_FEATURES; both interactions go in
CONTEXT_FEATURES.

---

## Platoon splits — season-to-date BA + OPS by opposing hand

Season-to-date splits for each batter (by pitcher hand faced) and each
pitcher (by batter hand allowed), resolved at the matchup level to a
single "vs opp_hand" view so the model gets one pair of features that
always means "how does this batter hit against THIS type of pitcher"
(and how does THIS pitcher fare against THIS type of batter).

Helpers `compute_batter_platoon_splits(ml, min_ab=15)` and
`compute_pitcher_platoon_splits(ml, min_ab=15)` build per-(entity,
season, game_date) snapshots. Snapshots cumulative within a season,
forward-filled across dates the entity didn't face that hand; cross-
season state can't leak because callers merge with
`by=["entity_id", "season"]` and `allow_exact_matches=False`.

Cells with fewer than 15 same-hand season-to-date ABs are NaN; the
bundle's median imputer fills them at score time (≈ league-average
split for that hand).

| Feature | Defines | Source | Window | Models | Added |
|---|---|---|---|---|---|
| `b_ba_vs_opp_hand` | Batter's season-to-date BA against the hand he's facing today (resolved from `b_ba_vs_lhp` / `b_ba_vs_rhp` via `starter_hand`). | `compute_batter_platoon_splits(ml)` | season-to-date | **all 9** | platoon |
| `b_ops_vs_opp_hand` | Same as above, OPS. | same | season-to-date | **all 9** | platoon |
| `p_ba_vs_opp_hand` | Pitcher's season-to-date BA allowed against the hand he's facing today (resolved from `p_ba_vs_lhb` / `p_ba_vs_rhb` via `bat_side`). | `compute_pitcher_platoon_splits(ml)` | season-to-date | **all 9** | platoon |
| `p_ops_vs_opp_hand` | Same as above, OPS allowed. | same | season-to-date | **all 9** | platoon |
| `b_ba_vs_opp_x_p_ba_vs_opp` | `b_ba_vs_opp_hand × p_ba_vs_opp_hand`. Captures combined matchup signal — "Gonzales bad vs LHP × Corbin decent vs RHB" surfaces as the product. | derived | — | **all 9** | platoon |

For Phase 3:
- `p_ba_vs_opp_hand`, `p_ops_vs_opp_hand` → **PITCHER** pathway (+2)
- `b_ba_vs_opp_hand`, `b_ops_vs_opp_hand`, `b_ba_vs_opp_x_p_ba_vs_opp` → **CONTEXT** pathway (+3)

Switch hitters: mlbStats records `bat_side` per PA based on which side
the batter actually batted from, so the pitcher-side aggregation
already counts switch-hitter PAs into the correct LHB / RHB bucket.
Both bat_side and pitcher_hand are pure {L, R} in the persisted data
(no 'S' values), so the resolution code is straightforward.

---

## Counts per model (post TTO + zone + day_home + platoon lift)

Each row reflects the model's feature count after adding the 14 TTO +
zone features (7 TTO + 7 zone) on top of the post-`p_l3_ba` baseline,
plus `is_day_game` everywhere, `is_home` added to P3, and the 5
platoon features (4 base + 1 interaction).

| Model | Cat / context | Batter PA | Pitcher PA | Inter. + disc. | Tier 1 | v2 ctx | Lineup prot. | p_l3_ba | TTO | Zone | day_home | Platoon | Slate / H2H | **Total** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **v0p**    | 9 | 16 | 12 | 4 | — | — | 4 | 1 | 7 | 7 | +1 | +5 | — | **66** |
| **v0r**    | 7 | 16 | 12 | 4 | — | — | 4 | 1 | 7 | 7 | +1 | +5 | — | **64** |
| **v1p**    | 9 | 16 | 12 | 4 | 11 | — | 4 | 1 | 7 | 7 | +1 | +5 | — | **77** |
| **v1r**    | 7 | 16 | 12 | 4 | 11 | — | 4 | 1 | 7 | 7 | +1 | +5 | — | **75** |
| **v2p_s**  | 9 | 12 | 12 | 4 | — | 3 | 4 | 1 | 7 | 7 | +1 | +5 | — | **65** |
| **v2p_a**  | 9 | 12 | 12 | 4 | 11 | 3 | 4 | 1 | 7 | 7 | +1 | +5 | — | **76** |
| **v2r_s**  | 7 | 12 | 12 | 4 | — | 3 | 4 | 1 | 7 | 7 | +1 | +5 | — | **63** |
| **v2r_a**  | 7 | 12 | 12 | 4 | 11 | 3 | 4 | 1 | 7 | 7 | +1 | +5 | — | **74** |
| **P3**     | 5 | 16 + 3 zone = 19 | 24 + 5 (3 TTO + 2 zone) + 2 platoon = 31 | — | — | 1 | 4 | (in pitcher pathway) | 6 pitch-type + 2 H2H + 3 landscape + 3 batter TTO + 3 interactions + 2 batter platoon + 1 platoon interaction = 28 in CONTEXT | +2 (is_home + is_day_game) | — | — | ~~78~~ **72** |

> **Active counts after the clean lineup ablation:** LGBM-OPT **70**
> (was 76), Phase 3 **72** (was 78, CONTEXT 28 → 22), Rebuild v2 **68**
> (was 74). Each loses the same 6 lineup-derived features. The 76/78/74
> figures in this table are the pre-ablation historical record.
>
> **After adding same-window rolling deltas:** LGBM-OPT **95** (70 + 25),
> Phase 3 **101** (RECENCY 19 → 35, PITCHER 31 → 44, CONTEXT 22), Rebuild
> v2 **93** (68 + 25). See "Same-window rolling deltas" above for the +25 /
> +29 breakdown.
>
> **After retiring the v2/Group-B context features** (`b_walk_rate_50pa`,
> `p_contact_rate_50pa`, `team_ba_7d`): LGBM-OPT **92** (95 − 3), Phase 3
> **99** (101 − 2; CONTEXT 22 → 20), Rebuild v2 **90** (93 − 3).
>
> **After retiring the rolling K-rate features** (`b_k_*pa` / `p_k_*pa` +
> deltas + `p_k_150pa_x_same_hand`): LGBM-OPT **79** (92 − 13), Phase 3
> **84** (99 − 15; RECENCY 35 → 27, PITCHER 44 → 37), Rebuild v2 **77**
> (90 − 13).
>
> **VERIFIED against the trainers.** Resolving each trainer's
> `FEATURE_COLS` / pathway lists directly gives LGBM-OPT **79**, P3-OPT
> **84** (27 + 37 + 20), Rebuild **77** — matching the figures above. The
> two models not covered by this table's ablation history are **LGBM-26
> (26)** and **BA280 (77)**. These five are the CURRENT active counts.

Phase 3 splits the new features across its three pathways:
- RECENCY (+3): `b_zone_swing_rate_50pa`, `b_zone_contact_rate_50pa`, `b_chase_rate_50pa`
- PITCHER (+5): `p_ba_tto1_150pa`, `p_ba_tto3_150pa`, `p_tto_decay`, `p_zone_rate_50pa`, `p_chase_induced_50pa`
- CONTEXT (+5): `b_ba_tto1_50pa`, `b_ba_tto3_50pa`, `b_tto_improvement`, `b_zone_swing_x_p_zone_rate`, `b_chase_x_p_chase_induced` (was +6 — `p_tto_decay_x_lineup` RETIRED)

Phase 3 also consumes no batter/pitcher embeddings — three pure numeric pathways (recency, pitcher, context).

---

## Helper inventory (`py/feature_helpers.py`)

The contract everywhere is: helper returns a per-(entity, game_date)
snapshot that callers consume via backward `merge_asof` with
`allow_exact_matches=False`, so the current game cannot leak into its
own feature.

| Helper | Produces | Key | Window |
|---|---|---|---|
| `compute_p_z_contact_snapshot(sc)` | `p_z_contact_allowed_100pa` | pitcher | 100 PA |
| `compute_bullpen_aggregates(sc, ml, pyd, window=50)` | bullpen xwOBA / hit rate / K rate | opposing team_id | 50 PA |
| `compute_batter_pitchtype_features(sc, window=100)` | 6 pitch-type splits | batter | 100 PA |
| `compute_pitcher_putaway(sc, primary_window=250, putaway_window=50)` | primary + secondary put-away | pitcher | 50 PA |
| `compute_batter_walk_rate(sc, window=50)` | `b_walk_rate_50pa` | batter | 50 PA |
| `compute_team_ba_7d(sc, days=7)` | `team_ba_7d` | team abbr | 7 days |
| `compute_pitcher_contact_rate(sc, window=50)` | `p_contact_rate_50pa` | pitcher | 50 PA |
| ~~`compute_lineup_protection(slate, batter_ytd)`~~ | **RETIRED** (clean lineup ablation) — kept importable, raises if called; no active model uses it | (game_id, batter_id) | YTD asof |
| `compute_pitcher_l3_ba(ml)` | `p_l3_ba` | pitcher | last 3 starts |
| `compute_pitcher_tto_snapshot(sc, window=150)` | `p_ba_tto1_150pa`, `p_ba_tto3_150pa`, `p_tto_decay` | pitcher | 150 PA per TTO bucket |
| `compute_batter_tto_snapshot(sc, window=50)` | `b_ba_tto1_50pa`, `b_ba_tto3_50pa`, `b_tto_improvement` | batter | 50 PA per TTO bucket |
| `compute_batter_zone_discipline(sc, window=50)` | `b_zone_swing_rate_50pa`, `b_zone_contact_rate_50pa`, `b_chase_rate_50pa` | batter | 50 PA |
| `compute_pitcher_zone_attack(sc, window=50)` | `p_zone_rate_50pa`, `p_chase_induced_50pa` | pitcher | 50 PA |
| `compute_batter_platoon_splits(ml, min_ab=15)` | `b_ba_vs_lhp`, `b_ba_vs_rhp`, `b_ops_vs_lhp`, `b_ops_vs_rhp` | (batter, season) | season-to-date |
| `compute_pitcher_platoon_splits(ml, min_ab=15)` | `p_ba_vs_lhb`, `p_ba_vs_rhb`, `p_ops_vs_lhb`, `p_ops_vs_rhb` | (pitcher, season) | season-to-date |
| `load_h2h_career(slate_date, mlbstats_parquet)` | `h2h_abs / h2h_hits / h2h_ks` | (batter, pitcher) | career (strict `<` cutoff) |
| `latest_pitcher_xwoba(sc, windows=(100, 150))` | latest per-pitcher rolling xwOBA snapshot | pitcher | configurable |

`latest_pitcher_xwoba` powers `pitcher_landscape.py` and the dashboard's
PxQ (pitcher target) classifier; it doesn't go into model training. The
trajectory classifier (`classify_pitcher_trajectory`) reads the
**25 / 50 / 100 / 150 PA** xwOBA windows (the 250 PA window was retired
in the 150-PA swap).
