"""
Shared feature-computation helpers used by training and inference scripts.

Exposes:
    compute_p_z_contact_snapshot(sc)
        per-(pitcher, game_date) snapshot of p_z_contact_allowed_100pa,
        the pitcher's in-zone contact-allowed rate over the last 100 PAs
        faced. Backward asof-mergeable with a (starter_id, game_date) target.

    latest_pitcher_xwoba(sc, windows=(100, 150))
        One row per pitcher with their LATEST p_xwoba_<N>pa snapshot for
        each window in `windows`. Used by morning-of tools (e.g.
        pitcher_landscape.py) where we want the most recent PA-window
        rolling xwOBA per pitcher without needing time-asof merge logic.

    compute_bullpen_aggregates(sc, ml, pyd, window=50)
        Tier 1 / Feature A. Per-(pitcher_team_id, game_date) bullpen
        aggregates over the last `window` PAs faced — bullpen = pitchers
        who are NOT the starter for either side in the game.

    compute_batter_pitchtype_features(sc, window=100)
        Tier 1 / Feature B. Per-(batter, game_date) BA + xwOBA splits
        within the last `window` PAs faced, conditioned on the pitch
        group of the pitch the PA ended on (fastball / breaking /
        offspeed).

    compute_pitcher_putaway(sc, primary_window=250, putaway_window=50)
        Tier 1 / Feature C. Per-(pitcher, game_date) put-away rate on
        the pitcher's primary and secondary pitch types — fraction of
        the last `putaway_window` PAs that ended on the primary (or
        secondary) pitch AS an out (K or otherwise).

    compute_batter_walk_rate(sc, window=50)
        v2 Group B. Per-(batter, game_date) walk rate over the last
        `window` PAs.

    compute_team_ba_7d(sc, days=7)
        v2 Group B. Per-(batter_team_abbr, game_date) team collective
        batting average over the trailing `days`-day window. Team
        derived from statcast's home_team/away_team + inning_topbot.

    compute_pitcher_contact_rate(sc, window=50)
        v2 Group B. Per-(pitcher, game_date) fraction of PAs that ended
        with the ball in play (not K, not walk) over the last `window`
        PAs faced.

    compute_pitcher_xwoba_25pa(sc)
        Per-(pitcher, game_date) snapshot of p_xwoba_25pa — the pitcher's
        rolling xwOBA-allowed over his last 25 PAs faced. Same rolling
        logic as the 50/100/150 PA windows, window=25. Caller merge_asof's
        backward on (starter_id, game_date) with allow_exact_matches=False
        so today's game can't leak. Replaced the retired
        compute_pitcher_l3_ba (now commented out at its old location).

    compute_pitcher_tto_snapshot(sc, window=150)
        Per-(pitcher, game_date) Times-Through-Order BA-allowed
        snapshots: p_ba_tto1_<window>pa, p_ba_tto3_<window>pa, and
        their ratio p_tto_decay (>1 means worse later in the game).

    compute_batter_tto_snapshot(sc, window=50)
        Per-(batter, game_date) Times-Through-Order BA snapshots:
        b_ba_tto1_<window>pa, b_ba_tto3_<window>pa, and their ratio
        b_tto_improvement (>1 means the batter adjusts after seeing
        the pitcher).

    compute_batter_zone_discipline(sc, window=50)
        Per-(batter, game_date) zone-swing / zone-contact / chase
        rate snapshots over the trailing `window` PAs the batter saw.

    compute_pitcher_zone_attack(sc, window=50)
        Per-(pitcher, game_date) zone-rate / chase-induced rate
        snapshots over the trailing `window` PAs the pitcher threw.

    compute_batter_platoon_splits(ml, min_ab=15)
        Per-(batter_id, season, game_date) season-to-date BA + OPS
        split by pitcher hand. Returns vs-LHP and vs-RHP columns;
        callers resolve to "vs opp_hand" (the hand faced today).
        Cells with < min_ab same-hand ABs are NaN — the bundle's
        imputer fills with the league-average split.

    compute_pitcher_platoon_splits(ml, min_ab=15)
        Per-(pitcher_id, season, game_date) season-to-date BA + OPS
        ALLOWED split by batter hand. Returns vs-LHB and vs-RHB
        columns; callers resolve to "vs opp_hand" (the batter's hand).

    compute_pitcher_days_since_last_start(ml, slate_date, stale_threshold=30)
        Per-pitcher recency snapshot. Returns columns
        [pitcher_id, last_start_date, days_since_last_start, stale_status]
        where stale_status ∈ {"FRESH", "STALE", "DL"}:
          DL    — no prior start found in ml at all (debut / callup with
                  no MLB history / long-term IL absence outside data)
          STALE — > stale_threshold days since last start
          FRESH — within stale_threshold days
        Catches DL returns, early-season first starts, and minors callups
        with no MLB data — situations where rolling PA features are
        unreliable.

    compute_league_pitcher_medians(pitcher_rolling, slate_date, window_days=60)
        Compute league-wide median for every sc_p_* / sc_whiff_rate /
        sc_xwoba_against / sc_fb_velo / sc_chase_rate / sc_fb_pct /
        sc_breaking_pct / sc_offspeed_pct column over the trailing
        `window_days` of snapshots in statcast_pitcher_rolling. Returns
        a dict {feature_name: median_value}. Used by prediction scripts
        to neutralize STALE pitcher rows.

    compute_lineup_protection(slate, batter_ytd)
        Lineup protection features per (game_id, batter_id):
          protection_ba   = on-deck hitter's YTD BA  (slot N+1)
          protection_ops  = on-deck hitter's YTD OPS (slot N+1)
          surrounding_ba  = avg of YTD BA in slot N-1 and slot N+1
        Slot 9 wraps to slot 1 on the protection side; slot 1 wraps to
        slot 9 on the before side. The YTD lookup uses a backward asof
        merge by game_date with allow_exact_matches=False so today's
        game can't leak into its own protection feature.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

IN_ZONE = frozenset(range(1, 10))
SWING_DESC = frozenset({
    "swinging_strike", "swinging_strike_blocked",
    "foul", "foul_tip", "foul_bunt", "missed_bunt", "hit_into_play",
})
CONTACT_DESC = frozenset({"foul", "foul_tip", "foul_bunt", "hit_into_play"})

# Event → AB / hit / K classification, used by load_h2h_career and any
# downstream consumer. Same definitions as h2h_context.py / score_predictions.
AB_EVENTS_ML = frozenset({
    "Single", "Double", "Triple", "Home Run",
    "Strikeout", "Strikeout Double Play",
    "Groundout", "Flyout", "Lineout", "Pop Out", "Forceout",
    "Grounded Into DP", "Field Error", "Fielders Choice",
    "Fielders Choice Out",
    "Bunt Groundout", "Bunt Pop Out", "Bunt Lineout",
    "Double Play", "Triple Play", "Field Out",
})
HIT_EVENTS_ML = frozenset({"Single", "Double", "Triple", "Home Run"})
K_EVENTS_ML = frozenset({"Strikeout", "Strikeout Double Play"})


def compute_p_z_contact_snapshot(sc: pd.DataFrame) -> pd.DataFrame:
    """Per-(pitcher, game_date) snapshot of p_z_contact_allowed_100pa.

    Pitch-level: z_swing = in-zone swing, z_contact = in-zone contact.
    PA-level: sums per (game_pk, at_bat_number). Rolling 100 PAs per pitcher,
    then ratio = sum(z_contact) / sum(z_swing). Day-end snapshot per
    (pitcher, game_date). Caller asof-merges backward with
    allow_exact_matches=False so today's PAs aren't leaked.
    """
    sc = sc.copy()
    z = sc["zone"].fillna(0).astype("int32")
    sc["is_in_zone"] = z.isin(IN_ZONE)
    sc["is_swing"] = sc["description"].isin(SWING_DESC)
    sc["is_contact"] = sc["description"].isin(CONTACT_DESC)
    sc["z_swing"] = (sc["is_in_zone"] & sc["is_swing"]).astype("int32")
    sc["z_contact"] = (sc["is_in_zone"] & sc["is_contact"]).astype("int32")

    pa_keys = (
        sc.dropna(subset=["events"])
        .drop_duplicates(subset=["game_pk", "at_bat_number"], keep="last")
        [["game_pk", "at_bat_number", "pitcher", "game_date"]]
        .copy()
    )
    agg_pa = (
        sc.groupby(["game_pk", "at_bat_number"], sort=False)
        .agg(z_swing=("z_swing", "sum"), z_contact=("z_contact", "sum"))
        .reset_index()
    )
    pa = pa_keys.merge(agg_pa, on=["game_pk", "at_bat_number"], how="left")
    pa = pa.sort_values(["pitcher", "game_date", "at_bat_number"]).reset_index(drop=True)
    g = pa.groupby("pitcher", sort=False)
    pa["z_swing_r100"] = g["z_swing"].transform(
        lambda s: s.rolling(100, min_periods=20).sum()
    )
    pa["z_contact_r100"] = g["z_contact"].transform(
        lambda s: s.rolling(100, min_periods=20).sum()
    )
    pa["p_z_contact_allowed_100pa"] = np.where(
        pa["z_swing_r100"] > 0, pa["z_contact_r100"] / pa["z_swing_r100"], np.nan,
    )
    snap = (
        pa.groupby(["pitcher", "game_date"], as_index=False).tail(1)
        [["pitcher", "game_date", "p_z_contact_allowed_100pa"]]
        .sort_values(["game_date", "pitcher"])
        .reset_index(drop=True)
    )
    snap["pitcher"] = snap["pitcher"].astype("int64")
    return snap


def latest_pitcher_xwoba(
    sc: pd.DataFrame, windows: tuple[int, ...] = (100, 150)
) -> pd.DataFrame:
    """Latest per-pitcher p_xwoba_<N>pa for each window.

    Uses the same PA reduction as training: rows where events is non-null
    and woba_denom is non-null, dedup by (game_pk, at_bat_number). xwOBA
    per PA = estimated_woba_using_speedangle, falling back to woba_value
    for K/BB/HBP. Rolling mean window=N with min_periods=max(5, N//5).

    Returns one row per pitcher with columns ['pitcher_id', 'p_xwoba_Npa', ...]
    where pitcher_id is int64.
    """
    pa = sc.loc[sc["events"].notna() & sc["woba_denom"].notna()].drop_duplicates(
        subset=["game_pk", "at_bat_number"], keep="last"
    ).copy()
    pa["xwoba_pa"] = pa["estimated_woba_using_speedangle"].astype("float64").fillna(
        pa["woba_value"].astype("float64")
    )
    pa["game_date"] = pd.to_datetime(pa["game_date"])
    pa = pa.sort_values(["pitcher", "game_date", "at_bat_number"]).reset_index(drop=True)
    g = pa.groupby("pitcher", sort=False)
    for N in windows:
        mp = max(5, N // 5)
        pa[f"p_xwoba_{N}pa"] = g["xwoba_pa"].transform(
            lambda s: s.rolling(N, min_periods=mp).mean()
        )
    cols = [f"p_xwoba_{N}pa" for N in windows]
    latest = pa.groupby("pitcher", as_index=False).tail(1)[["pitcher"] + cols].rename(
        columns={"pitcher": "pitcher_id"}
    )
    latest["pitcher_id"] = latest["pitcher_id"].astype("int64")
    return latest.reset_index(drop=True)


# Module-level cache so the elite pool is computed ONCE per
# (top_n, min_pa, as-of day) even when several enrichment / model passes
# ask for it in a single process run.
_ELITE_POOL_CACHE: dict[tuple, frozenset] = {}


def compute_elite_xwoba_pool(
    top_n: int = 5,
    min_pa: int = 80,
    *,
    as_of=None,
    sc: pd.DataFrame | None = None,
    statcast_path=None,
) -> frozenset[int]:
    """League-wide "elite" batter pool: the `top_n` batters by
    season-to-date xwOBA ENTERING `as_of` (today by default), among
    batters with >= `min_pa` regular-season PAs.

    Backtesting motivation: the top-5 batters league-wide by
    entering-season xwOBA have had >= 1 hit on every scored day this
    season. Membership is therefore a high-confidence OVERLAY (surfaced
    as an `elite` flag / ★ column), NOT a hard filter.

    Definition (mirrors the model's own xwOBA convention):
      - 2026 regular-season rows (game_type == 'R'), PA-ending only
        (`events` not null — NOTE statcast events are lowercase,
        e.g. 'single', 'home_run').
      - xwOBA per PA = estimated_woba_using_speedangle, falling back to
        woba_value where the xEstimate is null.
      - Season-to-date THROUGH YESTERDAY: rows with game_date < as_of
        (today's games excluded). statcast game_date is date objects, so
        it is cast with pd.to_datetime before comparing.
      - Keep batters with >= min_pa such PAs; return the top_n batter_ids.

    The result is cached per (top_n, min_pa, as-of day) so callers that
    enrich several model CSVs in one run don't recompute it.

    `sc` (a preloaded statcast frame carrying the needed columns) is used
    when given, to avoid a second parquet read; otherwise the frame is
    read from `statcast_path` (data/statcast_raw.parquet by default).
    """
    as_of_ts = (pd.Timestamp(as_of).normalize() if as_of is not None
                else pd.Timestamp.today().normalize())
    key = (int(top_n), int(min_pa), as_of_ts)
    cached = _ELITE_POOL_CACHE.get(key)
    if cached is not None:
        return cached

    cols = ["batter", "game_date", "game_type", "events",
            "estimated_woba_using_speedangle", "woba_value"]
    if sc is None:
        path = (Path(statcast_path) if statcast_path is not None else
                Path(__file__).resolve().parent.parent / "data" / "statcast_raw.parquet")
        if not path.exists():
            _ELITE_POOL_CACHE[key] = frozenset()
            return frozenset()
        sc = pd.read_parquet(path, columns=cols)

    gd = pd.to_datetime(sc["game_date"])
    mask = (
        (sc["game_type"] == "R")
        & (gd.dt.year == 2026)
        & sc["events"].notna()
        & (gd < as_of_ts)
    )
    d = sc.loc[mask, ["batter", "estimated_woba_using_speedangle",
                      "woba_value"]].copy()
    if d.empty:
        _ELITE_POOL_CACHE[key] = frozenset()
        return frozenset()
    xw = d["estimated_woba_using_speedangle"].astype("float64")
    xw = xw.fillna(d["woba_value"].astype("float64"))
    d["xw"] = xw
    grp = d.groupby("batter").agg(xwoba=("xw", "mean"), pa=("xw", "size"))
    grp = grp[grp["pa"] >= int(min_pa)]
    top = grp.sort_values("xwoba", ascending=False).head(int(top_n))
    pool = frozenset(int(b) for b in top.index)
    _ELITE_POOL_CACHE[key] = pool
    return pool


def compute_season_pa_totals(
    sc: pd.DataFrame, season: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Total plate appearances in the `season` REGULAR season, per batter
    and per pitcher (PAs faced). Single shared source for the dashboard,
    console, and enriched-CSV sample-size columns (b_pa_26 / p_pa_26).

    A PA is a distinct (game_pk, at_bat_number) whose terminal pitch has a
    non-null `events`. Restricted to regular-season games (game_type == 'R'
    when that column is present — so spring-training PAs don't inflate the
    count) and to `season` (game_year if present, else game_date's year).

    Use to flag small-sample players whose rolling windows are unreliable
    (e.g. a callup with < 50 PAs, or a pitcher with ~50 PAs faced = 2-3
    starts).

    Returns (batter_pa, pitcher_pa):
        batter_pa  : [batter_id (int64),  b_pa_<yy> (int64)]
        pitcher_pa : [pitcher_id (int64), p_pa_<yy> (int64)]
    where <yy> is the 2-digit season (e.g. b_pa_26 / p_pa_26 for 2026).
    """
    suf = f"{season % 100:02d}"
    bcol, pcol = f"b_pa_{suf}", f"p_pa_{suf}"

    yr = (pd.to_numeric(sc["game_year"], errors="coerce")
          if "game_year" in sc.columns
          else pd.to_datetime(sc["game_date"], errors="coerce").dt.year)
    mask = (yr == season) & sc["events"].notna()
    if "game_type" in sc.columns:
        mask = mask & (sc["game_type"] == "R")
    pa = sc.loc[mask].drop_duplicates(["game_pk", "at_bat_number"])

    batter_pa = (
        pa.groupby("batter").size().rename(bcol).reset_index()
          .rename(columns={"batter": "batter_id"})
    )
    batter_pa["batter_id"] = batter_pa["batter_id"].astype("int64")
    batter_pa[bcol] = batter_pa[bcol].astype("int64")

    pitcher_pa = (
        pa.groupby("pitcher").size().rename(pcol).reset_index()
          .rename(columns={"pitcher": "pitcher_id"})
    )
    pitcher_pa["pitcher_id"] = pitcher_pa["pitcher_id"].astype("int64")
    pitcher_pa[pcol] = pitcher_pa[pcol].astype("int64")
    return batter_pa, pitcher_pa


# ---------------------------------------------------------------------------
# Tier 1 features (v1 any-hit models)
# ---------------------------------------------------------------------------
# statcast `events` taxonomy. Lowercase, unlike mlbStats `event`.
HIT_EVENTS_SC = frozenset({"single", "double", "triple", "home_run"})
K_EVENTS_SC  = frozenset({"strikeout", "strikeout_double_play"})
# AB-eligible events (denominator for batting average). Excludes walks,
# HBP, sacrifices, catcher interference.
NON_AB_EVENTS_SC = frozenset({
    "walk", "hit_by_pitch", "sac_fly", "sac_bunt", "sac_fly_double_play",
    "sac_bunt_double_play", "catcher_interf", "intent_walk", "passed_ball",
    "wild_pitch",
})
# "Out" events for the Feature C put-away numerator. Includes K + every
# batted-ball out. Sacrifice flies count as outs (the BBE was caught) but
# *do* still produce a run, so we keep them in the out bucket.
OUT_EVENTS_SC = K_EVENTS_SC | frozenset({
    "field_out", "force_out", "grounded_into_double_play",
    "double_play", "triple_play", "fielders_choice",
    "fielders_choice_out", "field_error",
    "sac_fly", "sac_bunt", "sac_fly_double_play", "sac_bunt_double_play",
})

# Pitch-type → coarse group. Tier 1 / Feature B.
PITCH_GROUP_MAP = {
    "FF": "fastball", "SI": "fastball", "FT": "fastball", "FA": "fastball",
    "SL": "breaking", "SV": "breaking", "ST": "breaking", "FC": "breaking",
    "CU": "breaking", "KC": "breaking",
    "CH": "offspeed", "CS": "offspeed", "FS": "offspeed",
}
PITCH_GROUPS = ("fastball", "breaking", "offspeed")


def _pa_reduce(sc: pd.DataFrame) -> pd.DataFrame:
    """Shared PA-level reduction of statcast_raw — one row per PA, with
    xwoba_pa / is_hit / is_k / is_ab / is_out / pitch_type / pitch_group
    populated. Used by the Tier 1 builders below."""
    pa_mask = sc["events"].notna() & sc["woba_denom"].notna()
    pa = sc.loc[pa_mask].drop_duplicates(
        subset=["game_pk", "at_bat_number"], keep="last"
    ).copy()
    pa["xwoba_pa"] = pa["estimated_woba_using_speedangle"].astype("float64").fillna(
        pa["woba_value"].astype("float64")
    )
    pa["is_hit"] = pa["events"].isin(HIT_EVENTS_SC).astype("float64")
    pa["is_k"]   = pa["events"].isin(K_EVENTS_SC).astype("float64")
    pa["is_out"] = pa["events"].isin(OUT_EVENTS_SC).astype("float64")
    pa["is_ab"]  = (~pa["events"].isin(NON_AB_EVENTS_SC)).astype("float64")
    pa["pitch_group"] = pa["pitch_type"].map(PITCH_GROUP_MAP)
    pa["game_date"] = pd.to_datetime(pa["game_date"])
    return pa


def compute_bullpen_aggregates(
    sc: pd.DataFrame, ml: pd.DataFrame, pyd: pd.DataFrame,
    window: int = 50,
) -> pd.DataFrame:
    """Per-(pitcher_team_id, game_date) bullpen rolling aggregates.

    Bullpen PA = a PA whose pitcher is NOT the home or away starter for
    that game (per mlbStats home_starter_id / away_starter_id). The PA's
    pitching-team id is resolved through mlbStats_pitcherYTD which has
    one row per (game_id, pitcher_id) with pitcher_team_id.

    Returns one snapshot per (pitcher_team_id, game_date) with columns:
        p_bullpen_xwoba_{window}pa
        p_bullpen_hitrate_{window}pa
        p_bullpen_krate_{window}pa

    Callers must merge_asof with allow_exact_matches=False so a game's
    own bullpen PAs don't leak into its features.
    """
    pa = _pa_reduce(sc)

    starters = ml.drop_duplicates("game_id")[
        ["game_id", "home_starter_id", "away_starter_id"]
    ].rename(columns={"game_id": "game_pk"})
    starters["game_pk"] = starters["game_pk"].astype("int64")
    pa["game_pk"] = pa["game_pk"].astype("int64")
    pa = pa.merge(starters, on="game_pk", how="inner")
    pa["is_starter"] = (
        (pa["pitcher"] == pa["home_starter_id"]) |
        (pa["pitcher"] == pa["away_starter_id"])
    )
    pa = pa.loc[~pa["is_starter"]].copy()

    pyd_team = pyd.drop_duplicates(["game_id", "pitcher_id"])[
        ["game_id", "pitcher_id", "pitcher_team_id"]
    ].rename(columns={"game_id": "game_pk", "pitcher_id": "pitcher"})
    pyd_team["game_pk"] = pyd_team["game_pk"].astype("int64")
    pa = pa.merge(pyd_team, on=["game_pk", "pitcher"], how="left")
    pa = pa.dropna(subset=["pitcher_team_id"]).copy()
    pa["pitcher_team_id"] = pa["pitcher_team_id"].astype("int64")

    pa = pa.sort_values(
        ["pitcher_team_id", "game_date", "at_bat_number"]
    ).reset_index(drop=True)
    g = pa.groupby("pitcher_team_id", sort=False)
    mp = max(5, window // 5)
    out_cols = []
    for stat in ("xwoba_pa", "is_hit", "is_k"):
        col_name = {
            "xwoba_pa": f"p_bullpen_xwoba_{window}pa",
            "is_hit":   f"p_bullpen_hitrate_{window}pa",
            "is_k":     f"p_bullpen_krate_{window}pa",
        }[stat]
        pa[col_name] = g[stat].transform(
            lambda s: s.rolling(window, min_periods=mp).mean()
        )
        out_cols.append(col_name)

    snap = (
        pa.groupby(["pitcher_team_id", "game_date"], as_index=False).tail(1)
        [["pitcher_team_id", "game_date"] + out_cols]
        .sort_values(["game_date", "pitcher_team_id"])
        .reset_index(drop=True)
    )
    return snap


def compute_batter_pitchtype_features(
    sc: pd.DataFrame, window: int = 100,
) -> pd.DataFrame:
    """Per-(batter, game_date) splits within last `window` PAs by the
    pitch group the PA ended on.

    For each group g ∈ {fastball, breaking, offspeed} returns:
        b_ba_vs_{g}_{window}pa     = hits / ABs within last `window` PAs
                                     whose ending pitch was in group g
        b_xwoba_vs_{g}_{window}pa  = mean xwoba_pa over the same subset

    NaN where the batter had no PAs in that group inside the window.
    Caller merge_asof's on (batter_id, game_date) with allow_exact_matches=False.
    """
    pa = _pa_reduce(sc)
    pa = pa.dropna(subset=["pitch_group"]).copy()

    for grp in PITCH_GROUPS:
        m = (pa["pitch_group"] == grp).astype("float64")
        pa[f"hit_{grp}"]   = pa["is_hit"] * m
        pa[f"ab_{grp}"]    = pa["is_ab"]  * m
        # xwOBA contribution restricted to this group; the rolling mean
        # later divides by group-count, not window size.
        pa[f"xwoba_{grp}"] = np.where(pa["pitch_group"] == grp, pa["xwoba_pa"], np.nan)
        pa[f"in_{grp}"]    = m  # group-count denominator for mean

    pa = pa.sort_values(["batter", "game_date", "at_bat_number"]).reset_index(drop=True)
    gb = pa.groupby("batter", sort=False)
    mp = max(5, window // 5)

    out_cols: list[str] = []
    for grp in PITCH_GROUPS:
        hits_r = gb[f"hit_{grp}"].transform(
            lambda s: s.rolling(window, min_periods=mp).sum()
        )
        abs_r  = gb[f"ab_{grp}"].transform(
            lambda s: s.rolling(window, min_periods=mp).sum()
        )
        n_in   = gb[f"in_{grp}"].transform(
            lambda s: s.rolling(window, min_periods=mp).sum()
        )
        xwoba_sum = gb[f"xwoba_{grp}"].transform(
            lambda s: s.rolling(window, min_periods=mp).sum()
        )

        ba_col    = f"b_ba_vs_{grp}_{window}pa"
        xwoba_col = f"b_xwoba_vs_{grp}_{window}pa"
        pa[ba_col]    = np.where(abs_r > 0, hits_r / abs_r, np.nan)
        pa[xwoba_col] = np.where(n_in > 0, xwoba_sum / n_in, np.nan)
        out_cols.extend([ba_col, xwoba_col])

    snap = (
        pa.groupby(["batter", "game_date"], as_index=False).tail(1)
        [["batter", "game_date"] + out_cols]
        .rename(columns={"batter": "batter_id"})
    )
    snap["batter_id"] = snap["batter_id"].astype("int64")
    return snap.sort_values(["game_date", "batter_id"]).reset_index(drop=True)


def compute_pitcher_putaway(
    sc: pd.DataFrame,
    primary_window: int = 250,
    putaway_window: int = 50,
) -> pd.DataFrame:
    """Per-(pitcher, game_date) put-away rate on the pitcher's primary
    and secondary pitch types.

    Primary / secondary identification is currently pitcher-LEVEL across
    the full statcast_raw window (the two most-used pitch types in their
    last `primary_window` PAs faced, computed once per pitcher). Pitch
    mix is stable enough that the rolling refinement isn't worth the
    cost for v1; we revisit if the feature ranks poorly.

    Returns columns:
        p_putaway_primary_{putaway_window}pa
        p_putaway_secondary_{putaway_window}pa

    Each is fraction of the last `putaway_window` PAs faced that ended
    on the primary (resp. secondary) pitch AS an out (K or otherwise).
    """
    pa = _pa_reduce(sc)
    pa = pa.dropna(subset=["pitch_type"]).copy()
    pa = pa.sort_values(["pitcher", "game_date", "at_bat_number"]).reset_index(drop=True)

    # Per-pitcher last `primary_window` PAs → top-2 pitch types by count.
    tail = pa.groupby("pitcher", as_index=False).tail(primary_window)
    counts = tail.groupby(["pitcher", "pitch_type"]).size().rename("n").reset_index()
    counts = counts.sort_values(["pitcher", "n"], ascending=[True, False])
    top = counts.groupby("pitcher", as_index=False).head(2)
    top = top.copy()
    top["rank"] = top.groupby("pitcher").cumcount() # 0 = primary, 1 = secondary
    primary = (
        top[top["rank"] == 0][["pitcher", "pitch_type"]]
        .rename(columns={"pitch_type": "primary_pitch"})
    )
    secondary = (
        top[top["rank"] == 1][["pitcher", "pitch_type"]]
        .rename(columns={"pitch_type": "secondary_pitch"})
    )
    pa = pa.merge(primary,   on="pitcher", how="left")
    pa = pa.merge(secondary, on="pitcher", how="left")

    pa["primary_putaway"]   = (
        (pa["pitch_type"] == pa["primary_pitch"]).astype("float64")
        * pa["is_out"]
    )
    pa["secondary_putaway"] = (
        (pa["pitch_type"] == pa["secondary_pitch"]).astype("float64")
        * pa["is_out"]
    )

    g  = pa.groupby("pitcher", sort=False)
    mp = max(5, putaway_window // 5)
    primary_col   = f"p_putaway_primary_{putaway_window}pa"
    secondary_col = f"p_putaway_secondary_{putaway_window}pa"
    pa[primary_col] = g["primary_putaway"].transform(
        lambda s: s.rolling(putaway_window, min_periods=mp).mean()
    )
    pa[secondary_col] = g["secondary_putaway"].transform(
        lambda s: s.rolling(putaway_window, min_periods=mp).mean()
    )

    snap = (
        pa.groupby(["pitcher", "game_date"], as_index=False).tail(1)
        [["pitcher", "game_date", primary_col, secondary_col]]
        .rename(columns={"pitcher": "pitcher_id"})
    )
    snap["pitcher_id"] = snap["pitcher_id"].astype("int64")
    return snap.sort_values(["game_date", "pitcher_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# v2 features (Group B context: walk rate, team BA, contact rate)
# ---------------------------------------------------------------------------
WALK_EVENTS_SC = frozenset({"walk", "intent_walk"})


def compute_batter_walk_rate(
    sc: pd.DataFrame, window: int = 50,
) -> pd.DataFrame:
    """Per-(batter, game_date) walk rate over the last `window` PAs.

    Returns columns: [batter_id, game_date, b_walk_rate_{window}pa].
    Callers merge_asof on (batter_id, game_date) with
    allow_exact_matches=False so today's PAs don't leak.
    """
    pa = _pa_reduce(sc)
    pa["is_walk"] = pa["events"].isin(WALK_EVENTS_SC).astype("float64")
    pa = pa.sort_values(["batter", "game_date", "at_bat_number"]).reset_index(drop=True)
    g = pa.groupby("batter", sort=False)
    mp = max(5, window // 5)
    col = f"b_walk_rate_{window}pa"
    pa[col] = g["is_walk"].transform(lambda s: s.rolling(window, min_periods=mp).mean())
    snap = (
        pa.groupby(["batter", "game_date"], as_index=False).tail(1)
        [["batter", "game_date", col]]
        .rename(columns={"batter": "batter_id"})
    )
    snap["batter_id"] = snap["batter_id"].astype("int64")
    return snap.sort_values(["game_date", "batter_id"]).reset_index(drop=True)


def compute_team_ba_7d(
    sc: pd.DataFrame, days: int = 7,
) -> pd.DataFrame:
    """Per-(batter_team_abbr, game_date) trailing-`days`-day team BA.

    Returns columns: [batter_team_abbr, game_date, team_ba_7d].

    Batter's team is derived from inning_topbot + statcast home/away_team
    on each PA — `Top` = away batting, `Bot` = home batting. The rolling
    window is calendar-day based (not PA-count), so a slow week with few
    PAs still produces a meaningful sample. Callers merge_asof on
    (batter_team_abbr, game_date) with allow_exact_matches=False.
    """
    pa = _pa_reduce(sc)
    pa["batter_team_abbr"] = np.where(
        pa["inning_topbot"] == "Top", pa["away_team"], pa["home_team"]
    )
    pa = pa.dropna(subset=["batter_team_abbr"]).copy()
    pa["game_date"] = pd.to_datetime(pa["game_date"])

    daily = (
        pa.groupby(["batter_team_abbr", "game_date"], as_index=False)
        .agg(n_ab=("is_ab", "sum"), n_hit=("is_hit", "sum"))
        .sort_values(["batter_team_abbr", "game_date"])
        .reset_index(drop=True)
    )

    # Calendar-day rolling sum, computed per-team via pandas' time-window
    # rolling. Set the date as the index so the offset string `"{days}d"`
    # is interpreted as days, not row count.
    def _roll(g: pd.DataFrame) -> pd.DataFrame:
        gi = g.set_index("game_date").sort_index()
        gi[["n_ab_w", "n_hit_w"]] = gi[["n_ab", "n_hit"]].rolling(f"{days}d").sum()
        return gi.reset_index()

    # `include_groups=False` silences the pandas 2.2+ FutureWarning by
    # not passing the group column inside `_roll`. We use the default
    # `group_keys=True` so the team key is preserved in the result
    # index, then reset_index to lift it back into a column.
    rolled = (
        daily.groupby("batter_team_abbr").apply(_roll, include_groups=False)
             .reset_index(level=0)        # batter_team_abbr → column
             .reset_index(drop=True)
    )
    rolled["team_ba_7d"] = np.where(
        rolled["n_ab_w"] > 0, rolled["n_hit_w"] / rolled["n_ab_w"], np.nan
    )
    return (
        rolled[["batter_team_abbr", "game_date", "team_ba_7d"]]
        .sort_values(["game_date", "batter_team_abbr"])
        .reset_index(drop=True)
    )


def compute_pitcher_contact_rate(
    sc: pd.DataFrame, window: int = 50,
) -> pd.DataFrame:
    """Per-(pitcher, game_date) fraction of last `window` PAs that ended
    with the ball in play.

    Definition (per user spec): is_bip = events NOT in
    {strikeout, strikeout_double_play, walk, intent_walk}. So HBP and
    other rare PA endings count as BIP too. Returns columns:
    [pitcher_id, game_date, p_contact_rate_{window}pa].
    """
    pa = _pa_reduce(sc)
    is_no_contact = pa["events"].isin(K_EVENTS_SC | WALK_EVENTS_SC).astype("float64")
    pa["is_bip"] = 1.0 - is_no_contact
    pa = pa.sort_values(["pitcher", "game_date", "at_bat_number"]).reset_index(drop=True)
    g = pa.groupby("pitcher", sort=False)
    mp = max(5, window // 5)
    col = f"p_contact_rate_{window}pa"
    pa[col] = g["is_bip"].transform(lambda s: s.rolling(window, min_periods=mp).mean())
    snap = (
        pa.groupby(["pitcher", "game_date"], as_index=False).tail(1)
        [["pitcher", "game_date", col]]
        .rename(columns={"pitcher": "pitcher_id"})
    )
    snap["pitcher_id"] = snap["pitcher_id"].astype("int64")
    return snap.sort_values(["game_date", "pitcher_id"]).reset_index(drop=True)


def compute_rolling_window_features(
    pa_df: pd.DataFrame, entity_col: str, windows, prefix: str,
) -> pd.DataFrame:
    """Per-(entity, game_date) snapshot of rolling-window stats AND their
    same-window deltas, for batters (entity_col="batter", prefix="b") or
    pitchers (entity_col="pitcher", prefix="p").

    For each window N and stat s in (xwoba, ev, hit):  (k RETIRED — the
    rolling strikeout-rate features were removed from all 3 active models)
        {prefix}_{s}_{N}pa        — mean of s over the most recent N PAs
                                    (PAs 1..N). The existing absolute value.
        {prefix}_{s}_{N}pa_delta  — the current N-window mean MINUS the
                                    same N-window mean shifted back N PAs
                                    (the N PAs immediately before the
                                    current window, PAs N+1..2N).
                                    Positive = the recent window is hotter
                                    than the prior one (improving trend).

    The delta is NaN until ~2N PAs of history exist; it is filled with 0
    (= neutral / "no recent change") so a thin-history entity reads as no
    trend rather than a median-imputed guess. The absolute features keep
    their NaN → median-imputation behavior unchanged.

    Leak-free by the same contract as the absolute features: the per-PA
    rolling value is reduced to the LAST pre-game row per (entity,
    game_date); callers merge_asof backward with allow_exact_matches=False
    so a game's own PAs never enter its own feature.

    `pa_df` must carry: entity_col, game_date, at_bat_number, and the stat
    sources xwoba_pa / ev / is_hit. (is_k is no longer consumed here — the
    rolling K-rate features b_k_*pa / p_k_*pa and their deltas were retired.)
    """
    df = pa_df.sort_values(
        [entity_col, "game_date", "at_bat_number"]
    ).reset_index(drop=True)
    g = df.groupby(entity_col, sort=False)
    ent = df[entity_col]
    out = df[[entity_col, "game_date"]].copy()
    for N in windows:
        mp = max(5, N // 5)
        for stat, col in (("xwoba", "xwoba_pa"), ("ev", "ev"),
                          ("hit", "is_hit")):
            roll = g[col].transform(
                lambda s: s.rolling(N, min_periods=mp).mean()
            )
            # Previous same-size window = the current rolling series
            # shifted back N rows WITHIN each entity (never across
            # entities). delta = current − previous.
            prev = roll.groupby(ent, sort=False).shift(N)
            out[f"{prefix}_{stat}_{N}pa"] = roll
            out[f"{prefix}_{stat}_{N}pa_delta"] = (roll - prev).fillna(0.0)
    out = out.groupby([entity_col, "game_date"], as_index=False).tail(1)
    return out.sort_values(["game_date", entity_col]).reset_index(drop=True)


def compute_pitcher_xwoba_25pa(sc: pd.DataFrame) -> pd.DataFrame:
    """Per-(pitcher, game_date) snapshot of p_xwoba_25pa — the pitcher's
    rolling xwOBA-allowed over his last 25 PAs faced — plus its same-window
    delta p_xwoba_25pa_delta (current 25 PA mean − the 25 PA mean shifted
    back 25 PAs; NaN until ~50 PAs of history, filled with 0 = no trend).

    Uses the SAME PA reduction (events & woba_denom non-null, dedup by
    game_pk/at_bat_number; xwoba_pa = estimated_woba_using_speedangle
    falling back to woba_value) and the SAME rolling logic the 50/100/150
    PA pitcher windows use, with window=25 / min_periods=5. Computed for
    all pitchers.

    Each day-end snapshot reflects the window INCLUDING that day's PAs;
    callers merge_asof backward on (pitcher_id, game_date) with
    allow_exact_matches=False so a game's own PAs never leak into its own
    feature — identical leak gate to the other PA-window snapshots and to
    the retired compute_pitcher_l3_ba it replaces.

    Returns columns [pitcher_id, game_date, p_xwoba_25pa,
    p_xwoba_25pa_delta].
    """
    pa = _pa_reduce(sc)
    pa = pa.sort_values(
        ["pitcher", "game_date", "at_bat_number"]
    ).reset_index(drop=True)
    pa["p_xwoba_25pa"] = pa.groupby("pitcher", sort=False)["xwoba_pa"].transform(
        lambda s: s.rolling(25, min_periods=5).mean()
    )
    pa["p_xwoba_25pa_delta"] = (
        pa["p_xwoba_25pa"]
        - pa.groupby("pitcher", sort=False)["p_xwoba_25pa"].shift(25)
    ).fillna(0.0)
    snap = (
        pa.groupby(["pitcher", "game_date"], as_index=False).tail(1)
        [["pitcher", "game_date", "p_xwoba_25pa", "p_xwoba_25pa_delta"]]
        .rename(columns={"pitcher": "pitcher_id"})
    )
    snap["pitcher_id"] = snap["pitcher_id"].astype("int64")
    return snap.sort_values(["game_date", "pitcher_id"]).reset_index(drop=True)


# ── RETIRED 2026-05 — compute_pitcher_l3_ba ──────────────────────────────
# Replaced everywhere by p_xwoba_25pa (compute_pitcher_xwoba_25pa above)
# across all 3 active training scripts, all active inference builders, and
# the dashboard / landscape display layers. No longer imported by any
# active script. Kept here, commented out, in case a legacy model bundle
# that still lists p_l3_ba in its feature_cols needs to be re-run — restore
# it as a live `def` to revive that path.
#
# def compute_pitcher_l3_ba(ml: pd.DataFrame) -> pd.DataFrame:
#     """Per-(pitcher_id, game_date) BA-allowed over the pitcher's last
#     3 STARTER appearances ending on/before that game_date.
#
#     Only PAs where the pitcher was the game's starter (per
#     home_starter_id / away_starter_id) feed the rolling window —
#     reliever cameos never enter. Each snapshot row at date D reflects
#     the L3 INCLUDING that day's start, which is what merge_asof
#     consumes:
#
#         agg = agg.sort_values(["game_date", "starter_id"]).reset_index(drop=True)
#         agg = pd.merge_asof(
#             agg, compute_pitcher_l3_ba(ml).rename(columns={"pitcher_id": "starter_id"}),
#             on="game_date", by="starter_id",
#             direction="backward", allow_exact_matches=False,
#         )
#
#     The `allow_exact_matches=False` is the leak gate: a starter's
#     current game can't appear in its own feature.
#
#     Returns columns [pitcher_id, game_date, p_l3_ba]. NaN where the
#     pitcher had fewer than 1 AB across their L3 window.
#     """
#     cols = [
#         "pitcher_id", "game_id", "game_date", "event",
#         "home_starter_id", "away_starter_id",
#     ]
#     sub = ml.loc[ml["event"].isin(AB_EVENTS_ML), cols].copy()
#     sub["is_starter"] = (
#         (sub["pitcher_id"] == sub["home_starter_id"])
#         | (sub["pitcher_id"] == sub["away_starter_id"])
#     )
#     sub = sub.loc[sub["is_starter"]].copy()
#     sub["game_date"] = pd.to_datetime(sub["game_date"])
#     sub["is_ab"]  = sub["event"].isin(AB_EVENTS_ML).astype("int16")
#     sub["is_hit"] = sub["event"].isin(HIT_EVENTS_ML).astype("int16")
#
#     # Per-game AB / hit totals for the starter
#     bg = sub.groupby(
#         ["pitcher_id", "game_id", "game_date"], as_index=False,
#     ).agg(abs_g=("is_ab", "sum"), hits_g=("is_hit", "sum"))
#     bg = bg.sort_values(["pitcher_id", "game_date"]).reset_index(drop=True)
#
#     # Rolling sum across last 3 starts INCLUDING the current one. Merge
#     # callers use allow_exact_matches=False to keep the current game
#     # out of its own feature.
#     g = bg.groupby("pitcher_id", sort=False)
#     bg["abs_l3"]  = g["abs_g"].transform(lambda s: s.rolling(3, min_periods=1).sum())
#     bg["hits_l3"] = g["hits_g"].transform(lambda s: s.rolling(3, min_periods=1).sum())
#     bg["p_l3_ba"] = np.where(
#         bg["abs_l3"] > 0, bg["hits_l3"] / bg["abs_l3"], np.nan,
#     )
#     out = bg[["pitcher_id", "game_date", "p_l3_ba"]].copy()
#     out["pitcher_id"] = out["pitcher_id"].astype("int64")
#     return out.sort_values(["game_date", "pitcher_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Times-Through-Order (TTO) features
# ---------------------------------------------------------------------------
# Tag every statcast PA with how many times that batter has faced that
# pitcher in the same game (1, 2, 3+). Used by both pitcher and batter
# TTO helpers below. Returns a copy of `_pa_reduce(sc)` with a new
# `tto` column. Capped at 3.
def _tag_tto(pa: pd.DataFrame) -> pd.DataFrame:
    pa = pa.sort_values(["game_pk", "batter", "pitcher",
                         "at_bat_number"]).reset_index(drop=True)
    pa["tto"] = (
        pa.groupby(["game_pk", "batter", "pitcher"], sort=False).cumcount() + 1
    ).clip(upper=3).astype("int8")
    return pa


def compute_pitcher_tto_snapshot(
    sc: pd.DataFrame, window: int = 150,
) -> pd.DataFrame:
    """Per-(pitcher, game_date) Times-Through-Order BA-allowed.

    Splits the pitcher's PAs into TTO bucket 1 (first time facing that
    batter today) and TTO bucket 3+ (third or later look). Rolls each
    bucket independently over the last `window` such PAs, then computes
    the decay ratio. Output columns:
        p_ba_tto1_{window}pa
        p_ba_tto3_{window}pa
        p_tto_decay = tto3 / tto1  (>1 = pitcher fades late, ~1 = sustains)

    Division-by-zero (tto1 == 0) → decay = 1.0 (neutral). Callers
    merge_asof on (pitcher_id, game_date) with allow_exact_matches=False.
    """
    pa = _pa_reduce(sc)
    pa = _tag_tto(pa)

    out = pa.sort_values(["pitcher", "game_date",
                          "at_bat_number"]).reset_index(drop=True)

    # Per-bucket masked is_hit / is_ab so the rolling sum tracks only
    # the bucket of interest. NaN values would poison the .sum()
    # rolling, so use 0 sentinel for non-bucket rows.
    for bucket, label in ((1, "tto1"), (3, "tto3")):
        mask = (out["tto"] == bucket).astype("float64") if bucket == 1 else \
               (out["tto"] >= bucket).astype("float64")
        out[f"_hit_{label}"] = out["is_hit"] * mask
        out[f"_ab_{label}"]  = out["is_ab"]  * mask

    mp = max(5, window // 5)
    g = out.groupby("pitcher", sort=False)
    for label in ("tto1", "tto3"):
        h = g[f"_hit_{label}"].transform(
            lambda s: s.rolling(window, min_periods=mp).sum())
        a = g[f"_ab_{label}"].transform(
            lambda s: s.rolling(window, min_periods=mp).sum())
        out[f"p_ba_{label}_{window}pa"] = np.where(a > 0, h / a, np.nan)

    out["p_tto_decay"] = np.where(
        out[f"p_ba_tto1_{window}pa"] > 0,
        out[f"p_ba_tto3_{window}pa"] / out[f"p_ba_tto1_{window}pa"],
        1.0,
    )

    snap = (
        out.groupby(["pitcher", "game_date"], as_index=False).tail(1)
        [["pitcher", "game_date",
          f"p_ba_tto1_{window}pa", f"p_ba_tto3_{window}pa", "p_tto_decay"]]
        .rename(columns={"pitcher": "pitcher_id"})
    )
    snap["pitcher_id"] = snap["pitcher_id"].astype("int64")
    return snap.sort_values(["game_date", "pitcher_id"]).reset_index(drop=True)


def compute_batter_tto_snapshot(
    sc: pd.DataFrame, window: int = 50,
) -> pd.DataFrame:
    """Per-(batter, game_date) Times-Through-Order BA.

    Mirrors compute_pitcher_tto_snapshot but on the batter side.
    Output columns:
        b_ba_tto1_{window}pa
        b_ba_tto3_{window}pa
        b_tto_improvement = tto3 / tto1  (>1 = batter adjusts)

    Division-by-zero (tto1 == 0) → improvement = 1.0 (neutral).
    """
    pa = _pa_reduce(sc)
    pa = _tag_tto(pa)

    out = pa.sort_values(["batter", "game_date",
                          "at_bat_number"]).reset_index(drop=True)

    for bucket, label in ((1, "tto1"), (3, "tto3")):
        mask = (out["tto"] == bucket).astype("float64") if bucket == 1 else \
               (out["tto"] >= bucket).astype("float64")
        out[f"_hit_{label}"] = out["is_hit"] * mask
        out[f"_ab_{label}"]  = out["is_ab"]  * mask

    mp = max(5, window // 5)
    g = out.groupby("batter", sort=False)
    for label in ("tto1", "tto3"):
        h = g[f"_hit_{label}"].transform(
            lambda s: s.rolling(window, min_periods=mp).sum())
        a = g[f"_ab_{label}"].transform(
            lambda s: s.rolling(window, min_periods=mp).sum())
        out[f"b_ba_{label}_{window}pa"] = np.where(a > 0, h / a, np.nan)

    out["b_tto_improvement"] = np.where(
        out[f"b_ba_tto1_{window}pa"] > 0,
        out[f"b_ba_tto3_{window}pa"] / out[f"b_ba_tto1_{window}pa"],
        1.0,
    )

    snap = (
        out.groupby(["batter", "game_date"], as_index=False).tail(1)
        [["batter", "game_date",
          f"b_ba_tto1_{window}pa", f"b_ba_tto3_{window}pa",
          "b_tto_improvement"]]
        .rename(columns={"batter": "batter_id"})
    )
    snap["batter_id"] = snap["batter_id"].astype("int64")
    return snap.sort_values(["game_date", "batter_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Zone swing / attack features
# ---------------------------------------------------------------------------
# Statcast zone numbering: 1-9 are inside the strike zone (the 3x3 grid),
# 11-14 are the four corners of the buffer ring outside the zone.
IN_ZONE_VALS  = frozenset(range(1, 10))
OUT_ZONE_VALS = frozenset({11, 12, 13, 14})

# `description` values that count as a swing — every motion that
# actually committed bat. Excludes called strikes, balls, and pitchouts.
SWING_DESCRIPTIONS = frozenset({
    "swinging_strike", "swinging_strike_blocked",
    "foul", "foul_tip", "foul_bunt", "missed_bunt",
    "hit_into_play",
})
# Contact = the swing made contact with the ball (whether or not the
# ball was put in play).
CONTACT_DESCRIPTIONS = frozenset({"hit_into_play", "foul", "foul_tip"})


def _tag_zone_pitches(sc: pd.DataFrame) -> pd.DataFrame:
    """Pitch-level reduction for zone-discipline features. Returns a
    copy of sc with: in_zone (1/0), out_zone (1/0), is_swing (1/0),
    is_contact (1/0), game_date (datetime). One row per pitch, not
    per PA — these are pitch-level rates, not PA-level."""
    out = sc.copy()
    out["game_date"] = pd.to_datetime(out["game_date"])
    z = pd.to_numeric(out.get("zone"), errors="coerce")
    out["in_zone"]    = z.isin(IN_ZONE_VALS).astype("float64")
    out["out_zone"]   = z.isin(OUT_ZONE_VALS).astype("float64")
    desc = out.get("description").fillna("")
    out["is_swing"]   = desc.isin(SWING_DESCRIPTIONS).astype("float64")
    out["is_contact"] = desc.isin(CONTACT_DESCRIPTIONS).astype("float64")
    return out


def _roll_ratio(series_num: pd.Series, series_den: pd.Series,
                window: int) -> pd.Series:
    """Rolling (sum num / sum den) within an already-grouped frame."""
    mp = max(20, window // 5)
    num = series_num.rolling(window, min_periods=mp).sum()
    den = series_den.rolling(window, min_periods=mp).sum()
    return np.where(den > 0, num / den, np.nan)


def compute_batter_zone_discipline(
    sc: pd.DataFrame, window: int = 50,
) -> pd.DataFrame:
    """Per-(batter, game_date) zone-discipline snapshots over the last
    `window` PAs the batter faced. Pitch-level rates rolled at the
    PA-end frontier.

    Output columns:
        b_zone_swing_rate_{window}pa    swings on in-zone / in-zone seen
        b_zone_contact_rate_{window}pa  contact on in-zone swings / in-zone swings
        b_chase_rate_{window}pa         swings on out-of-zone / out-of-zone seen

    Window is PA-count based — we tag each pitch with the PA number
    within the batter's career, snap at PA boundaries, then keep the
    last row per (batter, game_date).
    """
    pitches = _tag_zone_pitches(sc)
    pitches = pitches.sort_values(
        ["batter", "game_date", "at_bat_number"]).reset_index(drop=True)

    # Working numerator + denominator columns
    pitches["_in_swing"]   = pitches["in_zone"]  * pitches["is_swing"]
    pitches["_in_contact"] = pitches["in_zone"]  * pitches["is_swing"] * pitches["is_contact"]
    pitches["_in_swing_d"] = pitches["in_zone"]  * pitches["is_swing"]
    pitches["_out_swing"]  = pitches["out_zone"] * pitches["is_swing"]

    g = pitches.groupby("batter", sort=False)
    # rate = (rolling sum of numerator) / (rolling sum of denominator).
    # include_groups=False silences the pandas 2.2+ FutureWarning; the
    # lambdas don't reference the group column, so dropping it is a no-op.
    pitches[f"b_zone_swing_rate_{window}pa"] = g.apply(
        lambda gd: pd.Series(
            _roll_ratio(gd["_in_swing"], gd["in_zone"], window),
            index=gd.index),
        include_groups=False,
    ).droplevel(0)
    pitches[f"b_zone_contact_rate_{window}pa"] = g.apply(
        lambda gd: pd.Series(
            _roll_ratio(gd["_in_contact"], gd["_in_swing_d"], window),
            index=gd.index),
        include_groups=False,
    ).droplevel(0)
    pitches[f"b_chase_rate_{window}pa"] = g.apply(
        lambda gd: pd.Series(
            _roll_ratio(gd["_out_swing"], gd["out_zone"], window),
            index=gd.index),
        include_groups=False,
    ).droplevel(0)

    cols = [f"b_zone_swing_rate_{window}pa",
            f"b_zone_contact_rate_{window}pa",
            f"b_chase_rate_{window}pa"]
    snap = (
        pitches.groupby(["batter", "game_date"], as_index=False).tail(1)
        [["batter", "game_date"] + cols]
        .rename(columns={"batter": "batter_id"})
    )
    snap["batter_id"] = snap["batter_id"].astype("int64")
    return snap.sort_values(["game_date", "batter_id"]).reset_index(drop=True)


def compute_pitcher_zone_attack(
    sc: pd.DataFrame, window: int = 50,
) -> pd.DataFrame:
    """Per-(pitcher, game_date) zone-attack snapshots over the last
    `window` PAs the pitcher threw.

    Output columns:
        p_zone_rate_{window}pa         in-zone pitches / total pitches
        p_chase_induced_{window}pa     batter swings on pitcher's out-of-zone /
                                       out-of-zone thrown

    Pitch-level rates rolled at the PA-end frontier; final snapshot is
    the last pitch in the last PA per (pitcher, game_date).
    """
    pitches = _tag_zone_pitches(sc)
    pitches = pitches.sort_values(
        ["pitcher", "game_date", "at_bat_number"]).reset_index(drop=True)
    pitches["_pitch"]     = 1.0
    pitches["_out_swing"] = pitches["out_zone"] * pitches["is_swing"]

    g = pitches.groupby("pitcher", sort=False)
    # include_groups=False silences the pandas 2.2+ FutureWarning; the
    # lambdas don't reference the group column.
    pitches[f"p_zone_rate_{window}pa"] = g.apply(
        lambda gd: pd.Series(
            _roll_ratio(gd["in_zone"], gd["_pitch"], window),
            index=gd.index),
        include_groups=False,
    ).droplevel(0)
    pitches[f"p_chase_induced_{window}pa"] = g.apply(
        lambda gd: pd.Series(
            _roll_ratio(gd["_out_swing"], gd["out_zone"], window),
            index=gd.index),
        include_groups=False,
    ).droplevel(0)

    cols = [f"p_zone_rate_{window}pa", f"p_chase_induced_{window}pa"]
    snap = (
        pitches.groupby(["pitcher", "game_date"], as_index=False).tail(1)
        [["pitcher", "game_date"] + cols]
        .rename(columns={"pitcher": "pitcher_id"})
    )
    snap["pitcher_id"] = snap["pitcher_id"].astype("int64")
    return snap.sort_values(["game_date", "pitcher_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Platoon splits — season-to-date BA + OPS by opposing hand
# ---------------------------------------------------------------------------
# mlbStats event vocabulary for OBP/SLG. Confirmed against the actual
# event distribution in mlbStats.parquet.
WALK_EVENTS_ML = frozenset({"Walk", "Intent Walk"})
HBP_EVENTS_ML  = frozenset({"Hit By Pitch"})
SF_EVENTS_ML   = frozenset({"Sac Fly", "Sac Fly Double Play"})
# Total bases per hit event — used for SLG = TB / AB.
TB_MAP = {"Single": 1, "Double": 2, "Triple": 3, "Home Run": 4}


def _season_to_date_splits(
    ml: pd.DataFrame,
    entity_col: str,             # "batter_id" or "pitcher_id"
    split_col: str,              # "pitcher_hand" (batter's view) or "bat_side" (pitcher's view)
    out_prefix: str,             # "b" or "p"
    suffix_map: dict,            # {"L": "lhp", "R": "rhp"} or {"L": "lhb", "R": "rhb"}
    min_ab: int,
) -> pd.DataFrame:
    """Shared body for batter + pitcher platoon split computation.
    Cumulative within (entity, season, split-hand); cross-season state
    never leaks because callers merge by [entity, season]."""
    cols = [entity_col, "game_date", "event", split_col]
    sub = ml[cols].dropna(subset=[split_col]).copy()
    sub = sub[sub[split_col].isin(["L", "R"])]
    sub["game_date"] = pd.to_datetime(sub["game_date"])
    sub["season"] = sub["game_date"].dt.year.astype("int32")
    sub["ab"]  = sub["event"].isin(AB_EVENTS_ML).astype("int32")
    sub["h"]   = sub["event"].isin(HIT_EVENTS_ML).astype("int32")
    sub["bb"]  = sub["event"].isin(WALK_EVENTS_ML).astype("int32")
    sub["hbp"] = sub["event"].isin(HBP_EVENTS_ML).astype("int32")
    sub["sf"]  = sub["event"].isin(SF_EVENTS_ML).astype("int32")
    sub["tb"]  = sub["event"].map(TB_MAP).fillna(0).astype("int32")

    bg = sub.groupby(
        [entity_col, "season", split_col, "game_date"], as_index=False,
    ).agg(
        ab=("ab", "sum"), h=("h", "sum"),
        bb=("bb", "sum"), hbp=("hbp", "sum"),
        sf=("sf", "sum"), tb=("tb", "sum"),
    )
    bg = bg.sort_values(
        [entity_col, "season", split_col, "game_date"]
    ).reset_index(drop=True)

    g = bg.groupby([entity_col, "season", split_col], sort=False)
    for c in ("ab", "h", "bb", "hbp", "sf", "tb"):
        bg[f"{c}_cum"] = g[c].cumsum()

    safe_ab = bg["ab_cum"].clip(lower=1)
    obp_denom = bg["ab_cum"] + bg["bb_cum"] + bg["hbp_cum"] + bg["sf_cum"]
    safe_obp_denom = obp_denom.clip(lower=1)
    ba  = np.where(bg["ab_cum"] >= min_ab,
                    bg["h_cum"] / safe_ab, np.nan)
    obp = np.where(obp_denom   > 0,
                    (bg["h_cum"] + bg["bb_cum"] + bg["hbp_cum"]) / safe_obp_denom,
                    np.nan)
    slg = np.where(bg["ab_cum"] >= min_ab,
                    bg["tb_cum"] / safe_ab, np.nan)
    ops = obp + slg
    bg["ba"]  = ba
    bg["ops"] = np.where(bg["ab_cum"] >= min_ab, ops, np.nan)

    # Pivot: one row per (entity, season, game_date) × hand columns.
    ba_w  = bg.pivot_table(
        index=[entity_col, "season", "game_date"],
        columns=split_col, values="ba", aggfunc="last",
    ).reset_index()
    ops_w = bg.pivot_table(
        index=[entity_col, "season", "game_date"],
        columns=split_col, values="ops", aggfunc="last",
    ).reset_index()
    # Rename columns from {L,R} → out names. Pivot may emit only one
    # side if the data lacks the other; fill missing column with NaN.
    for side in ("L", "R"):
        if side not in ba_w.columns:
            ba_w[side] = np.nan
        if side not in ops_w.columns:
            ops_w[side] = np.nan
    ba_w = ba_w.rename(columns={
        "L": f"{out_prefix}_ba_vs_{suffix_map['L']}",
        "R": f"{out_prefix}_ba_vs_{suffix_map['R']}",
    })
    ops_w = ops_w.rename(columns={
        "L": f"{out_prefix}_ops_vs_{suffix_map['L']}",
        "R": f"{out_prefix}_ops_vs_{suffix_map['R']}",
    })

    out = ba_w.merge(
        ops_w, on=[entity_col, "season", "game_date"], how="outer",
    )
    # Forward-fill within (entity, season) so a date when the entity
    # didn't face that hand still carries the latest cumulative split.
    out = out.sort_values(
        [entity_col, "season", "game_date"]
    ).reset_index(drop=True)
    side_cols = [
        f"{out_prefix}_ba_vs_{suffix_map['L']}",
        f"{out_prefix}_ba_vs_{suffix_map['R']}",
        f"{out_prefix}_ops_vs_{suffix_map['L']}",
        f"{out_prefix}_ops_vs_{suffix_map['R']}",
    ]
    g2 = out.groupby([entity_col, "season"], sort=False)
    for c in side_cols:
        out[c] = g2[c].transform("ffill")

    out[entity_col] = out[entity_col].astype("int64")
    # Cast season to int64 so the merge_asof `by` key matches the
    # training script's `agg["season"] = agg["game_date"].dt.year.astype(int)`
    # (which is int64 on 64-bit platforms). int32 vs int64 mismatch would
    # silently break the merge on some pandas versions and explicitly
    # error on others.
    out["season"] = out["season"].astype("int64")
    return out[[entity_col, "season", "game_date"] + side_cols].sort_values(
        ["game_date", entity_col]
    ).reset_index(drop=True)


def compute_batter_platoon_splits(
    ml: pd.DataFrame, min_ab: int = 15,
) -> pd.DataFrame:
    """Per-(batter_id, season, game_date) season-to-date BA + OPS
    split by pitcher hand.

    Returns columns:
        batter_id, season, game_date,
        b_ba_vs_lhp, b_ba_vs_rhp, b_ops_vs_lhp, b_ops_vs_rhp

    Cells with < min_ab same-hand season-to-date ABs are NaN — the
    consuming bundle's imputer fills them with the training-window
    median (≈ league-average split). Callers merge_asof with
    by=["batter_id", "season"] and allow_exact_matches=False so
    today's game can't leak and cross-season state is gated.
    """
    return _season_to_date_splits(
        ml, entity_col="batter_id", split_col="pitcher_hand",
        out_prefix="b", suffix_map={"L": "lhp", "R": "rhp"},
        min_ab=min_ab,
    )


def compute_pitcher_platoon_splits(
    ml: pd.DataFrame, min_ab: int = 15,
) -> pd.DataFrame:
    """Per-(pitcher_id, season, game_date) season-to-date BA + OPS
    ALLOWED split by batter hand.

    Returns columns:
        pitcher_id, season, game_date,
        p_ba_vs_lhb, p_ba_vs_rhb, p_ops_vs_lhb, p_ops_vs_rhb

    Same semantics as compute_batter_platoon_splits — cells with
    < min_ab same-hand ABs allowed are NaN; callers merge by
    [pitcher_id, season].
    """
    return _season_to_date_splits(
        ml, entity_col="pitcher_id", split_col="bat_side",
        out_prefix="p", suffix_map={"L": "lhb", "R": "rhb"},
        min_ab=min_ab,
    )


STALE_DAYS_DEFAULT = 30


def compute_pitcher_days_since_last_start(
    ml: pd.DataFrame,
    slate_date,
    stale_threshold: int = STALE_DAYS_DEFAULT,
) -> pd.DataFrame:
    """Per-pitcher recency snapshot as of `slate_date`.

    Returns:
        DataFrame with columns
            pitcher_id           int64
            last_start_date      datetime64[ns]   (NaT if no prior start)
            days_since_last_start float          (NaN if no prior start)
            stale_status         category        {"FRESH", "STALE", "DL"}

    A "start" is a game where `pitcher_id == home_starter_id` or
    `== away_starter_id`. Only starts strictly before `slate_date` count
    (today's start would otherwise mask staleness).

    Buckets:
        DL    — no prior start in `ml` at all
        STALE — days_since_last_start > stale_threshold
        FRESH — days_since_last_start <= stale_threshold
    """
    slate_date = pd.to_datetime(slate_date)
    needed_cols = {"pitcher_id", "game_date",
                   "home_starter_id", "away_starter_id"}
    missing = needed_cols - set(ml.columns)
    if missing:
        raise KeyError(f"ml is missing required columns: {sorted(missing)}")

    sub = ml[list(needed_cols)].copy()
    sub["game_date"] = pd.to_datetime(sub["game_date"])
    sub = sub.loc[sub["game_date"] < slate_date]
    sub = sub.loc[
        (sub["pitcher_id"] == sub["home_starter_id"])
        | (sub["pitcher_id"] == sub["away_starter_id"])
    ]
    if sub.empty:
        return pd.DataFrame(columns=[
            "pitcher_id", "last_start_date",
            "days_since_last_start", "stale_status",
        ])

    last_start = (sub.groupby("pitcher_id", as_index=False)["game_date"]
                     .max()
                     .rename(columns={"game_date": "last_start_date"}))
    last_start["pitcher_id"] = last_start["pitcher_id"].astype("int64")
    last_start["days_since_last_start"] = (
        (slate_date - last_start["last_start_date"]).dt.days.astype("float64")
    )

    # FRESH if <= threshold, STALE if > threshold. (DL is applied later
    # by callers for pitchers absent from this table entirely.)
    last_start["stale_status"] = pd.Categorical(
        np.where(
            last_start["days_since_last_start"] > stale_threshold,
            "STALE", "FRESH",
        ),
        categories=["FRESH", "STALE", "DL"],
    )
    return last_start.reset_index(drop=True)


def pitcher_stale_status_map(
    ml: pd.DataFrame,
    pitcher_ids,
    slate_date,
    stale_threshold: int = STALE_DAYS_DEFAULT,
) -> dict[int, str]:
    """Convenience wrapper around compute_pitcher_days_since_last_start
    that returns a complete status dict for the given `pitcher_ids` —
    any id absent from the recency table is labelled "DL".

    Returns:
        {pitcher_id: "FRESH" | "STALE" | "DL"}
    """
    recency = compute_pitcher_days_since_last_start(
        ml, slate_date, stale_threshold=stale_threshold
    )
    known = (recency.set_index("pitcher_id")["stale_status"]
                    .astype(str).to_dict())
    return {int(pid): known.get(int(pid), "DL") for pid in pitcher_ids}


# Columns considered "stale-affected" pitcher features. Every column in
# statcast_pitcher_rolling.parquet whose value is a rolling PA-window
# statistic. Excludes ID/date columns.
PITCHER_SC_FEATURE_COLS: tuple[str, ...] = (
    "sc_fb_velo", "sc_whiff_rate", "sc_chase_rate", "sc_xwoba_against",
    "sc_fb_pct", "sc_breaking_pct", "sc_offspeed_pct",
    "sc_p_zone_rate", "sc_p_csw_rate", "sc_p_fstrike_rate",
    "sc_p_gb_rate", "sc_p_fb_rate", "sc_p_ld_rate",
    "sc_p_spin_avg", "sc_p_spin_ff", "sc_p_spin_sl",
    "sc_p_flareburner_rate", "sc_p_solid_rate", "sc_p_edge_rate",
    "sc_p_ch_velo", "sc_p_sl_velo", "sc_p_cu_velo",
    "sc_p_pull_rate", "sc_p_straight_rate", "sc_p_oppo_rate",
    "sc_p_weak_rate", "sc_p_topped_rate", "sc_p_under_rate",
    "sc_p_popup_rate",
)


def compute_league_pitcher_medians(
    pitcher_rolling: pd.DataFrame | str | Path,
    slate_date,
    window_days: int = 60,
    feature_cols: tuple[str, ...] = PITCHER_SC_FEATURE_COLS,
) -> dict[str, float]:
    """League median for every PA-window pitcher feature over the
    trailing `window_days` snapshots in statcast_pitcher_rolling.

    Returns:
        dict {feature_name: median_value}. Any feature missing from the
        input frame is omitted from the result (no KeyError on partial
        schemas).

    Used to neutralize STALE pitchers at inference time: a stale
    starter's PA-rolling features get replaced with league medians so
    the model treats the matchup like a generic neutral pitcher rather
    than a hot/cold ghost from months ago.
    """
    if isinstance(pitcher_rolling, (str, Path)):
        df = pd.read_parquet(pitcher_rolling)
    else:
        df = pitcher_rolling

    slate_date = pd.to_datetime(slate_date)
    cutoff = slate_date - pd.Timedelta(days=window_days)
    df = df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.loc[(df["game_date"] >= cutoff) & (df["game_date"] < slate_date)]

    present = [c for c in feature_cols if c in df.columns]
    if df.empty or not present:
        return {}
    return df[present].median(numeric_only=True).to_dict()


PXQ_LABELS = ("TGT", "OPP", "CAU", "AVD")


# ── RETIRED 2026-05 — latest_pitcher_l3_ba ───────────────────────────────
# Companion of the retired compute_pitcher_l3_ba (above). The PxQ pipeline
# now classifies via classify_pitcher_trajectory on the 25/50/100/150 PA
# xwOBA windows, so no surface needs the last-3-starts BA snapshot. Kept
# commented for the same legacy-bundle reason; restore as a live `def` if
# compute_pitcher_l3_ba is restored.
#
# def latest_pitcher_l3_ba(
#     ml: pd.DataFrame,
#     slate_date,
#     pitcher_ids=None,
# ) -> pd.DataFrame:
#     """One row per pitcher with the LATEST `p_l3_ba` snapshot strictly
#     before `slate_date`. Mirror of `latest_pitcher_xwoba` but for the
#     last-3-starts BA-allowed signal.
#     """
#     slate_date = pd.to_datetime(slate_date)
#     snap = compute_pitcher_l3_ba(ml)
#     snap = snap[snap["game_date"] < slate_date]
#     if pitcher_ids is not None:
#         ids = {int(p) for p in pitcher_ids}
#         snap = snap[snap["pitcher_id"].isin(ids)]
#     latest = (
#         snap.sort_values(["pitcher_id", "game_date"])
#             .groupby("pitcher_id", as_index=False)
#             .tail(1)
#     )
#     return latest[["pitcher_id", "p_l3_ba"]].reset_index(drop=True)


# ── Data-driven absolute PxQ thresholds ──────────────────────────────
# Cut points are the league quartiles of pitcher p_xwoba_100pa over all
# 2022–2026 starter appearances (see the distribution analysis): 25th
# .289, 50th .319, 75th .349. NOT slate-relative. p_xwoba_100pa sets the
# base tier; p_l3_ba (last-3-starts BA allowed) shifts it at most one
# tier when recent in-game results clearly diverge.
PXQ_XWOBA_TGT = 0.349   # 75th pctile — top 25% most hittable
PXQ_XWOBA_OPP = 0.319   # 50th (median)
PXQ_XWOBA_CAU = 0.289   # 25th
PXQ_L3_HOT    = 0.290   # 75th pctile p_l3_ba → upgrade one tier
PXQ_L3_COLD   = 0.203   # 25th pctile p_l3_ba → downgrade one tier

# One-tier shift maps. Most-exploitable → least is TGT > OPP > CAU > AVD.
_PXQ_TIER_UP   = {"AVD": "CAU", "CAU": "OPP", "OPP": "TGT", "TGT": "TGT"}
_PXQ_TIER_DOWN = {"TGT": "OPP", "OPP": "CAU", "CAU": "AVD", "AVD": "AVD"}


def classify_pitcher_exploitability(
    p_xwoba_100pa: float,
    p_l3_ba: float | None = None,
) -> str | None:
    """Single source of truth for pitcher PxQ classification —
    DATA-DRIVEN absolute thresholds (league quartiles, not
    slate-relative).

    BASE tier from p_xwoba_100pa (recent contact quality allowed):

        TGT  p_xwoba_100pa >= .349   (75th pctile — top 25% hittable)
        OPP  .319 <= p_xwoba_100pa < .349   (50th–75th)
        CAU  .289 <= p_xwoba_100pa < .319   (25th–50th)
        AVD  p_xwoba_100pa < .289    (bottom 25% — most dominant)

    L3 OVERRIDE — p_l3_ba (last-3-starts BA allowed) shifts the base by
    AT MOST ONE tier when recent results diverge from contact quality:

        p_l3_ba >= .290 (75th pctile, "getting shelled")  → upgrade one
            AVD → CAU → OPP → TGT  (TGT stays TGT)
        p_l3_ba <= .203 (25th pctile, "dominant lately")  → downgrade one
            TGT → OPP → CAU → AVD  (AVD stays AVD)
        otherwise → no shift

    Returns "TGT"/"OPP"/"CAU"/"AVD", or None when p_xwoba_100pa is NaN
    (primary axis missing → unknown; debut / no-history pitchers are
    caught upstream by the STALE / DL overlay).

    Missing p_l3_ba (None / NaN) → no override; the base tier stands.

    Worked example (Gausman): p_xwoba_100pa .296 → base CAU
    (.289 ≤ .296 < .319); p_l3_ba .290 ≥ .290 → upgrade one tier →
    OPP.
    """
    if pd.isna(p_xwoba_100pa):
        return None
    x = float(p_xwoba_100pa)
    if x >= PXQ_XWOBA_TGT:
        base = "TGT"
    elif x >= PXQ_XWOBA_OPP:
        base = "OPP"
    elif x >= PXQ_XWOBA_CAU:
        base = "CAU"
    else:
        base = "AVD"

    if p_l3_ba is None or pd.isna(p_l3_ba):
        return base
    l3 = float(p_l3_ba)
    if l3 >= PXQ_L3_HOT:
        return _PXQ_TIER_UP[base]
    if l3 <= PXQ_L3_COLD:
        return _PXQ_TIER_DOWN[base]
    return base


# ── Trajectory-based PxQ classifier ──────────────────────────────────
# Tolerance for "approximately equal" between adjacent PA windows.
TRAJECTORY_TOL = 0.015

# Pattern → arrow glyph for the PxQ display label (dashboard + landscape).
# NEUTRAL (and any unknown pattern) renders the bare tier with no arrow.
TRAJECTORY_ARROW = {
    "COLLAPSING":        "↘",
    "CONSISTENTLY_BAD":  "=",
    "SURGING":           "↗",
    "ONE_GOOD_GAME":     "←",
    "ONE_BAD_GAME":      "→",
    "IMPROVING":         "↗",
    "COOLING":           "↗",
    "CONSISTENTLY_GOOD": "=",
    "NEUTRAL":           "",
}


def classify_pitcher_trajectory(
    p_xwoba_25pa: float,
    p_xwoba_50pa: float,
    p_xwoba_100pa: float,
    p_xwoba_150pa: float,
) -> tuple[str | None, str | None]:
    """Classify a pitcher's hittability TRAJECTORY across the 25/50/100/150
    PA xwOBA-allowed windows into a (tier, pattern) pair.

    Higher xwOBA allowed = more hittable = better for a hit pick. The
    short windows (25/50) are the recent stretch; the long windows
    (100/150) are the baseline. Patterns are evaluated in the order
    below — FIRST match wins (the conditions are not mutually exclusive).
    `tol` (= TRAJECTORY_TOL = .015) is the "approximately equal" band.

    Tier ∈ {TGT, OPP, CAU, AVD} mirrors classify_pitcher_exploitability's
    most-exploitable→least scale. Returns (None, None) only when
    p_xwoba_100pa is NaN (no usable baseline; debut / no-history pitchers
    are caught upstream by the STALE / DL overlay).

        COLLAPSING        25 > 50+tol AND 50 > 100+tol            → TGT
        SURGING           25 > 50+tol AND 25 > 100+tol AND 100>=150 → TGT
        CONSISTENTLY_BAD  25,50,100 all >= .320                   → TGT
        ONE_BAD_GAME      25 > 50+.040 AND 50<.310 AND 100<.310   → CAU
        ONE_GOOD_GAME     25 < 50-.040 AND 50>=.310 AND 100>=.310 → OPP
        IMPROVING         25 < 50-tol AND 50 < 100-tol            → CAU
        COOLING           25 < 50-tol AND 25 < 100-tol AND 100<=150 → AVD
        CONSISTENTLY_GOOD 25,50,100 all < .290                    → AVD
        NEUTRAL           (none above) → absolute tier on p_xwoba_100pa:
                          >=.349 TGT, >=.319 OPP, >=.289 CAU, <.289 AVD
    """
    def _f(v):
        return float("nan") if v is None or pd.isna(v) else float(v)

    p25, p50, p100, p150 = (
        _f(p_xwoba_25pa), _f(p_xwoba_50pa),
        _f(p_xwoba_100pa), _f(p_xwoba_150pa),
    )
    tol = TRAJECTORY_TOL

    # COLLAPSING — getting worse at every time scale.
    if p25 > p50 + tol and p50 > p100 + tol:
        return "TGT", "COLLAPSING"
    # SURGING — recent stretch up AND medium term also elevated.
    if p25 > p50 + tol and p25 > p100 + tol and p100 >= p150:
        return "TGT", "SURGING"
    # CONSISTENTLY_BAD — hittable at every window.
    if p25 >= 0.320 and p50 >= 0.320 and p100 >= 0.320:
        return "TGT", "CONSISTENTLY_BAD"
    # ONE_BAD_GAME — last start ugly but normally solid.
    if p25 > p50 + 0.040 and p50 < 0.310 and p100 < 0.310:
        return "CAU", "ONE_BAD_GAME"
    # ONE_GOOD_GAME — one gem but still hittable overall.
    if p25 < p50 - 0.040 and p50 >= 0.310 and p100 >= 0.310:
        return "OPP", "ONE_GOOD_GAME"
    # IMPROVING — getting better at every time scale.
    if p25 < p50 - tol and p50 < p100 - tol:
        return "CAU", "IMPROVING"
    # COOLING — locking in recently AND medium term also good.
    if p25 < p50 - tol and p25 < p100 - tol and p100 <= p150:
        return "AVD", "COOLING"
    # CONSISTENTLY_GOOD — dominant at every window.
    if p25 < 0.290 and p50 < 0.290 and p100 < 0.290:
        return "AVD", "CONSISTENTLY_GOOD"

    # NEUTRAL — fall back to the absolute p_xwoba_100pa tier.
    if pd.isna(p100):
        return None, None
    if p100 >= PXQ_XWOBA_TGT:
        return "TGT", "NEUTRAL"
    if p100 >= PXQ_XWOBA_OPP:
        return "OPP", "NEUTRAL"
    if p100 >= PXQ_XWOBA_CAU:
        return "CAU", "NEUTRAL"
    return "AVD", "NEUTRAL"


def pxq_trajectory_label(tier: str | None, pattern: str | None) -> str | None:
    """Display label combining the tier with the trajectory arrow, e.g.
    'TGT ↘'. NEUTRAL / unknown patterns show the bare tier. STALE / DL
    overlays (passed as `tier` with pattern=None) also show bare. Returns
    None when tier is None (no classification)."""
    if tier is None:
        return None
    arrow = TRAJECTORY_ARROW.get(pattern, "")
    return f"{tier} {arrow}" if arrow else tier


def compute_slate_pxq(
    pit_xwoba: pd.DataFrame,
    slate_pitcher_ids,
    stale_status_map: dict,
) -> tuple[dict, dict, dict]:
    """Compute per-pitcher PxQ tier + trajectory pattern + slate means.

    Single entry point for all consumers (landscape 2D/3D, dashboard,
    picks_enrichment). They pass identical inputs (cohort from
    resolve_slate_cohort, same stale_status_map), so all get
    byte-identical tags / patterns / means.

    Args:
        pit_xwoba: output of latest_pitcher_xwoba(windows=(25,50,100,150))
            — one row per pitcher_id with p_xwoba_25pa / 50pa / 100pa /
            150pa columns.
        slate_pitcher_ids: the canonical slate cohort (typically
            resolve_slate_cohort(slate_date)). Slate means are computed
            over this cohort restricted to FRESH pitchers; EVERY id in
            the cohort still gets a tag + pattern.
        stale_status_map: {pitcher_id: "FRESH" | "STALE" | "DL"}.

    Returns:
        (tags, patterns, means) where
            tags     = {pid: "TGT"|"OPP"|"CAU"|"AVD"|None} — bare tier
                       (drives PxQ tint / filters / gating).
            patterns = {pid: "COLLAPSING"|...|"NEUTRAL"|None} — trajectory
                       pattern; pair with TRAJECTORY_ARROW / pxq_trajectory_label
                       for the display arrow.
            means    = {"m100", "m150", "n_fresh", "n_cohort"}.

    Classification is the trajectory across the four PA windows (see
    classify_pitcher_trajectory) — ABSOLUTE, not slate-relative; the
    slate means are informational only (reference crosshairs / planes
    on the landscape, logged by the dashboard).
    """
    slate_ids = {int(p) for p in slate_pitcher_ids}
    df = pit_xwoba[pit_xwoba["pitcher_id"].isin(slate_ids)].copy()
    fresh_ids = {int(pid) for pid, st in stale_status_map.items()
                 if st == "FRESH"}
    fresh = df[df["pitcher_id"].isin(fresh_ids)]
    # Informational slate averages (FRESH cohort, full cohort fallback).
    pop = fresh if not fresh.empty else df
    m100 = float(pop["p_xwoba_100pa"].mean()) if not pop.empty else float("nan")
    m150 = float(pop["p_xwoba_150pa"].mean()) if not pop.empty else float("nan")

    by_pid = df.set_index("pitcher_id")
    tags: dict[int, str | None] = {}
    patterns: dict[int, str | None] = {}
    for pid in slate_ids:
        if pid in by_pid.index:
            row = by_pid.loc[pid]
            tier, pattern = classify_pitcher_trajectory(
                row.get("p_xwoba_25pa"),
                row.get("p_xwoba_50pa"),
                row.get("p_xwoba_100pa"),
                row.get("p_xwoba_150pa"),
            )
            tags[pid] = tier
            patterns[pid] = pattern
        else:
            tags[pid] = None
            patterns[pid] = None
    means = {
        "m100": m100, "m150": m150,
        "n_fresh": int(len(fresh)),
        "n_cohort": int(len(df)),
    }
    return tags, patterns, means


def resolve_slate_cohort(
    slate_date,
    data_dir: Path | str = None,
) -> set[int]:
    """Canonical 'who's pitching today' source for PxQ.

    Both landscape and dashboard call this function so they see the
    same cohort. Returns the union of distinct pitcher_ids from BOTH
    `mlbStats_predict.parquet` and `mlbStats_predict_expected.parquet`
    that have rows for `slate_date`.

    Why the union: the real-lineup predict frame can be filtered down
    to just unstarted games by a late-evening `--predict-only` run,
    leaving only a handful of starters in it. The `_expected` frame
    is built from synthesized lineups and always covers the full
    slate. Union of the two guarantees full-slate coverage regardless
    of which file has the more recent build.

    Returns:
        set[int] of pitcher_ids on the slate. Empty if neither file
        is available or neither has rows for slate_date.
    """
    from pathlib import Path as _Path
    if data_dir is None:
        data_dir = _Path(__file__).resolve().parent.parent / "data"
    data_dir = _Path(data_dir)
    slate_date = pd.to_datetime(slate_date).normalize()

    cohort: set[int] = set()
    for fname in ("mlbStats_predict.parquet",
                  "mlbStats_predict_expected.parquet"):
        path = data_dir / fname
        if not path.exists():
            continue
        try:
            df = pd.read_parquet(path, columns=["pitcher_id", "game_date"])
        except Exception:
            continue
        df["game_date"] = pd.to_datetime(df["game_date"]).dt.normalize()
        sub = df[df["game_date"] == slate_date]
        cohort.update(
            int(p) for p in pd.to_numeric(sub["pitcher_id"], errors="coerce")
                              .dropna().unique()
        )
    return cohort


def _detect_pitcher_feature_cols(feature_cols) -> list[str]:
    """From a model `feature_cols` list, return only the pitcher-side
    columns — those that start with `p_`, `sc_p_`, `opp_p_`, or are
    in PITCHER_SC_FEATURE_COLS. Interactions like `p_*_x_same_hand` /
    `p_*_x_park` are kept because their pitcher input is stale.
    """
    pitcher_prefixes = ("p_", "sc_p_", "opp_p_")
    sc_set = set(PITCHER_SC_FEATURE_COLS)
    return [
        c for c in feature_cols
        if c.startswith(pitcher_prefixes) or c in sc_set
    ]


def impute_stale_pitcher_features(
    df: pd.DataFrame,
    *,
    pitcher_id_col: str,
    stale_pitcher_ids,
    feature_cols,
    slate_date,
    median_source: pd.DataFrame | None = None,
    median_date_col: str = "game_date",
    median_window_days: int = 60,
) -> tuple[pd.DataFrame, dict]:
    """Replace pitcher-side feature values for STALE / DL pitchers
    with league medians.

    Args:
        df: model-input frame (one row per batter-game), modified via
            copy and returned.
        pitcher_id_col: column in `df` identifying the opposing starter
            (typically "starter_id" or "pitcher_id").
        stale_pitcher_ids: iterable of pitcher_ids whose rows should
            be neutralized.
        feature_cols: model `feature_cols` list — pitcher-side columns
            are auto-detected from it by prefix (p_, sc_p_, opp_p_).
        slate_date: today's date, used as the right boundary of the
            median window.
        median_source: a pitcher rolling DataFrame to take medians
            from (latest `median_window_days` of rows). If None, the
            medians are computed from `df` itself, using rows whose
            pitcher is NOT in stale_pitcher_ids.
        median_date_col: date column in `median_source` (default
            "game_date"). Ignored when `median_source` is None.
        median_window_days: trailing window for median computation.

    Returns:
        (df_copy, stats) where stats = {
            "n_stale_pitchers": int,
            "n_rows_imputed":   int,
            "cols_imputed":     list[str],
        }
    """
    stale_set = {int(p) for p in stale_pitcher_ids}
    pit_cols = _detect_pitcher_feature_cols(feature_cols)
    out = df.copy()
    if not stale_set or not pit_cols:
        return out, {
            "n_stale_pitchers": len(stale_set),
            "n_rows_imputed": 0,
            "cols_imputed": [],
        }

    # League medians
    if median_source is not None and not median_source.empty:
        src = median_source.copy()
        src[median_date_col] = pd.to_datetime(src[median_date_col])
        cutoff = pd.to_datetime(slate_date) - pd.Timedelta(days=median_window_days)
        src = src.loc[
            (src[median_date_col] >= cutoff)
            & (src[median_date_col] < pd.to_datetime(slate_date))
        ]
        present = [c for c in pit_cols if c in src.columns]
        medians = src[present].median(numeric_only=True).to_dict() if present else {}
    else:
        non_stale = out.loc[~out[pitcher_id_col].isin(stale_set)]
        present = [c for c in pit_cols if c in non_stale.columns]
        medians = (non_stale[present].median(numeric_only=True).to_dict()
                   if present else {})

    if not medians:
        return out, {
            "n_stale_pitchers": len(stale_set),
            "n_rows_imputed": 0,
            "cols_imputed": [],
        }

    mask = out[pitcher_id_col].isin(stale_set)
    n_rows = int(mask.sum())
    for col, val in medians.items():
        out.loc[mask, col] = val
    return out, {
        "n_stale_pitchers": len(stale_set),
        "n_rows_imputed": n_rows,
        "cols_imputed": sorted(medians.keys()),
    }


def apply_stale_pitcher_imputation(
    slate_df: pd.DataFrame,
    target_date,
    feature_cols,
    ml_path,
    *,
    pitcher_id_col: str = "starter_id",
    pitcher_rolling_path = None,
    stale_threshold: int = STALE_DAYS_DEFAULT,
    median_window_days: int = 60,
) -> tuple[pd.DataFrame, dict]:
    """One-call entry point for prediction scripts.

    Identifies STALE (> `stale_threshold` days since last start) and
    DL (no prior start in `ml_path` at all) starters on the slate, then
    overwrites their pitcher-side feature columns with league medians
    so the model treats those matchups as neutral rather than reading
    months-old PA-window data.

    Args:
        slate_df: model-input frame (one row per batter-game).
        target_date: today's date.
        feature_cols: the model's feature_cols list (pitcher columns
            auto-detected via _detect_pitcher_feature_cols).
        ml_path: path to mlbStats.parquet for recency computation.
        pitcher_id_col: opposing-starter column in slate_df.
        pitcher_rolling_path: optional path to
            statcast_pitcher_rolling.parquet. When given, medians come
            from the 60-day window of that frame (true league medians).
            When None, medians fall back to the slate's own non-stale
            pitchers.
        stale_threshold: days for the STALE bucket (default 30).
        median_window_days: trailing window for median computation.

    Returns:
        (df, stats) — see impute_stale_pitcher_features.
    """
    pitcher_ids = pd.to_numeric(
        slate_df[pitcher_id_col], errors="coerce"
    ).dropna().astype("int64").unique().tolist()

    ml_recency = pd.read_parquet(
        ml_path,
        columns=["pitcher_id", "game_date",
                 "home_starter_id", "away_starter_id"],
    )
    status_map = pitcher_stale_status_map(
        ml_recency, pitcher_ids, target_date,
        stale_threshold=stale_threshold,
    )
    stale_ids = {pid for pid, st in status_map.items() if st in ("STALE", "DL")}

    median_source = None
    if pitcher_rolling_path is not None:
        median_source = pd.read_parquet(pitcher_rolling_path)

    return impute_stale_pitcher_features(
        slate_df,
        pitcher_id_col=pitcher_id_col,
        stale_pitcher_ids=stale_ids,
        feature_cols=feature_cols,
        slate_date=target_date,
        median_source=median_source,
        median_window_days=median_window_days,
    )


def compute_lineup_protection(
    slate: pd.DataFrame,
    batter_ytd: pd.DataFrame,
) -> pd.DataFrame:
    """Per-(game_id, batter_id) lineup protection features.

    Parameters
    ----------
    slate : DataFrame with columns [game_id, game_date, batter_id, lineup].
        `lineup` is the batter's 1..9 batting-order slot for that game.
    batter_ytd : DataFrame with columns [batter_id, game_date, avgYTD,
        opsYTD]. The TIME SERIES (one row per batter per game-date) is
        expected — the function does a backward asof merge on game_date
        per protection / before batter so the YTD never leaks the
        current game.

    Returns
    -------
    DataFrame with columns [game_id, batter_id, protection_ba,
        protection_ops, surrounding_ba]. NaN where the on-deck or
        flanking slot didn't have a YTD entry strictly before the game.
    Caller multiplies `protection_ba * b_walk_rate_50pa` to get the
    pitched-around interaction feature.

    RETIRED (clean lineup ablation): the lineup-derived features this
    produces — protection_ba / protection_ops / surrounding_ba (and the
    caller's b_walk_rate_50pa_x_protection_ba interaction) — were removed
    from all 3 active models (LGBM-OPT, Phase 3 opt, Rebuild v2). The
    function is kept importable so the legacy scripts that still `import`
    it don't break at module load, but it is no longer called by any
    active trainer or inference path. The implementation below is kept
    for reference but is unreachable: calling the function raises.
    """
    raise RuntimeError(
        "compute_lineup_protection is RETIRED (clean lineup ablation): "
        "lineup-derived features were removed from all active models. "
        "The original implementation is preserved below for reference."
    )
    # --- ORIGINAL IMPLEMENTATION (retired; kept for reference) ----------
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
        # merge_asof needs the `on` column monotonically increasing on
        # both sides — globally on the left, and within each `by` group
        # on the right. Pandas' internal check trips on the right-side
        # rename if the original sort isn't re-asserted, so we sort both
        # frames explicitly here even though `ytd` was already sorted at
        # the top of compute_lineup_protection.
        sub = sub.sort_values(["game_date", key_col]).reset_index(drop=True)
        # Sort the right side by game_date ALONE. pandas merge_asof
        # checks the `on` column for global monotonicity before
        # grouping by `by` — sorting [batter_id, game_date] satisfies
        # within-group monotonicity but not the global check. Sorting
        # by game_date alone is stable (rows with equal dates keep
        # their relative order), so per-batter chronology is preserved
        # AND the global check passes.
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


def load_h2h_career(
    slate_date: pd.Timestamp, mlbstats_parquet: Path
) -> pd.DataFrame:
    """Career H2H (batter × pitcher) PA aggregates from mlbStats.parquet,
    summed over every PA strictly before `slate_date`.

    Returns one row per (batter_id, pitcher_id) pair that has ≥1 historical
    PA, with columns [batter_id, pitcher_id, h2h_abs, h2h_hits, h2h_ks].
    The strict `<` cutoff prevents today's PAs from leaking into their own
    career number — both the bts_dashboard Picks view and the H2H Context
    view rely on this guarantee.
    """
    if not mlbstats_parquet.exists():
        raise FileNotFoundError(f"Historical PA file not found: {mlbstats_parquet}")
    hist = pd.read_parquet(
        mlbstats_parquet,
        columns=["game_date", "batter_id", "pitcher_id", "event"],
    )
    hist["game_date"] = pd.to_datetime(hist["game_date"])
    hist = hist[hist["game_date"] < slate_date].copy()
    hist["is_ab"] = hist["event"].isin(AB_EVENTS_ML)
    hist["is_hit"] = hist["event"].isin(HIT_EVENTS_ML)
    hist["is_k"] = hist["event"].isin(K_EVENTS_ML)
    return (
        hist.groupby(["batter_id", "pitcher_id"])
        .agg(h2h_abs=("is_ab", "sum"),
             h2h_hits=("is_hit", "sum"),
             h2h_ks=("is_k", "sum"))
        .reset_index()
    )
