#!/usr/bin/env python3
"""
pitcher_landscape.py — today's opposing starters, recent vs baseline xwOBA.

PA-based xwOBA landscape that mirrors the production model's feature pipeline.
For each probable starter today, plot:

    X-axis = p_xwoba_100pa  (recent form, last 100 PAs faced)
    Y-axis = p_xwoba_150pa  (baseline, last 150 PAs faced — visual context only)

PxQ tier (dot color) is NOT slate-relative and is NOT computed here. Every
dot — on BOTH the 2D and 3D plots — gets its tier from the SINGLE shared
classifier feature_helpers.classify_pitcher_exploitability, via one
compute_slate_pxq() call in main() that stamps today["pxq"]. The thresholds
are league quartiles of p_xwoba_100pa with a one-tier p_l3_ba override:

    TGT  p_xwoba_100pa >= .349                 (top 25% hittable)
    OPP  .319 <= p_xwoba_100pa < .349          (50th–75th)
    CAU  .289 <= p_xwoba_100pa < .319          (25th–50th)
    AVD  p_xwoba_100pa < .289                  (bottom 25% dominant)
    + p_l3_ba >= .290 → upgrade one tier; <= .203 → downgrade one tier.

The 2D scatter draws dashed VERTICAL lines at the absolute x-thresholds
(.289 / .319 / .349), not at slate averages. Dot color is the source of
truth (it also reflects the p_l3_ba override, which this 2D plane can't
position). Dot size scales with p_xwoba_100pa magnitude.

xwOBA snapshots come from statcast_raw.parquet via
feature_helpers.latest_pitcher_xwoba — same math the production / rebuild
models use. The legacy statcast_pitcher_rolling.parquet pipeline is not read.

Bullpen / debut / spot-start filter is preserved by importing
load_pitcher_workload_lookup + bullpen_signal from predict_hits_legacy
(the renamed shim — the active predict_hits.py is the lean PA-feature one).

Output: data/statcast_trends.html (same path the daily workflow expects).

Usage:
    python py/pitcher_landscape.py
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsapi

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "statcast_trends.html"            # 2D — primary daily scan
OUT_3D = DATA / "pitcher_landscape_3d.html"    # 3D — interactive exploration tool

import subprocess

def open_in_default_browser(path: Path) -> None:
    # macOS `open` routes the HTML to the SYSTEM DEFAULT browser (e.g.
    # Safari) and reuses an already-open window/tab for the file, rather
    # than forcing Chrome (whatever is registered for .html) like the old
    # AppleScript reload-or-open did.
    subprocess.call(["open", str(path.resolve())])


sys.path.insert(0, str(ROOT / "py"))
from expected_lineups import lookup_pitcher_hand
from feature_helpers import (
    latest_pitcher_xwoba,
    pitcher_stale_status_map,
    compute_slate_pxq,
    resolve_slate_cohort,
    TRAJECTORY_ARROW,
    PXQ_XWOBA_CAU,   # .289 — AVD | CAU boundary (25th pctile)
    PXQ_XWOBA_OPP,   # .319 — CAU | OPP boundary (50th pctile)
    PXQ_XWOBA_TGT,   # .349 — OPP | TGT boundary (75th pctile)
)

# Short codes ("TGT"/"OPP"/"CAU"/"AVD") are used directly throughout
# the landscape (table rows, hover text, plot annotations). They're
# what classify_pitcher_exploitability returns. There is no local
# classification logic anywhere in this file.
# Legacy compat shim: workload-based bullpen / debut exclusion. The active
# predict_hits.py is the lean PA-feature version which doesn't carry these
# helpers anymore.
from predict_hits_legacy import load_pitcher_workload_lookup, bullpen_signal


# Full team name → 3-letter abbreviation. Mirrors bts_dashboard.TEAM_ABBREV.
# Used to render the dot label as "QUADRANT — Pitcher (TEAM) vs OPP" so the
# landscape visually surfaces which lineup benefits from each exploitable
# pitcher.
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


def _team_abbr(name: str | None) -> str:
    if not isinstance(name, str):
        return ""
    return TEAM_ABBREV.get(name, name[:3].upper())


# Quadrant tint colors keyed by the short codes that
# classify_pitcher_exploitability returns. Same colour scheme as the
# dashboard's PxQ column so the two surfaces look identical.
PXQ_TINT = {
    "TGT": "rgba(220,50,50,0.18)",      # red wash    — hittable
    "OPP": "rgba(255,140,0,0.18)",      # orange wash — one good game / rough stretch
    "CAU": "rgba(240,200,40,0.18)",     # yellow wash — improving / one bad game
    "AVD": "rgba(70,80,170,0.18)",      # blue wash   — dominant
}
# Solid marker colours for the scatter plots, keyed by tier. Per the
# trajectory-classifier spec: TGT=red, OPP=orange, CAU=yellow, AVD=blue.
PXQ_MARKER = {
    "TGT": "rgb(220,50,50)",     # red
    "OPP": "rgb(255,140,0)",     # orange
    "CAU": "rgb(240,200,40)",    # yellow
    "AVD": "rgb(70,80,170)",     # blue
}
COLOR_REF_LINE   = "rgba(120,120,120,0.65)"


# ---------------------------------------------------------------------------
# MLB API: probable starters
# ---------------------------------------------------------------------------
def fetch_today_probables(target_date: str) -> list[dict]:
    """One record per game with both probable starters. Probable pitchers
    post earlier than batter lineups, so this is reliable in the morning.
    """
    r = statsapi.get(
        "schedule",
        {"sportId": 1, "date": target_date, "hydrate": "probablePitcher"},
    )
    out = []
    for d in r.get("dates", []):
        for g in d.get("games", []):
            home = g["teams"]["home"]
            away = g["teams"]["away"]
            home_p = home.get("probablePitcher") or {}
            away_p = away.get("probablePitcher") or {}
            out.append({
                "game_id":   g["gamePk"],
                "home_team": home["team"]["name"],
                "away_team": away["team"]["name"],
                "home_pid":  home_p.get("id"),
                "home_name": home_p.get("fullName"),
                "away_pid":  away_p.get("id"),
                "away_name": away_p.get("fullName"),
            })
    return out


def starters_frame(games: list[dict]) -> pd.DataFrame:
    rows = []
    for g in games:
        if g["home_pid"] is not None:
            rows.append({"pitcher_id": int(g["home_pid"]),
                         "pitcher_name": g["home_name"],
                         "team": g["home_team"], "opponent": g["away_team"]})
        if g["away_pid"] is not None:
            rows.append({"pitcher_id": int(g["away_pid"]),
                         "pitcher_name": g["away_name"],
                         "team": g["away_team"], "opponent": g["home_team"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Quadrant assignment
# ---------------------------------------------------------------------------
def quadrant_tint(short_code: str) -> str:
    """short_code ∈ {"TGT", "OPP", "CAU", "AVD"} — what
    classify_pitcher_exploitability returns. White wash on anything
    else (e.g. None when xwOBA data is missing)."""
    return PXQ_TINT.get(short_code, "rgba(255,255,255,0)")


# ---------------------------------------------------------------------------
# Scatter
# ---------------------------------------------------------------------------
def build_scatter(today: pd.DataFrame, lg_recent: float, lg_baseline: float,
                  target_date: str) -> go.Figure:
    fig = go.Figure()

    # Partition: FRESH pitchers get the diverging Δ scale; STALE / DL
    # get a grey overlay drawn on top with an explicit warning label.
    fresh = today[today.get("stale_status", "FRESH") == "FRESH"]
    stale = today[today.get("stale_status", "FRESH").isin(["STALE", "DL"])]

    x = fresh["p_xwoba_100pa"]
    y = fresh["p_xwoba_150pa"]
    delta = fresh["delta"]

    # Axis bounds span the full slate including stale (so they stay
    # visible), but the crosshair reference uses FRESH-only averages
    # which were already computed by the caller.
    x_all = today["p_xwoba_100pa"]
    y_all = today["p_xwoba_150pa"]
    x_pad = max((x_all.max() - x_all.min()) * 0.18, 0.005)
    y_pad = max((y_all.max() - y_all.min()) * 0.18, 0.005)
    x_lo = min(x_all.min(), lg_recent) - x_pad
    x_hi = max(x_all.max(), lg_recent) + x_pad
    y_lo = min(y_all.min(), lg_baseline) - y_pad
    y_hi = max(y_all.max(), lg_baseline) + y_pad

    # ABSOLUTE PxQ thresholds on the x-axis (p_xwoba_100pa). The dashed
    # lines are the league-quartile cut points imported straight from
    # feature_helpers (PXQ_XWOBA_CAU/OPP/TGT = .289/.319/.349) — NOT the
    # slate average. Dot COLOR is the source of truth (it also factors in
    # p_l3_ba, which this 2D plane can't show); the lines mark the
    # recent-contact-quality tier boundaries.
    _t = lambda v: f"{v:.3f}".lstrip("0")   # .289 / .319 / .349
    for xthr in (PXQ_XWOBA_CAU, PXQ_XWOBA_OPP, PXQ_XWOBA_TGT):
        if x_lo <= xthr <= x_hi:
            fig.add_shape(type="line", x0=xthr, x1=xthr, y0=y_lo, y1=y_hi,
                          line=dict(color=COLOR_REF_LINE, width=1.2, dash="dash"),
                          layer="below")
            fig.add_annotation(x=xthr, y=y_hi, yshift=4, text=_t(xthr),
                               showarrow=False, xanchor="center", yanchor="bottom",
                               font=dict(size=9, color="rgb(90,90,90)"),
                               bgcolor="rgba(255,255,255,0.85)")

    # Tier-band caption — the four absolute bands on p_xwoba_100pa, plus
    # the L3 override note (a dot can move ±1 tier vs its x-band).
    fig.add_annotation(
        xref="paper", yref="paper", x=0.0, y=-0.14,
        text=(f"<b>AVD</b> &lt;{_t(PXQ_XWOBA_CAU)} · "
              f"<b>CAU</b> {_t(PXQ_XWOBA_CAU)}–{_t(PXQ_XWOBA_OPP)} · "
              f"<b>OPP</b> {_t(PXQ_XWOBA_OPP)}–{_t(PXQ_XWOBA_TGT)} · "
              f"<b>TGT</b> ≥{_t(PXQ_XWOBA_TGT)}"),
        showarrow=False, xanchor="left", yanchor="top",
        font=dict(size=11, color="rgb(70,70,70)"))
    fig.add_annotation(
        xref="paper", yref="paper", x=1.0, y=-0.14,
        text="dot label = trajectory arrow (25/50/100/150 PA xwOBA); "
             "hover for pattern name; x-bands are the NEUTRAL fallback tiers",
        showarrow=False, xanchor="right", yanchor="top",
        font=dict(size=10, color="rgb(120,120,120)"))

    # Marker size scales with p_xwoba_100pa magnitude across the full
    # slate so fresh + stale share a sizing reference.
    if len(today) > 0 and x_all.max() > x_all.min():
        size_norm = (today["p_xwoba_100pa"] - x_all.min()) / (x_all.max() - x_all.min())
    else:
        size_norm = pd.Series([0.5] * len(today), index=today.index)
    today_sizes = size_norm * 22 + 12
    fresh_sizes = today_sizes.loc[fresh.index]
    stale_sizes = today_sizes.loc[stale.index]

    # Symmetric color range so the diverging scale is centered at 0.
    if len(delta) > 0:
        max_abs = max(abs(delta.min()), abs(delta.max()), 0.001)
    else:
        max_abs = 0.05

    # Dot color is driven by the shared classifier output, not by a
    # diverging Δ colorscale — the user's spec: 2D dot color = the
    # exact short code that classify_pitcher_exploitability returns
    # for that pitcher against the slate averages.
    fresh_colors = fresh["pxq"].map(PXQ_MARKER).fillna("rgb(180,180,180)")
    fig.add_trace(go.Scatter(
        x=x, y=y,
        mode="markers+text",
        marker=dict(
            size=fresh_sizes,
            color=list(fresh_colors),
            line=dict(color="rgba(0,0,0,0.4)", width=1.0),
        ),
        text=fresh["display_label"],
        textposition="top center",
        textfont=dict(size=10, color="rgb(50,50,50)"),
        customdata=list(zip(
            fresh["pitcher_name"], fresh["team_abbr"], fresh["opp_abbr"],
            fresh["p_xwoba_100pa"], fresh["p_xwoba_150pa"], fresh["delta"],
            fresh["pxq"], fresh["pattern"].fillna("—"),
        )),
        hovertemplate=(
            "<b>%{customdata[0]}</b> (%{customdata[1]}) vs %{customdata[2]}<br>"
            "Recent 100 PA xwOBA: %{customdata[3]:.3f}<br>"
            "Baseline 150 PA xwOBA: %{customdata[4]:.3f}<br>"
            "Δ (recent − baseline): %{customdata[5]:+.3f}<br>"
            "<b>PxQ: %{customdata[6]}</b><br>"
            "Trajectory: %{customdata[7]}"
            "<extra></extra>"
        ),
        showlegend=False,
    ))

    # STALE / DL overlay — grey dots with a clear warning label so
    # the user sees the pitcher but knows their position on the
    # landscape is based on outdated data.
    if not stale.empty:
        stale_labels = stale.apply(
            lambda r: f"{r['display_label']} [{r['stale_status']}]", axis=1,
        )
        fig.add_trace(go.Scatter(
            x=stale["p_xwoba_100pa"], y=stale["p_xwoba_150pa"],
            mode="markers+text",
            marker=dict(
                size=stale_sizes,
                color="rgb(160,160,160)",
                line=dict(color="rgb(40,40,40)", width=2.0),
                symbol="x-thin",
            ),
            text=stale_labels,
            textposition="top center",
            textfont=dict(size=10, color="rgb(80,80,80)"),
            customdata=list(zip(
                stale["pitcher_name"], stale["team_abbr"], stale["opp_abbr"],
                stale["stale_status"],
            )),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]}) vs %{customdata[2]}<br>"
                "<b>⚠ %{customdata[3]}</b> — PA-window data is stale; "
                "position on landscape is unreliable."
                "<extra></extra>"
            ),
            showlegend=False,
        ))

    fig.update_layout(
        # title=f"Pitcher xwOBA Landscape — {target_date}",
        height=680,
        hovermode="closest",
        margin=dict(l=60, r=100, t=90, b=110),
        xaxis_title="Recent xwOBA (last 100 PA)",
        yaxis_title="Baseline xwOBA (last 150 PA)",
        plot_bgcolor="white",
    )
    fig.update_xaxes(range=[x_lo, x_hi], showgrid=True,
                     gridcolor="rgba(0,0,0,0.05)", tickformat=".3f")
    fig.update_yaxes(range=[y_lo, y_hi], showgrid=True,
                     gridcolor="rgba(0,0,0,0.05)", tickformat=".3f")
    return fig


# ---------------------------------------------------------------------------
# 3D scatter
# ---------------------------------------------------------------------------
# NOTE: there is NO local 3D classifier. The 3D plot uses the same
# `pxq` column the 2D plot uses — produced by the shared
# classify_pitcher_exploitability against the 100pa/150pa slate
# averages. The third axis (50pa) is informational, not part of the
# category logic.


def _add_ref_plane(fig: go.Figure, axis: str, value: float,
                   ranges: dict, color: str = "rgba(150,150,150,0.32)") -> None:
    """Draw a semi-transparent rectangle perpendicular to `axis` at `value`.
    Two triangles form one quad; hover suppressed since these are reference
    surfaces, not data points.
    """
    xr, yr, zr = ranges["x"], ranges["y"], ranges["z"]
    if axis == "x":
        xs = [value, value, value, value]
        ys = [yr[0], yr[1], yr[1], yr[0]]
        zs = [zr[0], zr[0], zr[1], zr[1]]
    elif axis == "y":
        xs = [xr[0], xr[1], xr[1], xr[0]]
        ys = [value, value, value, value]
        zs = [zr[0], zr[0], zr[1], zr[1]]
    else:  # "z"
        xs = [xr[0], xr[1], xr[1], xr[0]]
        ys = [yr[0], yr[0], yr[1], yr[1]]
        zs = [value, value, value, value]
    fig.add_trace(go.Mesh3d(
        x=xs, y=ys, z=zs,
        i=[0, 0], j=[1, 2], k=[2, 3],
        color=color, opacity=0.35,
        hoverinfo="skip", showscale=False,
        name=f"slate avg {axis}={value:.3f}",
    ))


def build_3d_scatter(today: pd.DataFrame,
                     lg_50: float, lg_100: float, lg_150: float,
                     target_date: str) -> go.Figure:
    """3D landscape: X=baseline, Y=medium, Z=recent.

    Dot color, size boost, and group name are ALL driven by the
    `pxq` column — the short code (TGT/OPP/CAU/AVD) that
    classify_pitcher_exploitability returned in the main flow.
    Reference planes show slate averages on each axis. TGT pitchers
    get a brighter ring + size boost so they pop in the cube.
    """
    fig = go.Figure()

    x = today["p_xwoba_150pa"]   # baseline
    y = today["p_xwoba_100pa"]   # medium
    z = today["p_xwoba_50pa"]    # recent
    avg = today["avg_xwoba"]

    def axis_range(s: pd.Series, ref: float) -> tuple[float, float]:
        pad = max((s.max() - s.min()) * 0.15, 0.005)
        return (min(s.min(), ref) - pad, max(s.max(), ref) + pad)

    ranges = {
        "x": axis_range(x, lg_150),
        "y": axis_range(y, lg_100),
        "z": axis_range(z, lg_50),
    }

    # Reference planes first so dots sit visually in front of them
    _add_ref_plane(fig, "x", lg_150, ranges)
    _add_ref_plane(fig, "y", lg_100, ranges)
    _add_ref_plane(fig, "z", lg_50,  ranges)

    # Dot size scales with the three-window average. TGT pitchers get a
    # visible size boost so "exploitable on both 100pa and 150pa" pops
    # in the cube.
    tgt_mask = (today["pxq"] == "TGT").values
    if avg.max() > avg.min():
        sizes = ((avg - avg.min()) / (avg.max() - avg.min())) * 18 + 6
    else:
        sizes = pd.Series([12] * len(today), index=today.index)
    tgt_bonus = pd.Series(np.where(tgt_mask, 10, 0), index=today.index)
    sizes = sizes + tgt_bonus

    # Style per short code. Bright red for TGT (drawn on top below);
    # the other three categories use the same marker colors as the
    # 2D scatter so the surfaces visually agree.
    category_styles = {
        "AVD": dict(color="rgb(70,80,170)",  border="rgb(30,40,120)"),   # blue
        "OPP": dict(color="rgb(255,140,0)",  border="rgb(160,90,0)"),    # orange
        "CAU": dict(color="rgb(240,200,40)", border="rgb(150,120,20)"),  # yellow
        # STALE / DL come from the recency overlay (stale_status), not
        # the classifier — handled separately below.
    }
    # Stale-overlay categories get a neutral grey. Their `pxq` may be
    # any of TGT/OPP/CAU/AVD/None but we render them as STALE/DL
    # because their data is unreliable.
    stale_styles = {
        "STALE": dict(color="rgb(180,180,180)", border="rgb(80,80,80)"),
        "DL":    dict(color="rgb(140,140,140)", border="rgb(50,50,50)"),
    }

    # Group rendering: FRESH pitchers split by their pxq class.
    # STALE/DL pitchers split by stale_status (overrides pxq).
    fresh_mask = today.get("stale_status", "FRESH") == "FRESH"

    for cat, style in category_styles.items():
        mask = (fresh_mask & (today["pxq"] == cat)).values
        grp = today.loc[mask]
        if grp.empty:
            continue
        fig.add_trace(go.Scatter3d(
            x=grp["p_xwoba_150pa"],
            y=grp["p_xwoba_100pa"],
            z=grp["p_xwoba_50pa"],
            mode="markers+text",
            marker=dict(
                size=sizes.loc[grp.index],
                color=style["color"],
                line=dict(color=style["border"], width=0.6),
                opacity=0.85,
            ),
            text=grp["display_label"],
            textposition="top center",
            textfont=dict(size=9, color="rgb(40,40,40)"),
            customdata=list(zip(
                grp["pitcher_name"], grp["team_abbr"],
                grp["opp_abbr"],
                grp["p_xwoba_150pa"], grp["p_xwoba_100pa"],
                grp["p_xwoba_50pa"],
                grp["delta_50_150"], grp["pxq"],
                grp["pattern"].fillna("—"),
            )),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]}) vs %{customdata[2]}<br>"
                "150 PA xwOBA: %{customdata[3]:.3f}<br>"
                "100 PA xwOBA: %{customdata[4]:.3f}<br>"
                "50 PA xwOBA:  %{customdata[5]:.3f}<br>"
                "Δ (50 − 150): %{customdata[6]:+.3f}<br>"
                "<b>PxQ: %{customdata[7]}</b><br>"
                "Trajectory: %{customdata[8]}"
                "<extra></extra>"
            ),
            showlegend=True,
            name=cat,
        ))

    # STALE / DL traces — recency overlay, drawn after FRESH but before TGT.
    for stale_cat, style in stale_styles.items():
        mask = (today.get("stale_status", "FRESH") == stale_cat).values
        grp = today.loc[mask]
        if grp.empty:
            continue
        fig.add_trace(go.Scatter3d(
            x=grp["p_xwoba_150pa"],
            y=grp["p_xwoba_100pa"],
            z=grp["p_xwoba_50pa"],
            mode="markers+text",
            marker=dict(
                size=sizes.loc[grp.index],
                color=style["color"],
                line=dict(color=style["border"], width=0.6),
                opacity=0.7,
                symbol="diamond",
            ),
            text=grp["display_label"],
            textposition="top center",
            textfont=dict(size=9, color="rgb(80,80,80)"),
            customdata=list(zip(
                grp["pitcher_name"], grp["team_abbr"], grp["opp_abbr"],
                grp["stale_status"],
            )),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]}) vs %{customdata[2]}<br>"
                "<b>⚠ %{customdata[3]}</b> — PA-window data is stale; "
                "position on landscape is unreliable."
                "<extra></extra>"
            ),
            showlegend=True,
            name=stale_cat,
        ))

    # TGT pitchers (FRESH only): bright-red fill on top so they pop.
    # Stale TGT-by-numbers pitchers are filtered out — we don't trust
    # the classification on stale data.
    fresh_tgt_mask = (fresh_mask & (today["pxq"] == "TGT")).values
    if fresh_tgt_mask.any():
        target = today.loc[fresh_tgt_mask]
        fig.add_trace(go.Scatter3d(
            x=target["p_xwoba_150pa"],
            y=target["p_xwoba_100pa"],
            z=target["p_xwoba_50pa"],
            mode="markers+text",
            marker=dict(
                size=sizes.loc[target.index],
                color="rgb(220,30,30)",
                line=dict(color="rgb(120,10,10)", width=1.6),
                opacity=0.95,
            ),
            text=target["display_label"],
            textposition="top center",
            textfont=dict(size=11, color="rgb(120,10,10)", family="sans-serif"),
            customdata=list(zip(
                target["pitcher_name"], target["team_abbr"],
                target["opp_abbr"],
                target["p_xwoba_150pa"], target["p_xwoba_100pa"],
                target["p_xwoba_50pa"],
                target["delta_50_150"], target["pxq"],
                target["pattern"].fillna("—"),
            )),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]}) vs %{customdata[2]}<br>"
                "150 PA xwOBA: %{customdata[3]:.3f}<br>"
                "100 PA xwOBA: %{customdata[4]:.3f}<br>"
                "50 PA xwOBA:  %{customdata[5]:.3f}<br>"
                "Δ (50 − 150): %{customdata[6]:+.3f}<br>"
                "<b>PxQ: %{customdata[7]} — exploitable on both 100pa AND 150pa</b><br>"
                "Trajectory: %{customdata[8]}"
                "<extra></extra>"
            ),
            showlegend=True,
            name="TGT",
        ))

    fig.update_layout(
        showlegend=True,
        title=f"3D Pitcher xwOBA Landscape — {target_date}",
        height=820,
        margin=dict(l=20, r=20, t=70, b=20),
        scene=dict(
            xaxis=dict(title="Baseline · 150 PA xwOBA",
                       range=list(ranges["x"]), tickformat=".3f",
                       backgroundcolor="rgb(248,248,252)"),
            yaxis=dict(title="Medium · 100 PA xwOBA",
                       range=list(ranges["y"]), tickformat=".3f",
                       backgroundcolor="rgb(248,248,252)"),
            zaxis=dict(title="Recent · 50 PA xwOBA",
                       range=list(ranges["z"]), tickformat=".3f",
                       backgroundcolor="rgb(248,248,252)"),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------
def render_table(today: pd.DataFrame) -> str:
    """Ranked by recent xwOBA descending (most hittable lately first).
    STALE / DL pitchers are appended below the FRESH table in a grey
    section with an explicit warning header."""
    fresh = today[today.get("stale_status", "FRESH") == "FRESH"]
    stale = today[today.get("stale_status", "FRESH").isin(["STALE", "DL"])]
    ranked = fresh.sort_values("p_xwoba_100pa", ascending=False).reset_index(drop=True)

    rows = []
    for _, r in ranked.iterrows():
        bg = quadrant_tint(r["pxq"])
        rows.append(
            "<tr style='background:" + bg + "'>"
            f"<td>{r['pitcher_name']}</td>"
            f"<td>{r['team']}</td>"
            f"<td>{r['opponent']}</td>"
            f"<td style='text-align:right'>{r.get('hand', '?')}</td>"
            f"<td style='text-align:right'>{r['p_xwoba_100pa']:.3f}</td>"
            f"<td style='text-align:right'>{r['p_xwoba_150pa']:.3f}</td>"
            f"<td style='text-align:right'>{r['delta']:+.3f}</td>"
            f"<td style='text-align:right'><b>{r['pxq']}</b></td>"
            "</tr>"
        )

    if not stale.empty:
        rows.append(
            "<tr style='background:rgb(220,220,220)'>"
            "<td colspan='8' style='text-align:center;font-weight:600;"
            "color:#333;padding:6px'>"
            "⚠ Recency-suspect pitchers (>30 days since last start "
            "or no MLB history) — landscape position is based on stale data"
            "</td></tr>"
        )
        stale_ranked = stale.sort_values("p_xwoba_100pa", ascending=False)
        for _, r in stale_ranked.iterrows():
            rows.append(
                "<tr style='background:rgb(235,235,235);color:#555;font-style:italic'>"
                f"<td>{r['pitcher_name']}</td>"
                f"<td>{r['team']}</td>"
                f"<td>{r['opponent']}</td>"
                f"<td style='text-align:right'>{r.get('hand', '?')}</td>"
                f"<td style='text-align:right'>{r['p_xwoba_100pa']:.3f}</td>"
                f"<td style='text-align:right'>{r['p_xwoba_150pa']:.3f}</td>"
                f"<td style='text-align:right'>{r['delta']:+.3f}</td>"
                f"<td style='text-align:right'><b>{r['stale_status']}</b></td>"
                "</tr>"
            )
    return (
        "<table style='border-collapse:collapse;width:100%;font-size:13px'>"
        "<thead><tr style='border-bottom:2px solid #444;text-align:left'>"
        "<th>Pitcher</th><th>Team</th><th>Opponent</th>"
        "<th style='text-align:right'>Hand</th>"
        "<th style='text-align:right'>Recent (100 PA)</th>"
        "<th style='text-align:right'>Baseline (150 PA)</th>"
        "<th style='text-align:right'>Δ</th>"
        "<th style='text-align:right'>PxQ</th>"
        "</tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table>"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--no-open", action="store_true",
                   help="Write HTML files but don't launch the browser.")
    args = p.parse_args()
    global _OPEN_BROWSER
    _OPEN_BROWSER = not args.no_open

    target_date = str(date.today())
    print(f"Fetching probable starters for {target_date}...")
    games = fetch_today_probables(target_date)
    if not games:
        print("  No games scheduled.")
        return

    starters = starters_frame(games)
    if starters.empty:
        print("  No probable starters posted yet.")
        return
    print(f"  {len(starters)} probable starter(s) across {len(games)} game(s).")

    # Name canonicalisation from roster_master.json
    roster_path = DATA / "roster_master.json"
    if roster_path.exists():
        roster = json.loads(roster_path.read_text())
        for i, row in starters.iterrows():
            info = roster.get(str(row["pitcher_id"]))
            if info and info.get("name"):
                starters.at[i, "pitcher_name"] = info["name"]

    # Hand lookup (R/L)
    mlb_hand_lookup = pd.read_parquet(
        DATA / "mlb_ts.parquet", columns=["pitcher_id", "bat_vs_hand"],
    )
    starters["hand"] = starters["pitcher_id"].apply(
        lambda pid: lookup_pitcher_hand(int(pid), mlb_hand_lookup)
    )

    # Build PA-window xwOBA from statcast_raw (same math as the models).
    print("Computing PA-window xwOBA from statcast_raw.parquet...")
    sc = pd.read_parquet(
        DATA / "statcast_raw.parquet",
        columns=["game_pk", "game_date", "at_bat_number", "pitcher",
                 "events", "woba_value", "woba_denom",
                 "estimated_woba_using_speedangle"],
    )
    latest = latest_pitcher_xwoba(sc, windows=(25, 50, 100, 150))

    today = starters.merge(latest, on="pitcher_id", how="left")
    req = ["p_xwoba_50pa", "p_xwoba_100pa", "p_xwoba_150pa"]
    missing = today[today[req].isna().any(axis=1)]
    if not missing.empty:
        print(f"  ⚠ {len(missing)} starter(s) missing xwOBA rolling data:")
        for _, r in missing.iterrows():
            print(f"      {r['pitcher_name']} ({r['team']})")
    today = today.dropna(subset=req).copy()
    if today.empty:
        print("  No starters with xwOBA data — nothing to render.")
        return

    # Bullpen / debut / spot-start exclusion (shared with the heatmap).
    workload = load_pitcher_workload_lookup()
    excluded_mask = today["pitcher_id"].apply(
        lambda pid: bullpen_signal(workload.get(int(pid))) is not None
    )
    if excluded_mask.any():
        excluded_names = today.loc[excluded_mask, "pitcher_name"].tolist()
        n = len(excluded_names)
        print(f"  Excluded {n} bullpen/debut pitcher{'s' if n != 1 else ''} "
              f"from landscape ({', '.join(excluded_names)})")
        today = today[~excluded_mask].reset_index(drop=True)
    if today.empty:
        print("  No starters left after bullpen/debut exclusion — nothing to render.")
        return

    # Slate cohort for PxQ classification must match what bts_dashboard
    # uses — otherwise the slate-mean denominator differs and boundary
    # pitchers (e.g., Gausman near 100pa avg) get classified
    # inconsistently across the two surfaces. Both files source the
    # cohort from mlbStats_predict.parquet (the pipeline's canonical
    # "today's slate" file).
    # Canonical slate cohort — resolve_slate_cohort returns the union
    # of pitcher_ids in mlbStats_predict.parquet AND
    # mlbStats_predict_expected.parquet for `target_date`. Union'd
    # with today["pitcher_id"] (MLB API live probables) so every
    # pitcher we're about to plot is covered by the recency map and
    # classification — no "DL" fallthroughs from a degenerate predict
    # frame.
    canonical_cohort = resolve_slate_cohort(pd.Timestamp(target_date))
    today_ids = {int(pid) for pid in today["pitcher_id"]}
    cohort_ids = canonical_cohort | today_ids
    print(f"  PxQ slate cohort: {len(cohort_ids)} starters "
          f"(resolve_slate_cohort={len(canonical_cohort)} ∪ "
          f"today_probables={len(today_ids)})")

    # Recency overlay covers the full union — no pitcher in `today`
    # can fall through to a "DL" default just because they happen to
    # be absent from one cohort source.
    ml_recency = pd.read_parquet(
        DATA / "mlbStats.parquet",
        columns=["pitcher_id", "game_id", "game_date", "event",
                 "home_starter_id", "away_starter_id"],
    )
    status_map = pitcher_stale_status_map(
        ml_recency, cohort_ids, pd.Timestamp(target_date),
    )
    today["stale_status"] = today["pitcher_id"].apply(
        lambda pid: status_map.get(int(pid), "DL")
    )
    n_stale = int((today["stale_status"] == "STALE").sum())
    n_dl    = int((today["stale_status"] == "DL").sum())
    if n_stale or n_dl:
        print(f"  Recency overlay: {n_stale} STALE, {n_dl} DL "
              f"(of {len(today)} starters)")

    # Derived columns for plotting (Δ, three-window avg).
    today["delta"] = today["p_xwoba_100pa"] - today["p_xwoba_150pa"]            # 2D
    today["delta_50_150"] = today["p_xwoba_50pa"] - today["p_xwoba_150pa"]       # 3D color
    today["avg_xwoba"] = (
        today["p_xwoba_50pa"] + today["p_xwoba_100pa"] + today["p_xwoba_150pa"]
    ) / 3.0                                                                     # 3D size

    # Single classifier call. compute_slate_pxq computes slate means
    # from the FRESH subset of cohort_ids, then classifies every cohort
    # pitcher (and only those — so we must pre-union with today_ids above
    # to guarantee coverage) via classify_pitcher_trajectory across the
    # 25/50/100/150 PA xwOBA windows. Returns (tier tags, trajectory
    # patterns, slate means).
    pxq_tags, pxq_patterns, pxq_means = compute_slate_pxq(
        latest, cohort_ids, status_map,
    )
    lg_recent   = pxq_means["m100"]
    lg_baseline = pxq_means["m150"]
    # 3D needs a 50pa reference too — that's a plot-axis decoration
    # only, NOT a classification input. Computed independently from
    # the same FRESH cohort so the plane sits in the same place
    # repeatable runs would.
    fresh_in_latest = latest[
        latest["pitcher_id"].isin(
            {pid for pid, st in status_map.items() if st == "FRESH"}
        )
    ]
    lg_50 = float(fresh_in_latest["p_xwoba_50pa"].mean()) if not fresh_in_latest.empty else float("nan")
    print(f"  PxQ slate means (FRESH only): "
          f"50={lg_50:.3f} 100={lg_recent:.3f} 150={lg_baseline:.3f} "
          f"(n={pxq_means['n_fresh']} of {pxq_means['n_cohort']} starters)")

    # Stamp the tier + trajectory pattern on every pitcher in `today`.
    # None on missing (shouldn't happen after the cohort union, but
    # defensive). `pattern` is the dot label; `pxq` (tier) drives colour.
    today["pxq"] = today["pitcher_id"].apply(lambda pid: pxq_tags.get(int(pid)))
    today["pattern"] = today["pitcher_id"].apply(
        lambda pid: pxq_patterns.get(int(pid))
    )

    # Classification trace — every dot's (tier, pattern) comes from the
    # shared classify_pitcher_trajectory across the four PA windows. The
    # printed tier/pattern match today["pxq"] / today["pattern"] exactly,
    # which is what both the 2D + 3D plots and the dashboard render.
    print()
    print("  PxQ trajectory trace (classify_pitcher_trajectory on "
          "25/50/100/150 PA xwOBA windows)")
    print(f"  {'pitcher':<22s}  {'x25':>6}  {'x50':>6}  {'x100':>6}  "
          f"{'x150':>6}  {'tier':>4}  {'pattern':<17}  {'stale':>5}")
    print("  " + "-" * 84)
    for _, r in today.sort_values("pxq", na_position="last").iterrows():
        pat = r["pattern"] or "—"
        arrow = TRAJECTORY_ARROW.get(r["pattern"], "")
        print(f"  {r['pitcher_name'][:22]:<22s}  "
              f"{r['p_xwoba_25pa']:>6.3f}  {r['p_xwoba_50pa']:>6.3f}  "
              f"{r['p_xwoba_100pa']:>6.3f}  {r['p_xwoba_150pa']:>6.3f}  "
              f"{(r['pxq'] or '?'):>4}  {pat + ' ' + arrow:<17}  "
              f"{r['stale_status']:>5}")
    print()

    # Dot labels lead with the trajectory PATTERN (+ arrow), then the
    # pitcher identity: "COLLAPSING ↘ — Pitcher (TEAM)". Pattern-less
    # pitchers (no classification) fall back to "Pitcher (TEAM)".
    today["team_abbr"] = today["team"].apply(_team_abbr)
    today["opp_abbr"]  = today["opponent"].apply(_team_abbr)
    def _label(r):
        # Dot label = trajectory ARROW only, prefixed to the identity.
        # Pattern name (COLLAPSING / SURGING / …) is intentionally NOT in
        # the label — it lives in the hover tooltip via customdata. When
        # the pattern has no arrow (NEUTRAL / None / unclassified) the
        # label collapses to just the identity.
        ident = f"{r['pitcher_name']} ({r['team_abbr']})"
        arrow = TRAJECTORY_ARROW.get(r.get("pattern"), "")
        return f"{arrow} {ident}" if arrow else ident
    today["display_label"] = today.apply(_label, axis=1)

    fig = build_scatter(today, lg_recent, lg_baseline, target_date)
    fig3d = build_3d_scatter(today, lg_50, lg_recent, lg_baseline, target_date)
    table_html = render_table(today)

    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<title>Pitcher Landscape — BTSmlb</title>",
        "<style>"
        "body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;"
        "max-width:1200px;margin:0 auto;padding:24px;color:#222}"
        "h1{margin-bottom:4px}h2{margin-top:36px;border-bottom:1px solid #ddd;padding-bottom:6px}"
        ".sub{color:#666;margin-top:0}"
        "td,th{padding:6px 10px;border-bottom:1px solid #eee}"
        "</style></head><body>",
        f"<h1>Pitcher xwOBA Landscape — {target_date}</h1>",
        "<p class='sub'>"
        "X = recent xwOBA (last 100 PA faced), Y = baseline xwOBA (last 150 PA). "
        "Dashed crosshairs = slate average. "
        "Upper-right = <b>TGT</b> (hittable both windows), "
        "lower-left = <b>AVD</b> (dominant both windows), "
        "lower-right = <b>OPP</b> (normally good, rough recent stretch), "
        "upper-left = <b>CAU</b> (normally hittable, locked in lately). "
        "Dot color = the same TGT/OPP/CAU/AVD tier shown in the dashboard's PxQ column "
        "(red / orange / yellow / blue respectively); the dot label is the "
        "trajectory pattern (classify_pitcher_trajectory across the "
        "25/50/100/150 PA xwOBA windows). "
        "Dot size scales with recent-100 xwOBA magnitude. "
        f"Generated {pd.Timestamp.now():%Y-%m-%d %H:%M} · "
        f"{len(today)} probable starter(s) with rolling data."
        "</p>",
        fig.to_html(full_html=False, include_plotlyjs="cdn"),
        "<h2>Ranked by recent hittability (xwOBA last 100 PA, descending)</h2>",
        "<p class='sub'>Row tinting follows the scatter above. "
        "Red = TGT (hittable), blue = AVD (dominant), "
        "orange = OPP (one good game / rough stretch), "
        "yellow = CAU (improving / one bad game).</p>",
        table_html,
        "</body></html>",
    ]
    OUT.write_text("\n".join(parts))
    print(f"Wrote {OUT} ({OUT.stat().st_size // 1024} KB)")
    if globals().get("_OPEN_BROWSER", True):
        open_in_default_browser(OUT)


    # 3D exploration view — interactive scatter, separate file
    n_target = int((today["pxq"] == "TGT").sum())
    n_avoid  = int((today["pxq"] == "AVD").sum())
    parts_3d = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<title>3D Pitcher Landscape — BTSmlb</title>",
        "<style>"
        "body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;"
        "max-width:1200px;margin:0 auto;padding:24px;color:#222}"
        "h1{margin-bottom:4px}"
        ".sub{color:#666;margin-top:0}"
        "</style></head><body>",
        f"<h1>3D Pitcher xwOBA Landscape — {target_date}</h1>",
        "<p class='sub'>"
        "X = baseline (150 PA), Y = medium (100 PA), Z = recent (50 PA). "
        "Translucent grey planes mark the slate average on each axis. "
        "Dot color is the PxQ tier from "
        "<code>classify_pitcher_trajectory</code> (25/50/100/150 PA xwOBA "
        "windows) — the SAME classification shown on the 2D scatter, the "
        "table below, and the dashboard's PxQ column; the dot label is the "
        "trajectory pattern. <b>TGT</b> pitchers get a bright-red ring and a "
        "size boost so they pop in the cube."
        "</p>",
        "<p class='sub'>"
        f"{len(today)} probable starter(s) plotted · "
        f"<b>{n_target} TGT</b>, "
        f"<b>{n_avoid} AVD</b>, "
        f"{len(today) - n_target - n_avoid} OPP/CAU/STALE/DL. "
        f"Generated {pd.Timestamp.now():%Y-%m-%d %H:%M} from statcast_raw.parquet."
        "</p>",
        fig3d.to_html(full_html=False, include_plotlyjs="cdn"),
        "<p class='sub' style='margin-top:24px'>"
        "Tip: the 2D quick-scan version lives at "
        "<a href='statcast_trends.html'>statcast_trends.html</a>."
        "</p>",
        "</body></html>",
    ]
    OUT_3D.write_text("\n".join(parts_3d))
    print(f"Wrote {OUT_3D} ({OUT_3D.stat().st_size // 1024} KB)")
    if globals().get("_OPEN_BROWSER", True):
        open_in_default_browser(OUT_3D)



if __name__ == "__main__":
    main()
