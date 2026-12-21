# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Diversity-aware stratified selection for AIRWIE (does NOT change the physical classifier; it only
chooses WHICH of the episode-qualified candidates enter the final set).

The existing selection is a single global top-iconicity greedy cut under the 5% exclusion budget. That
tends to concentrate on whichever basin / physical category has the most high-iconicity events. The
stratified rule here instead:

  1. keeps only physically-qualifying episode candidates (the caller filters these);
  2. groups them by (motion type: stall / deflection / compound) x (setting: coastal / oceanic) x basin;
  3. visits the groups ROUND-ROBIN, each turn taking that group's next-highest-iconicity not-yet-selected
     event, and adds it only if the shared +/-buffer exclusion windows stay within the global 5% budget;
  4. because small (under-represented) groups are visited as often as large ones, they get representation
     early, and no single basin / category can monopolise the budget.

The original global-ranking selection is retained as a baseline for comparison. The 5% exclusion budget
and the window methodology are unchanged.
"""

import numpy as np
import pandas as pd

STEP_HOURS = 6


def motion_group_type(motion_type):
    s = str(motion_type)
    if "stall" in s and "deflection" in s:
        return "compound"
    if "deflection" in s:
        return "deflection"
    if "stall" in s:
        return "stall"
    return "other"


def assign_groups(cand, setting_col="setting", basin_col="basin", motion_col="motion_type"):
    """Add a `div_group` label = 'type|setting|basin' used for stratification."""
    e = cand.copy()
    e["div_type"] = e[motion_col].map(motion_group_type)
    e["div_group"] = (e["div_type"].astype(str) + "|" + e[setting_col].astype(str)
                      + "|" + e[basin_col].astype(str))
    return e


def _grid(period_start, period_end):
    return pd.date_range(pd.Timestamp(period_start).normalize(),
                         pd.Timestamp(period_end).normalize() + pd.Timedelta(hours=18), freq=f"{STEP_HOURS}h")


def _fits(ev, grid, covered, cap, buf):
    ts = np.asarray((grid >= pd.Timestamp(ev["genesis"]) - buf) & (grid <= pd.Timestamp(ev["lysis"]) + buf))
    return ts, int((covered | ts).sum()) <= cap


def select_global_baseline(cand, buffer_days, period_start, period_end, limit=0.05, score_col="iconicity"):
    """Original behaviour: greedy by descending `score_col` under the 5% budget."""
    e = cand.copy().sort_values(score_col, ascending=False)
    grid = _grid(period_start, period_end); cap = int(np.floor(limit * len(grid)))
    covered = np.zeros(len(grid), bool); buf = pd.Timedelta(days=buffer_days); sel = []
    for _, ev in e.iterrows():
        ts, ok = _fits(ev, grid, covered, cap, buf)
        if ok:
            covered |= ts; sel.append(ev["sid"])
    out = cand.copy(); out["selected_global"] = out["sid"].isin(sel)
    return out


def select_diversity_stratified(cand, buffer_days, period_start, period_end, limit=0.05,
                                score_col="iconicity"):
    """Round-robin across (type x setting x basin) groups under one shared 5% budget."""
    e = assign_groups(cand)
    by_sid = e.set_index("sid")
    groups = {g: list(sub.sort_values(score_col, ascending=False)["sid"])
              for g, sub in e.groupby("div_group")}
    grid = _grid(period_start, period_end); cap = int(np.floor(limit * len(grid)))
    covered = np.zeros(len(grid), bool); buf = pd.Timedelta(days=buffer_days)
    selected = []
    order = sorted(groups, key=lambda g: -len(groups[g]))     # stable visiting order
    progress = True
    while progress:
        progress = False
        for g in order:
            q = groups[g]
            while q:
                sid = q.pop(0)
                ev = by_sid.loc[sid]
                ts, ok = _fits(ev, grid, covered, cap, buf)
                if ok:
                    covered |= ts; selected.append(sid); progress = True
                break                                         # one per group per round
    out = e.copy()
    out["selected_diversity"] = out["sid"].isin(selected)
    return out


def group_distribution(cand, selected_col=None):
    """Counts per div_group (and, if selected_col given, how many of each group were selected)."""
    e = assign_groups(cand)
    d = e.groupby("div_group").size().to_dict()
    if selected_col and selected_col in e:
        sel = e[e[selected_col].map(lambda v: v is True or str(v).strip().lower() == "true")]
        s = sel.groupby("div_group").size().to_dict()
        return {g: dict(candidates=int(d[g]), selected=int(s.get(g, 0))) for g in d}
    return {g: int(n) for g, n in d.items()}
