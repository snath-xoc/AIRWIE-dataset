# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Basin-relative unusual-motion reference (revised AIRWIE criterion).

The strict/episode classifiers judge "unusual motion" against GLOBAL fixed thresholds (a 48 h stall or a
60 deg sustained deflection). Those are not calibrated to any particular rarity and are basin-biased (a
48 h stall is top-5% in the fast North Atlantic but ordinary in the slow South Indian/Pacific). This
module instead builds, per ocean basin, the empirical distribution of each motion metric over the
HISTORICAL IBTrACS storm population and flags a storm as unusual only if it exceeds its own basin's
95th percentile.

Design choices (all documented and consistent, per the milestone spec):
  * reference units are INDEPENDENT STORMS, never 6-hourly observations;
  * the 8 km/h slow-motion definition and the 24 h sustained-deflection windows are UNCHANGED (fixed
    physical definitions reused from airwie.tc_motion) -- only the rarity threshold becomes basin-relative;
  * the quantile is the empirical NEAREST-RANK value, k = ceil(p/100 * n), applied consistently;
  * a storm's own percentile is computed LEAVE-ONE-OUT (it is excluded from its own reference);
  * SPARSE basins (fewer than ``min_storms`` independent storms, e.g. the South Atlantic) are reported as
    ``insufficient_reference`` -- NOT given an artificial threshold, NOT dropped from further analysis, and
    NEVER back-filled with a global threshold;
  * missing / invalid motion measurements are preserved (NaN), never silently treated as zero or as a pass.

This module does NOT read ERA5 and does NOT change the strict classifier; it is the motion-rarity
reference the revised episode classifier consumes.
"""

import numpy as np
import pandas as pd

from airwie.tc_motion import (max_duration_below, sustained_track_deflection,
                              translation_velocity)

STALL_SPEED_KMH = 8.0          # fixed physical definition of slow motion (unchanged)
DEFLECTION_WINDOW_H = 24.0     # incoming vs outgoing heading window (unchanged)
DEFLECTION_MIN_SPEED_KMH = 8.0
DEFLECTION_MIN_COHERENCE = 0.5
MIN_STORMS = 30               # below this an basin reference is `insufficient_reference`
PCT = 95                      # percentile defining "unusual"
BASINS = ("NA", "EP", "WP", "NI", "SI", "SP", "SA")


def motion_metrics(track, stall_speed_kmh=STALL_SPEED_KMH, window_hours=DEFLECTION_WINDOW_H,
                   min_speed_kmh=DEFLECTION_MIN_SPEED_KMH, min_coherence=DEFLECTION_MIN_COHERENCE):
    """(stall_hours, deflection_deg) for one storm's track (columns time, lat, lon), via the EXISTING
    tc_motion implementation. Returns NaNs for a track too short to measure (fewer than 3 points)."""
    t = track[["time", "lat", "lon"]].sort_values("time").reset_index(drop=True)
    if len(t) < 3:
        return dict(stall_hours=np.nan, deflection_deg=np.nan, valid=False)
    mv = translation_velocity(t)
    stall_h = max_duration_below(mv["trans_speed_kmh"], mv["time"], stall_speed_kmh)[0]
    sdf = sustained_track_deflection(t, window_hours=window_hours, min_speed_kmh=min_speed_kmh,
                                     min_coherence=min_coherence)
    sv = sdf["sustained_deflection_deg"].to_numpy()
    defl = float(np.nanmax(sv)) if np.isfinite(sv).any() else np.nan
    return dict(stall_hours=round(float(stall_h), 2) if np.isfinite(stall_h) else np.nan,
                deflection_deg=round(defl, 2) if np.isfinite(defl) else np.nan, valid=True)


def nearest_rank(values, pct=PCT):
    """Empirical nearest-rank quantile: the value at rank ceil(pct/100 * n) of the sorted finite values."""
    x = np.sort(np.asarray([v for v in values if np.isfinite(v)], float))
    n = len(x)
    if n == 0:
        return np.nan
    k = int(np.ceil(pct / 100.0 * n))
    return float(x[min(max(k, 1), n) - 1])


def build_thresholds(motion_df, basin_col="basin", stall_col="stall_hours", defl_col="deflection_deg",
                     min_storms=MIN_STORMS, pct=PCT, basins=BASINS):
    """Per-basin thresholds table from a per-STORM motion frame (one row per independent storm). Columns:
    basin, n_storms (valid), n_invalid, q95_stall_hours, q95_deflection_deg, n_pass_* / frac_pass_*,
    status (ok | insufficient_reference)."""
    out = []
    for b in basins:
        sub = motion_df[motion_df[basin_col] == b]
        valid = sub[pd.to_numeric(sub[stall_col], errors="coerce").notna()
                    | pd.to_numeric(sub[defl_col], errors="coerce").notna()]
        n = len(valid)
        n_inv = int(len(sub) - n)
        if n < min_storms:
            out.append(dict(basin=b, n_storms=n, n_invalid=n_inv, status="insufficient_reference",
                            q95_stall_hours=np.nan, q95_deflection_deg=np.nan,
                            n_pass_stall=0, frac_pass_stall=np.nan, n_pass_deflection=0,
                            frac_pass_deflection=np.nan, n_pass_either=0, frac_pass_either=np.nan))
            continue
        sh = pd.to_numeric(valid[stall_col], errors="coerce")
        de = pd.to_numeric(valid[defl_col], errors="coerce")
        q_s = nearest_rank(sh.to_numpy(), pct)
        q_d = nearest_rank(de.to_numpy(), pct)
        ps = sh >= q_s
        pd_ = de >= q_d
        pe = ps | pd_
        out.append(dict(basin=b, n_storms=n, n_invalid=n_inv, status="ok",
                        q95_stall_hours=round(q_s, 2), q95_deflection_deg=round(q_d, 2),
                        n_pass_stall=int(ps.sum()), frac_pass_stall=round(float(ps.mean()), 4),
                        n_pass_deflection=int(pd_.sum()), frac_pass_deflection=round(float(pd_.mean()), 4),
                        n_pass_either=int(pe.sum()), frac_pass_either=round(float(pe.mean()), 4)))
    t = pd.DataFrame(out)
    t["quantile_convention"] = f"nearest-rank k=ceil({pct}/100*n); independent storms; genesis basin"
    return t


def leave_one_out_percentile(motion_df, value_col, basin_col="basin"):
    """Per-storm leave-one-out empirical percentile within its basin: the fraction of OTHER valid storms in
    the basin whose value is <= this storm's. NaN where the storm's own value is missing or the basin has
    fewer than 2 valid storms."""
    out = pd.Series(np.nan, index=motion_df.index, dtype=float)
    for _, g in motion_df.groupby(basin_col):
        v = pd.to_numeric(g[value_col], errors="coerce").to_numpy()
        idx = g.index.to_numpy()
        fin = np.isfinite(v)
        if fin.sum() < 2:
            continue
        for i in range(len(v)):
            if not np.isfinite(v[i]):
                continue
            others = np.delete(v, i)
            others = others[np.isfinite(others)]
            if len(others):
                out.loc[idx[i]] = round(float((others <= v[i]).sum() / len(others)), 4)
    return out


def classify_basin_motion(stall_hours, deflection_deg, basin, thresholds):
    """Classify one storm's motion relative to its basin reference. `thresholds` is the build_thresholds
    frame (or a dict keyed by basin). Returns (passed, status) where passed is True/False, or None when the
    basin reference is insufficient. status is 'ok' or 'insufficient_reference'."""
    row = _threshold_row(thresholds, basin)
    if row is None or str(row.get("status")) == "insufficient_reference":
        return None, "insufficient_reference"
    q_s = row.get("q95_stall_hours")
    q_d = row.get("q95_deflection_deg")
    s_ok = np.isfinite(stall_hours) and np.isfinite(q_s) and stall_hours >= q_s
    d_ok = np.isfinite(deflection_deg) and np.isfinite(q_d) and deflection_deg >= q_d
    return bool(s_ok or d_ok), "ok"


def _threshold_row(thresholds, basin):
    if isinstance(thresholds, pd.DataFrame):
        m = thresholds[thresholds["basin"] == basin]
        return m.iloc[0].to_dict() if len(m) else None
    return thresholds.get(basin)
