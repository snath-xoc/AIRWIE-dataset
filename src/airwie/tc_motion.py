# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
TC motion diagnostics. Translation speed/direction are implemented here (needed for the baseline
diagnostics, AIRWIE plan Task 3). Track-deflection relative to climatological/pre-interaction steering
is a Checkpoint-3 item and remains a documented stub.

AIRWIE scientific principle 3: do NOT equate environmental steering speed (airwie.steering) with TC
translation speed. This module computes the latter from the observed track; `airwie.steering` computes
the former from the ERA5 wind field. They are different quantities and are reported separately.

Persistence here is measured in ELAPSED TIME from timestamps, not in array-index runs, and a run is
broken by a time gap larger than `max_gap_factor x` the local sampling interval -- so a missing
synoptic time cannot silently extend (or a burst of extra points compress) a "48 h" duration. This is
the corrected persistence logic the plan's Task 3 asks for; the original index-based
`compound_events._runs_at_least` is retained unchanged for baseline comparison.
"""

import numpy as np
import pandas as pd

from airwie.tc_tracker import haversine_km

KM_PER_H_PER_KT = 1.852   # 1 knot = 1.852 km/h


def translation_velocity(track, smooth_points=3):
    """
    track: DataFrame with time, lat, lon (one storm, time-sorted).

    METHOD (documented for reproducibility, AIRWIE Task 1):
      * Between consecutive track points, the segment speed is the great-circle (haversine) distance
        divided by the ACTUAL elapsed time from the timestamps (not an assumed 6 h), so irregular
        sampling is handled correctly.
      * The per-point speed is the mean of the two adjacent segment speeds -- a CENTRED difference that,
        at the usual 6-hourly spacing, spans the 12 h bracketing the point. The first and last points
        use the single available (one-sided) segment.
      * Bearing is the initial great-circle bearing of the forward segment (last point: backward
        segment), the direction the storm is heading TOWARDS (deg from north, 0=N, 90=E).
      * smooth_points>1 applies a CENTRED rolling median of that width to the speed only (default 3
        points = 18 h), to suppress best-track position jitter without shifting the series.

    Returns a copy with added columns trans_speed_kmh, trans_bearing, dt_hours (hours to the next point).
    """
    g = track.sort_values("time").reset_index(drop=True).copy()
    t = pd.DatetimeIndex(g["time"])
    lat, lon = g["lat"].to_numpy(), g["lon"].to_numpy()
    n = len(g)
    if n < 2:
        g["trans_speed_kmh"] = np.nan
        g["trans_bearing"] = np.nan
        g["dt_hours"] = np.nan
        return g

    seg_km = haversine_km(lat[:-1], lon[:-1], lat[1:], lon[1:])
    seg_h = np.diff(t.values) / np.timedelta64(1, "h")   # resolution-independent
    seg_h = np.where(seg_h <= 0, np.nan, seg_h)
    seg_speed = seg_km / seg_h

    # centred point speed = mean of the adjacent segment speeds; endpoints one-sided
    pt_speed = np.full(n, np.nan)
    pt_speed[0], pt_speed[-1] = seg_speed[0], seg_speed[-1]
    pt_speed[1:-1] = np.nanmean(np.vstack([seg_speed[:-1], seg_speed[1:]]), axis=0)

    bearing = np.full(n, np.nan)
    dlon = np.radians(lon[1:] - lon[:-1])
    y = np.sin(dlon) * np.cos(np.radians(lat[1:]))
    x = (np.cos(np.radians(lat[:-1])) * np.sin(np.radians(lat[1:]))
         - np.sin(np.radians(lat[:-1])) * np.cos(np.radians(lat[1:])) * np.cos(dlon))
    seg_bearing = (np.degrees(np.arctan2(y, x))) % 360.0
    bearing[:-1] = seg_bearing
    bearing[-1] = seg_bearing[-1]

    g["trans_speed_kmh"] = pt_speed
    g["trans_bearing"] = bearing
    g["dt_hours"] = np.r_[seg_h, np.nan]
    if smooth_points and smooth_points > 1:
        g["trans_speed_kmh"] = (g["trans_speed_kmh"].rolling(smooth_points, center=True, min_periods=1).median())
    return g


def max_duration_below(values, times, threshold, max_gap_factor=1.5):
    """
    Longest continuous span (HOURS, by timestamp) over which `values` stays <= threshold.

    A run is broken when the gap to the next qualifying point exceeds max_gap_factor x the median
    sampling interval -- so a missing timestamp does not merge two separate low-speed episodes, and
    extra sub-interval points do not inflate the count. Returns (max_hours, run_start_time, run_end_time).
    """
    t = pd.DatetimeIndex(times)
    v = np.asarray(values, float)
    order = np.argsort(t.values)
    t, v = t[order], v[order]
    if len(t) < 2:
        return 0.0, None, None
    tv = t.values
    hr = np.timedelta64(1, "h")
    dt_h = np.diff(tv) / hr
    step = np.nanmedian(dt_h[dt_h > 0]) if np.any(dt_h > 0) else np.nan
    below = v <= threshold
    best = (0.0, None, None)
    i = 0
    n = len(t)
    while i < n:
        if not below[i] or np.isnan(v[i]):
            i += 1
            continue
        j = i
        while j + 1 < n and below[j + 1] and not np.isnan(v[j + 1]) and \
                (tv[j + 1] - tv[j]) / hr <= max_gap_factor * step:
            j += 1
        hours = (tv[j] - tv[i]) / hr
        if hours > best[0]:
            best = (float(hours), t[i], t[j])
        i = j + 1
    return best


def _circular_diff_deg(b2, b1):
    """Signed smallest angle b2-b1 in (-180, 180]; + = clockwise (turning right)."""
    return ((np.asarray(b2) - np.asarray(b1) + 180.0) % 360.0) - 180.0


def track_deflection(track, window_hours=24, smooth_points=3):
    """
    Per-point change in observed heading over the preceding `window_hours` (signed; + = turning
    clockwise/right). Returns the translation_velocity frame plus:
      bearing_change_deg -- heading now minus heading window_hours earlier (circular, signed)
      abs_bearing_change -- |bearing_change_deg|
    A large sustained |bearing_change| marks an anomalous trajectory change (deflection), distinct from
    a stall (low translation speed). Reference-relative deflection (vs climatological/pre-interaction
    steering direction) is computed in airwie.steering via the steering anomaly, not here.
    """
    g = translation_velocity(track, smooth_points)
    t = pd.DatetimeIndex(g["time"]); hr = np.timedelta64(1, "h")
    bear = g["trans_bearing"].to_numpy()
    change = np.full(len(g), np.nan)
    tv = t.values
    for i in range(len(g)):
        dt_back = (tv[i] - tv[:i + 1]) / hr
        j = np.where(dt_back >= window_hours)[0]
        if len(j) and np.isfinite(bear[i]) and np.isfinite(bear[j[-1]]):
            change[i] = _circular_diff_deg(bear[i], bear[j[-1]])
    g["bearing_change_deg"] = change
    g["abs_bearing_change"] = np.abs(change)
    return g
