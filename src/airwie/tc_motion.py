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

    DURATION CONVENTION (shared by max_duration_below, sustained_run_mask and
    airwie.blocking_enrichment.max_true_duration): a run's duration is the ELAPSED TIME from its first to
    its last qualifying timestamp, i.e. (last - first). So N consecutive 6-hourly points span (N-1) x 6 h
    -- FIVE points = 24 h, NINE points = 48 h. A single point is 0 h. A run is broken when the gap to the
    next qualifying point exceeds max_gap_factor x the median sampling interval, so a missing synoptic
    time does not merge two episodes and extra sub-interval points do not inflate the count.

    Returns (max_hours, run_start_time, run_end_time).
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


def sustained_run_mask(flag, times, min_hours, max_gap_factor=1.5):
    """
    Boolean mask marking the points that BELONG TO a sustained episode: a maximal gap-aware run of
    True `flag` values whose elapsed span (first..last qualifying timestamp) is >= `min_hours`.

    This is what turns a pointwise threshold crossing into an episode: isolated or short clusters of
    True points (e.g. a single <=8 km/h slowdown that is not part of a 48 h stall) are left False; only
    runs that actually persist for min_hours are marked, and every point inside such a run is marked.
    Uses the same elapsed-time / gap convention as max_duration_below (see its docstring: N points span
    (N-1) x 6 h, so a 48 h stall needs 9 consecutive 6-hourly points).
    """
    t = pd.DatetimeIndex(times)
    f = np.asarray(flag, bool)
    n = len(t)
    out = np.zeros(n, bool)
    if n < 2:
        return out
    order = np.argsort(t.values)
    ts, fs = t[order], f[order]
    tv = ts.values
    hr = np.timedelta64(1, "h")
    dt_h = np.diff(tv) / hr
    step = np.nanmedian(dt_h[dt_h > 0]) if np.any(dt_h > 0) else np.nan
    sorted_out = np.zeros(n, bool)
    i = 0
    while i < n:
        if not fs[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and fs[j + 1] and (tv[j + 1] - tv[j]) / hr <= max_gap_factor * step:
            j += 1
        if (tv[j] - tv[i]) / hr >= min_hours:
            sorted_out[i:j + 1] = True
        i = j + 1
    out[order] = sorted_out                              # map back to the input order
    return out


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


def _heading_resultant(weight, h_east, h_north, min_coherence):
    """Displacement-weighted mean heading (deg) of a set of segments, with a coherence check.
    Returns (mean_bearing_deg, coherence). coherence = |resultant| / sum(weight) in [0, 1]; a low value
    means the segment headings disagree (e.g. a near-stationary wobble) and the mean is not meaningful."""
    wsum = float(weight.sum())
    if wsum <= 0:
        return np.nan, 0.0
    re = float((weight * h_east).sum())
    rn = float((weight * h_north).sum())
    coh = np.hypot(re, rn) / wsum
    if coh < min_coherence:
        return np.nan, coh
    return float(np.degrees(np.arctan2(re, rn)) % 360.0), coh


def sustained_track_deflection(track, window_hours=24.0, min_speed_kmh=8.0, smooth_points=3,
                               min_coherence=0.5):
    """
    SUSTAINED track deflection (revised AIRWIE deflection criterion).

    The old per-point `track_deflection` took the instantaneous heading change over a fixed window and
    was dominated by spurious bearing swings during near-stationary motion (a storm that barely moves
    has an ill-defined heading, so almost any pair of points implies a large "turn"). This instead:

      * builds a displacement-weighted mean heading over the `window_hours` BEFORE each point and over
        the `window_hours` AFTER it, using only segments whose translation speed is >= `min_speed_kmh`
        (slower segments are near-stationary, their heading is noise, and they are masked out);
      * requires each half-window to be internally COHERENT (resultant / total displacement >=
        `min_coherence`) before its mean heading is used, so a window that is mostly wobble yields NaN
        rather than a sharp spurious heading;
      * defines the deflection at the point as the angle between those two sustained headings.

    A large value therefore means the storm was genuinely moving and changed its course over ~a day,
    not that it sat still and jittered. Returns the translation_velocity frame plus:
      sustained_deflection_deg -- |mean outgoing heading - mean incoming heading| in [0, 180], or NaN.
    """
    g = translation_velocity(track, smooth_points)
    t = pd.DatetimeIndex(g["time"])
    hr = np.timedelta64(1, "h")
    th = (t.values - t.values[0]) / hr                      # float hours from the first point
    lat, lon = g["lat"].to_numpy(), g["lon"].to_numpy()
    n = len(g)
    out = np.full(n, np.nan)
    if n < 3:
        g["sustained_deflection_deg"] = out
        return g

    seg_km = haversine_km(lat[:-1], lon[:-1], lat[1:], lon[1:])
    seg_h = np.diff(t.values) / hr
    seg_h = np.where(seg_h <= 0, np.nan, seg_h)
    seg_speed = seg_km / seg_h
    seg_bearing = g["trans_bearing"].to_numpy()[:-1]        # forward-segment heading
    he, hn = np.sin(np.radians(seg_bearing)), np.cos(np.radians(seg_bearing))
    w = np.where((seg_speed >= min_speed_kmh) & np.isfinite(seg_speed) & np.isfinite(seg_bearing),
                 seg_km, 0.0)
    seg_start, seg_end = th[:-1], th[1:]
    eps = 1e-9
    for i in range(n):
        ti = th[i]
        inc = (seg_end <= ti + eps) & (seg_start >= ti - window_hours - eps)
        out_m = (seg_start >= ti - eps) & (seg_end <= ti + window_hours + eps)
        a_in, _ = _heading_resultant(w[inc], he[inc], hn[inc], min_coherence)
        a_out, _ = _heading_resultant(w[out_m], he[out_m], hn[out_m], min_coherence)
        if np.isfinite(a_in) and np.isfinite(a_out):
            out[i] = abs(_circular_diff_deg(a_out, a_in))
    g["sustained_deflection_deg"] = out
    return g
