# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Rainfall diagnostics for the AIRWIE physical-impact layer (descriptive only; does NOT change the
classifier or the event selection).

The maths is reader-agnostic (plain numpy cubes) so it is unit-tested with synthetic fields; GCS is
unreachable in the dev sandbox. airwie.era5_impacts hands over a regional ``precip_mm[time, lat, lon]``.

CONVENTIONS (so the accumulations are physically correct):
  * ``precip_mm`` is HOURLY precipitation in millimetres -- the ERA5 ``total_precipitation`` accumulation
    *during* each hour. A W-hour accumulation is the sum of W consecutive hourly values; a rolling
    W-hour maximum is the max over time of that running sum. Nothing is averaged.
  * FULL-WINDOW COVERAGE (Task 1): a W-hour accumulation is reported only where a COMPLETE, contiguous
    W-hour block of data exists. Where coverage is shorter than W hours the accumulation is NaN (missing)
    -- NEVER a partial sum, so incomplete coverage is never mistaken for low rainfall.
  * TWO FOOTPRINT CONVENTIONS, both reported:
      - track-relative FOOTPRINT (primary): the union of per-hour swaths = every cell ever within
        ``radius_km`` of the storm. At those cells we accumulate ALL hourly precip, so a slow/stalling
        storm's true point-accumulation (e.g. Harvey over Houston) is captured. -> ``max_Wh_rain_mm``.
      - MOVING SWATH (separate diagnostic, the original convention): a cell counts only while the storm is
        within radius at that hour. -> ``max_Wh_rain_swath_mm``.
  * EPISODE vs LIFETIME: the rolling sums are always computed on the FULL preceding series, so an
    episode W-hour total legitimately includes the hours BEFORE the episode start; the episode metric is
    the max over window END-times that fall inside the episode window.
  * Areas use true spherical grid-cell areas (cos-latitude weighting).
"""

import numpy as np
import pandas as pd

from airwie.tc_tracker import R_EARTH_KM, haversine_km

WINDOWS_H = (24, 72, 120)
HEAVY_RAIN_MM_H = 10.0        # reporting parameter for "sustained heavy rainfall" duration (NOT a cut)
AREA_THRESH_MM = 200.0        # "area receiving at least 200 mm in 72 h"


def _unwrap_lon(lon):
    lon = np.asarray(lon, float)
    out = lon.copy()
    for i in range(1, len(out)):
        out[i] -= 360.0 * np.round((out[i] - out[i - 1]) / 360.0)
    return out


def interp_track(times, track, time_col="time", lat_col="lat", lon_col="lon"):
    """Interpolate the storm centre to each hour. NaN outside the track's own time span."""
    t = pd.DatetimeIndex(pd.to_datetime(track[time_col])).asi8.astype(float)
    order = np.argsort(t)
    t = t[order]
    la = np.asarray(track[lat_col], float)[order]
    lo = _unwrap_lon(np.asarray(track[lon_col], float)[order])
    tt = pd.DatetimeIndex(pd.to_datetime(times)).asi8.astype(float)
    clat = np.interp(tt, t, la, left=np.nan, right=np.nan)
    clon = np.interp(tt, t, lo, left=np.nan, right=np.nan)
    return clat, (clon % 360.0)


def cell_areas_km2(lat, lon):
    """True spherical grid-cell areas, shape (nlat, nlon); uniform spacing assumed (ERA5 regular grid)."""
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    dlat = abs(lat[1] - lat[0]) if len(lat) > 1 else 0.25
    dlon = abs(((lon[1] - lon[0] + 180) % 360) - 180) if len(lon) > 1 else 0.25
    south = np.radians(lat - dlat / 2.0)
    north = np.radians(lat + dlat / 2.0)
    row = (R_EARTH_KM ** 2) * np.radians(dlon) * np.abs(np.sin(north) - np.sin(south))
    return np.repeat(row[:, None], len(lon), axis=1)


def swath_mask(times, lat, lon, track, radius_km):
    """Per-hour storm-following footprint: mask[t, y, x] True where the cell is within radius_km of the
    interpolated centre at hour t. Hours outside the track span get an all-False slice."""
    clat, clon = interp_track(times, track)
    LAT, LON = np.meshgrid(np.asarray(lat, float), np.asarray(lon, float), indexing="ij")
    T = len(times)
    mask = np.zeros((T, LAT.shape[0], LAT.shape[1]), bool)
    for i in range(T):
        if np.isfinite(clat[i]):
            mask[i] = haversine_km(clat[i], clon[i], LAT, LON) <= radius_km
    return mask


def footprint_mask(times, lat, lon, track, radius_km, swath=None):
    """Static track-relative footprint (2-D): every cell ever within radius_km of the storm."""
    sw = swath if swath is not None else swath_mask(times, lat, lon, track, radius_km)
    return sw.any(axis=0) if sw.shape[0] else np.zeros((len(lat), len(lon)), bool)


def hourly_coverage(times):
    """Temporal-completeness summary for an hourly series."""
    t = pd.DatetimeIndex(pd.to_datetime(times)).sort_values()
    n = len(t)
    if n == 0:
        return dict(n_hours=0, expected_hours=0, coverage_complete=False, max_gap_hours=np.nan)
    span_h = int((t[-1] - t[0]) / np.timedelta64(1, "h")) + 1
    steps = np.diff(t.asi8) / 3.6e12 if n > 1 else np.array([1.0])   # ns -> h
    max_gap = float(steps.max()) if n > 1 else 1.0
    return dict(n_hours=int(n), expected_hours=int(span_h),
                coverage_complete=bool(n == span_h and max_gap <= 1.0 + 1e-6), max_gap_hours=max_gap)


def _rolling_full(cube, window_h):
    """Running `window_h`-hour sum along time, valid ONLY where a full window exists (t >= W-1); earlier
    rows are NaN. If T < W the whole thing is NaN. `cube` may be [T] or [T, ...]."""
    cube = np.asarray(cube, float)
    T = cube.shape[0]
    w = int(window_h)
    out = np.full(cube.shape, np.nan)
    if T < w:
        return out
    cum = np.cumsum(cube, axis=0)
    out[w - 1] = cum[w - 1]
    if T > w:
        out[w:] = cum[w:] - cum[:-w]
    return out


def _nanmax(a):
    a = np.asarray(a, float)
    return float(np.nanmax(a)) if a.size and np.isfinite(a).any() else np.nan


def rainfall_metrics(precip_mm, times, lat, lon, track, land=None, radius_km=500.0,
                     windows_h=WINDOWS_H, heavy_mm_h=HEAVY_RAIN_MM_H, area_thresh_mm=AREA_THRESH_MM,
                     end_mask=None, footprint=None, swath=None):
    """Rainfall descriptors for ONE storm. `end_mask` (bool over T) restricts which hours may be a window
    END-time (lifetime: all True; episode: the episode hours) -- preceding hours are always included in
    the sums. Returns a flat dict of floats + coverage counters/flags."""
    precip_mm = np.clip(np.asarray(precip_mm, float), 0.0, None)
    times = pd.DatetimeIndex(pd.to_datetime(times))
    T = len(times)
    cov = hourly_coverage(times)
    if swath is None:
        swath = swath_mask(times, lat, lon, track, radius_km)
    if footprint is None:
        footprint = footprint_mask(times, lat, lon, track, radius_km, swath=swath)
    end_mask = np.ones(T, bool) if end_mask is None else np.asarray(end_mask, bool)
    areas = cell_areas_km2(lat, lon)

    fp_cube = precip_mm * footprint[None, :, :]          # accumulate all precip at footprint cells
    sw_cube = precip_mm * swath                          # moving-swath accumulation

    out = {}
    roll_fp = {}
    for w in windows_h:
        rfp = _rolling_full(fp_cube, w)
        rsw = _rolling_full(sw_cube, w)
        roll_fp[w] = rfp
        valid_end = end_mask & (np.arange(T) >= w - 1)
        out[f"max_{w}h_rain_mm"] = round(_nanmax(rfp[valid_end][:, footprint]), 2) if valid_end.any() else np.nan
        out[f"max_{w}h_rain_swath_mm"] = round(_nanmax(rsw[valid_end]), 2) if valid_end.any() else np.nan
        out[f"cov_{w}h"] = bool(valid_end.any())         # was a full W-hour window available in-window?

    # max 72 h over land (footprint ∩ land)
    if land is not None and np.asarray(land, bool).any():
        valid72 = end_mask & (np.arange(T) >= 71)
        fpland = footprint & np.asarray(land, bool)
        out["max_72h_rain_land_mm"] = (round(_nanmax(roll_fp[72][valid72][:, fpland]), 2)
                                       if valid72.any() and fpland.any() else np.nan)
        out["land_in_footprint"] = bool(fpland.any())
    else:
        out["max_72h_rain_land_mm"] = np.nan
        out["land_in_footprint"] = False if land is not None else None

    # max area receiving >= area_thresh in 72 h (cos-lat weighted), over valid end-times
    r72 = roll_fp[72]
    valid72 = end_mask & (np.arange(T) >= 71)
    if valid72.any():
        area_ge = np.array([float(areas[(r72[t] >= area_thresh_mm) & footprint].sum())
                            for t in np.nonzero(valid72)[0]])
        out[f"max_area_ge{int(area_thresh_mm)}mm_72h_km2"] = round(float(area_ge.max()), 1) if area_ge.size else np.nan
    else:
        out[f"max_area_ge{int(area_thresh_mm)}mm_72h_km2"] = np.nan

    # sustained heavy rainfall duration: footprint hourly max precip over the end-window hours
    in_win = end_mask.copy()
    if in_win.any():
        hourly_max = np.array([float(np.nanmax(fp_cube[t])) if footprint.any() else 0.0
                               for t in np.nonzero(in_win)[0]])
        heavy = hourly_max >= heavy_mm_h
        out["sustained_heavy_rain_hours"] = float(_max_run(heavy))
        out["total_heavy_rain_hours"] = float(int(heavy.sum()))
    else:
        out["sustained_heavy_rain_hours"] = np.nan
        out["total_heavy_rain_hours"] = np.nan

    out["n_hours"] = int(T)
    out["expected_hours"] = int(cov["expected_hours"])
    out["coverage_complete"] = bool(cov["coverage_complete"])
    out["max_gap_hours"] = round(float(cov["max_gap_hours"]), 1) if np.isfinite(cov["max_gap_hours"]) else np.nan
    out["n_footprint_cells"] = int(footprint.sum())
    out["any_footprint"] = bool(footprint.any())
    return out


def _max_run(flags):
    best = run = 0
    for f in np.asarray(flags, bool):
        run = run + 1 if f else 0
        best = max(best, run)
    return best
