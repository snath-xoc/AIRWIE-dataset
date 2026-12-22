# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
10 m wind-extreme diagnostics for the AIRWIE physical-impact layer (descriptive only).

Maths is reader-agnostic numpy (testable without GCS). The storm-following swath is the same per-hour
footprint convention as rainfall. Wind exceedance areas are INSTANTANEOUS (the max over time of the area
exceeding a speed at a single hour), which is the right notion for a passing wind field.

ERA5 LIMITATION (reported, not hidden): the 0.25 deg reanalysis UNDERESTIMATES the peak 10 m winds of
intense, small-core TCs (the eyewall is unresolved). These metrics are lower bounds, used only for the
RELATIVE ranking of candidates.

Task 3 corrections:
  * Grid-cell areas are the verified spherical areas from airwie.precip.cell_areas_km2 (cos-latitude).
  * The land mask must be aligned to the (lat, lon) grid -- asserted here.
  * MISSING LAND COVERAGE is distinguished from ZERO wind exceedance: if the box/footprint contains no
    land cells, land metrics are NaN with land_in_box=False -- never 0 (which would wrongly read as
    "no damaging wind on land").
  * Temporal and spatial completeness are reported.
"""

import numpy as np
import pandas as pd

from airwie.precip import cell_areas_km2, hourly_coverage, swath_mask

WIND_THRESHOLDS_MS = (17.0, 25.0, 33.0)   # gale / storm / hurricane-force
STRONG_WIND_MS = 17.0                     # "duration of strong winds near the TC" reporting threshold


def wind_metrics(u10, v10, times, lat, lon, track, land=None, radius_km=500.0,
                 thresholds_ms=WIND_THRESHOLDS_MS, strong_ms=STRONG_WIND_MS, precomputed_mask=None):
    """All 10 m wind descriptors for ONE storm. Returns a flat dict incl. completeness/coverage."""
    times = pd.DatetimeIndex(pd.to_datetime(times))
    lat = np.asarray(lat, float); lon = np.asarray(lon, float)
    u10 = np.asarray(u10, float); v10 = np.asarray(v10, float)
    if land is not None:
        land = np.asarray(land, bool)
        if land.shape != (len(lat), len(lon)):
            raise ValueError(f"land mask shape {land.shape} not aligned to grid {(len(lat), len(lon))}")
    mask = precomputed_mask if precomputed_mask is not None else swath_mask(times, lat, lon, track, radius_km)
    spd = np.sqrt(u10 ** 2 + v10 ** 2)
    spd_sw = np.where(mask, spd, np.nan)
    areas = cell_areas_km2(lat, lon)
    cov = hourly_coverage(times)
    land_in_box = bool(land is not None and land.any())

    out = {}
    T = spd.shape[0]
    have = T > 0 and mask.any()
    out["max_10m_wind_ms"] = round(float(np.nanmax(spd_sw)), 2) if have else np.nan
    # land wind: NaN if there is simply no land in the box (missing), distinct from 0 exceedance
    if have and land_in_box:
        land_sw = spd_sw[:, land]
        out["max_10m_wind_land_ms"] = round(float(np.nanmax(land_sw)), 2) if np.isfinite(land_sw).any() else np.nan
    else:
        out["max_10m_wind_land_ms"] = np.nan

    for thr in thresholds_ms:
        if have:
            per_hour = np.array([float(areas[(mask[t]) & (spd[t] >= thr)].sum()) for t in range(T)])
            out[f"max_area_gt{int(thr)}_ms_km2"] = round(float(per_hour.max()), 1) if per_hour.size else np.nan
        else:
            out[f"max_area_gt{int(thr)}_ms_km2"] = np.nan

    if have and land_in_box:
        per_hour_land33 = np.array([float(areas[(mask[t]) & land & (spd[t] >= 33.0)].sum()) for t in range(T)])
        out["max_land_area_gt33_ms_km2"] = round(float(per_hour_land33.max()), 1) if per_hour_land33.size else np.nan
    else:
        out["max_land_area_gt33_ms_km2"] = np.nan        # NaN = no land in box (not zero exceedance)

    if have:
        hourly_max = np.array([float(np.nanmax(spd_sw[t])) if mask[t].any() else 0.0 for t in range(T)])
        strong = hourly_max >= strong_ms
        out["strong_wind_hours"] = float(int(strong.sum()))
        out["sustained_strong_wind_hours"] = float(_max_run(strong))
    else:
        out["strong_wind_hours"] = np.nan
        out["sustained_strong_wind_hours"] = np.nan

    out["wind_n_hours"] = int(T)
    out["wind_expected_hours"] = int(cov["expected_hours"])
    out["wind_coverage_complete"] = bool(cov["coverage_complete"])
    out["land_in_box"] = land_in_box
    out["n_swath_cells_max"] = int(mask.reshape(T, -1).sum(axis=1).max()) if T else 0
    out["any_swath"] = bool(mask.any())
    return out


def _max_run(flags):
    best = run = 0
    for f in np.asarray(flags, bool):
        run = run + 1 if f else 0
        best = max(best, run)
    return best
