# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Empirical physical-extreme labels for the AIRWIE impact layer.

Per the milestone: INITIALLY report continuous values and percentile ranks rather than introducing new
hard thresholds. So every "label" here is a value in [0, 1] -- the empirical percentile of that storm
within the historical TC-candidate population for the relevant metric -- not a boolean. A later review
decides whether/where to draw a line; nothing here changes the event selection.

Labels (all continuous percentile ranks, higher = more extreme among candidates):
  extreme_rainfall            -- max 72 h swath rainfall
  persistent_rainfall         -- mean of (max 120 h rainfall pct, sustained-heavy-rain-hours pct)
  extreme_wind_footprint      -- land area with >= 33 m/s (falls back to total >= 33 m/s area if no land)
  extreme_coastal_water_level -- max non-tidal residual pct; NaN where no gauge obs (NEVER 0 -> missing
                                 water level is not "no surge"; see airwie.coastal_water)
  compound_physical_extremes  -- mean of the available label percentiles above (coverage-aware, no cut)
"""

import numpy as np
import pandas as pd

RANK_METRICS = [
    "max_24h_rain_mm", "max_72h_rain_mm", "max_120h_rain_mm", "max_72h_rain_land_mm",
    "max_area_ge200mm_72h_km2", "sustained_heavy_rain_hours",
    "max_10m_wind_ms", "max_10m_wind_land_ms", "max_area_gt33_ms_km2", "max_land_area_gt33_ms_km2",
    "strong_wind_hours", "max_coastal_residual_m", "max_total_water_level_m",
]


def _pct(series):
    """Empirical percentile rank over the non-null values; NaN stays NaN (missing != low)."""
    v = pd.to_numeric(series, errors="coerce")
    return v.rank(pct=True)


def add_percentile_ranks(df, metrics=RANK_METRICS):
    e = df.copy()
    for m in metrics:
        if m in e.columns:
            e[m + "_pct"] = _pct(e[m]).round(4)
    return e


def _mean_available(cols):
    """Row-wise mean of the given columns, ignoring NaN; NaN only if all are NaN."""
    arr = np.vstack([pd.to_numeric(c, errors="coerce").to_numpy() for c in cols]).astype(float)
    with np.errstate(invalid="ignore"):
        m = np.nanmean(arr, axis=0)
    allnan = np.all(~np.isfinite(arr), axis=0)
    m = np.where(allnan, np.nan, m)
    return m


def add_impact_labels(df):
    """Attach the five continuous percentile labels. Expects the raw metric columns already present and
    percentile columns added by add_percentile_ranks (it calls it if they are missing)."""
    e = df.copy()
    if "max_72h_rain_mm_pct" not in e.columns:
        e = add_percentile_ranks(e)

    def col(name):
        return e[name] if name in e.columns else pd.Series(np.nan, index=e.index)

    e["extreme_rainfall"] = col("max_72h_rain_mm_pct").round(4)
    e["persistent_rainfall"] = np.round(
        _mean_available([col("max_120h_rain_mm_pct"), col("sustained_heavy_rain_hours_pct")]), 4)

    wind_fp = col("max_land_area_gt33_ms_km2_pct")
    wind_fp = wind_fp.where(wind_fp.notna(), col("max_area_gt33_ms_km2_pct"))
    e["extreme_wind_footprint"] = wind_fp.round(4)

    e["extreme_coastal_water_level"] = col("max_coastal_residual_m_pct").round(4)

    e["compound_physical_extremes"] = np.round(_mean_available([
        e["extreme_rainfall"], e["persistent_rainfall"],
        e["extreme_wind_footprint"], e["extreme_coastal_water_level"]]), 4)
    return e
