# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Regional ARCO-ERA5 extraction for the physical-impact layer: hourly precipitation and 10 m winds in a
box around one storm's track. This is the ONLY GCS-touching part of the rainfall/wind layer, kept thin
and separate -- airwie.precip / airwie.wind operate on the numpy cubes it returns and are tested without
it (GCS is blocked in the dev sandbox).

Task 2 corrections:
  * The box padding is DERIVED FROM THE SWATH RADIUS: radius/111.32 deg in latitude, and
    radius/(111.32*cos(lat)) deg in longitude so the zonal span is correct at high latitude; longitudes
    stay on a continuous branch so a box straddling the 0/360 seam or the dateline is a small rectangle.
  * box_contains_footprint() verifies the extracted box fully contains the requested storm-following
    footprint (every track point +/- radius).
  * verify_precip_convention() checks the ARCO precip variable, its units and non-negativity against the
    live store (run on the VM); _read_box validates hourly timestamp continuity and returns coverage.

The ARCO precip variable is assumed to be ``total_precipitation`` (metres, hourly accumulation); edit
PRECIP_VAR if a store-inspect shows otherwise (mirrors the era5_io VARS caveat).
"""

import numpy as np
import pandas as pd

from airwie.era5_io import VARS
from airwie.precip import hourly_coverage
from airwie.tc_tracker import Grid

PRECIP_VAR = "total_precipitation"
M_TO_MM = 1000.0
KM_PER_DEG = 111.32
MIN_COS = 0.2                 # clamp cos(lat) so the zonal pad stays finite near the poles


def _unwrap(lon):
    lon = np.asarray(lon, float) % 360.0
    for i in range(1, len(lon)):
        lon[i] -= 360.0 * np.round((lon[i] - lon[i - 1]) / 360.0)
    return lon


def swath_box(track, radius_km, margin_deg=0.5, lat_col="lat", lon_col="lon"):
    """Bounding box that fully contains the storm-following footprint (track +/- radius_km), with padding
    derived from the radius and cos-latitude longitude scaling. Returns (lat_min, lat_max, lon_min,
    lon_max); longitudes are on a continuous branch (may exceed 360 or be < 0)."""
    lat = np.asarray(track[lat_col], float)
    lon_u = _unwrap(np.asarray(track[lon_col], float))
    pad_lat = radius_km / KM_PER_DEG + margin_deg
    cos_lat = max(np.cos(np.radians(min(abs(lat.min()), abs(lat.max()), 89.0))), MIN_COS)
    # worst-case (largest) zonal pad uses the highest-latitude track point
    cos_min = max(np.cos(np.radians(min(np.abs(lat).max(), 89.0))), MIN_COS)
    pad_lon = radius_km / (KM_PER_DEG * cos_min) + margin_deg
    return (float(lat.min()) - pad_lat, float(lat.max()) + pad_lat,
            float(lon_u.min()) - pad_lon, float(lon_u.max()) + pad_lon)


# backward-compatible alias used by older callers (pad is then a fixed degree pad)
def track_box(track, pad_deg=1.0, lat_col="lat", lon_col="lon"):
    lat = np.asarray(track[lat_col], float)
    lon_u = _unwrap(np.asarray(track[lon_col], float))
    return (float(lat.min()) - pad_deg, float(lat.max()) + pad_deg,
            float(lon_u.min()) - pad_deg, float(lon_u.max()) + pad_deg)


def box_contains_footprint(box, track, radius_km, lat_col="lat", lon_col="lon"):
    """True iff every track point's radius_km disc fits inside `box` (lat_min, lat_max, lon_min, lon_max)
    on the box's longitude branch. Returns (ok, detail)."""
    lat_min, lat_max, lon_min, lon_max = box
    lat = np.asarray(track[lat_col], float)
    lon_u = _unwrap(np.asarray(track[lon_col], float))
    # align track longitudes onto the box branch
    mid = (lon_min + lon_max) / 2.0
    lon_u = lon_u - 360.0 * np.round((lon_u - mid) / 360.0)
    dlat = radius_km / KM_PER_DEG
    cos = np.clip(np.cos(np.radians(lat)), MIN_COS, None)
    dlon = radius_km / (KM_PER_DEG * cos)
    ok = bool((lat - dlat >= lat_min - 1e-6).all() and (lat + dlat <= lat_max + 1e-6).all()
              and (lon_u - dlon >= lon_min - 1e-6).all() and (lon_u + dlon <= lon_max + 1e-6).all())
    return ok, dict(lat_span=(float(lat_min), float(lat_max)), lon_span=(float(lon_min), float(lon_max)),
                    radius_km=float(radius_km))


def verify_precip_convention(ds, precip_var=PRECIP_VAR, n_sample=200):
    """Check the ARCO precip variable against the live store: presence, units attribute, non-negativity
    and plausible hourly magnitude. Returns a dict (run this once on the VM before a full extraction)."""
    info = dict(variable=precip_var, present=precip_var in ds.variables)
    if not info["present"]:
        info["note"] = f"'{precip_var}' not in store -- edit era5_impacts.PRECIP_VAR"
        return info
    da = ds[precip_var]
    info["units"] = str(da.attrs.get("units", "unknown"))
    try:
        sample = np.asarray(da.isel(time=slice(0, 1)).values, float).ravel()
        sample = sample[np.isfinite(sample)][:n_sample]
        info["min"] = float(np.min(sample)) if sample.size else np.nan
        info["max"] = float(np.max(sample)) if sample.size else np.nan
        info["nonnegative"] = bool(sample.size and np.all(sample >= -1e-9))
        # metres/hour accumulation -> a single hour rarely exceeds ~0.1 m; flag if it looks like mm
        info["looks_like_metres"] = bool(sample.size and np.nanmax(sample) < 1.0)
    except Exception as exc:
        info["sample_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _box_index(ds, lat_min, lat_max, lon_min, lon_max):
    la, lo = ds["latitude"].values, ds["longitude"].values
    g = Grid(la, lo)
    rows = np.nonzero((la >= min(lat_min, lat_max)) & (la <= max(lat_min, lat_max)))[0]
    if len(rows) == 0:
        rows = np.array([int(g.iy((lat_min + lat_max) / 2.0))])
    ix0 = int(g.ix(lon_min))
    span = int(np.ceil((lon_max - lon_min) / g.dlon)) + 1
    xs_cont = ix0 + np.arange(span)
    lon_sub = lo[0] + g.dlon * xs_cont
    return rows, xs_cont, la[rows], lon_sub


def _read_box(ds, varname, t0, t1, lat_min, lat_max, lon_min, lon_max):
    rows, xs_cont, lat_sub, lon_sub = _box_index(ds, lat_min, lat_max, lon_min, lon_max)
    g = Grid(ds["latitude"].values, ds["longitude"].values)
    tt = pd.DatetimeIndex(ds["time"].values)
    keep = np.nonzero((tt >= pd.Timestamp(t0)) & (tt <= pd.Timestamp(t1)))[0]
    sub = ds[varname].isel(time=keep, latitude=rows, longitude=xs_cont % g.nlon)
    return np.asarray(sub.values, np.float32), pd.DatetimeIndex(tt[keep]), lat_sub, lon_sub


def precip_box(ds, t0, t1, lat_min, lat_max, lon_min, lon_max):
    """Hourly precip in MM. Returns (precip_mm[t, y, x], times, lat, lon). Validates hourly continuity and
    unit magnitude; a gap or an implausible magnitude is flagged via a Runtimewarn-style print, not a
    silent pass (callers also see coverage via airwie.precip.hourly_coverage)."""
    arr, times, lat, lon = _read_box(ds, PRECIP_VAR, t0, t1, lat_min, lat_max, lon_min, lon_max)
    cov = hourly_coverage(times)
    if not cov["coverage_complete"]:
        print(f"[era5_impacts] WARNING: precip box not hourly-continuous "
              f"(n={cov['n_hours']} expected={cov['expected_hours']} max_gap={cov['max_gap_hours']}h)", flush=True)
    mm = np.clip(arr * M_TO_MM, 0.0, None)
    if np.isfinite(mm).any() and np.nanmax(mm) > 1000.0:     # >1 m in one hour -> wrong units/convention
        print(f"[era5_impacts] WARNING: hourly precip max {np.nanmax(mm):.1f} mm looks too large -- "
              "check PRECIP_VAR units (expected metres/hour).", flush=True)
    return mm, times, lat, lon


def wind_box(ds, t0, t1, lat_min, lat_max, lon_min, lon_max):
    """Hourly 10 m u/v. Returns (u10[t, y, x], v10[t, y, x], times, lat, lon)."""
    u, times, lat, lon = _read_box(ds, VARS["u10"], t0, t1, lat_min, lat_max, lon_min, lon_max)
    v, _, _, _ = _read_box(ds, VARS["v10"], t0, t1, lat_min, lat_max, lon_min, lon_max)
    return u, v, times, lat, lon


class Era5BoxReader:
    """Thin adapter over an open ARCO-ERA5 dataset. A test passes a stand-in with the same precip_box /
    wind_box signatures over synthetic cubes."""

    def __init__(self, ds):
        self.ds = ds

    def precip_box(self, t0, t1, box):
        return precip_box(self.ds, t0, t1, *box)

    def wind_box(self, t0, t1, box):
        return wind_box(self.ds, t0, t1, *box)
