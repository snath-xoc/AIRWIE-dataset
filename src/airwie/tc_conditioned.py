# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
TC-CONDITIONED steering climatology (Checkpoint 3 addition).

The unconditional seasonal climatology (airwie.steering.climatological_steering) answers "is this
steering unusual for this location and date?". This module answers the more relevant question "is this
steering unusual **for a tropical cyclone** here and now?" by comparing the target storm's steering
against the steering experienced by OTHER historical TCs at a similar basin / location / season.

Reference matching for a target point (lat0, lon0, when, basin):
  * same ocean basin;
  * great-circle angular distance <= radius_deg (default 10 deg);
  * day-of-year within +/- doy_window (default 30), circular;
  * NOT the target storm, and NOT the target storm's year (leave-one-year-out for the diagnostic);
  * optionally within an intensity band (sensitivity only, off by default).

Statistical choices (reviewer's safeguards):
  * the climatological steering is a PER-STORM-weighted mean of the component vectors -- each reference
    storm contributes the mean of its own matched positions, then storms are averaged equally, so a
    long-lived TC with many 6-hourly points does not dominate;
  * zonal and meridional components are averaged separately (never magnitudes or directions);
  * n_storms and n_years are reported, not only the 6-hourly sample count;
  * uncertainty is a STORM-LEVEL bootstrap (resample reference storms with replacement);
  * the matching radius is never silently widened -- `insufficient` is flagged instead;
  * if the climatological steering vector is weak (|V| < weak_vector_ms), the directional projection is
    flagged unreliable rather than dividing by a near-zero magnitude.

This module operates on a precomputed reference table (sid, season, basin, time, lat, lon, wind_kt,
steer_u, steer_v) built once by scripts/build_tc_steering_reference.py; it does no ERA5 I/O itself.
"""

import numpy as np
import pandas as pd

from airwie.tc_tracker import KM_PER_DEG, haversine_km

WEAK_VECTOR_MS = 1.0
MIN_REFERENCE_STORMS = 5          # below this the estimate is flagged insufficient (never auto-widened)


def _doy(times):
    return pd.DatetimeIndex(times).dayofyear.to_numpy()


def _circular_doy_distance(d1, d2):
    a = np.abs(d1 - d2)
    return np.minimum(a, 366 - a)


def match_reference(ref_table, lat0, lon0, when, basin, exclude_sid=None, exclude_year=None,
                    radius_deg=10.0, doy_window=30, intensity_kt=None, intensity_tol=None):
    """Return the subset of ref_table matching a target point (no silent radius widening)."""
    r = ref_table
    m = (r["basin"] == basin)
    if exclude_sid is not None:
        m &= (r["sid"] != exclude_sid)
    if exclude_year is not None:
        m &= (r["season"] != exclude_year)
    sub = r[m]
    if len(sub) == 0:
        return sub
    d = haversine_km(lat0, lon0, sub["lat"].to_numpy(), sub["lon"].to_numpy())
    within = d <= radius_deg * KM_PER_DEG
    doyd = _circular_doy_distance(_doy(sub["time"]), pd.Timestamp(when).dayofyear)
    within &= doyd <= doy_window
    if intensity_kt is not None and intensity_tol is not None and "wind_kt" in sub:
        within &= np.abs(sub["wind_kt"].to_numpy() - intensity_kt) <= intensity_tol
    return sub[within]


def _per_storm_means(matched):
    """Mean (u, v) per reference storm -> arrays over storms (so storms weight equally)."""
    g = matched.groupby("sid").agg(u=("steer_u", "mean"), v=("steer_v", "mean"),
                                   season=("season", "first"), n=("steer_u", "size"))
    return g


def tc_conditioned_climatology(ref_table, lat0, lon0, when, basin, exclude_sid=None, exclude_year=None,
                               radius_deg=10.0, doy_window=30, intensity_kt=None, intensity_tol=None,
                               n_boot=500, seed=0):
    """
    Per-storm-weighted TC-conditioned climatological steering vector at a target point, with a
    storm-level bootstrap. Returns a dict with clim_u/clim_v, counts, and bootstrap spread of (u, v).
    """
    matched = match_reference(ref_table, lat0, lon0, when, basin, exclude_sid, exclude_year,
                              radius_deg, doy_window, intensity_kt, intensity_tol)
    if len(matched) == 0:
        return dict(clim_u=np.nan, clim_v=np.nan, n_storms=0, n_years=0, n_samples=0,
                    insufficient=True, boot_u_std=np.nan, boot_v_std=np.nan)
    g = _per_storm_means(matched)
    su, sv = g["u"].to_numpy(), g["v"].to_numpy()
    clim_u, clim_v = float(su.mean()), float(sv.mean())
    n_storms = int(len(g)); n_years = int(g["season"].nunique()); n_samples = int(g["n"].sum())

    rng = np.random.default_rng(seed)
    bu, bv = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_storms, n_storms)        # resample STORMS with replacement
        bu[b], bv[b] = su[idx].mean(), sv[idx].mean()
    return dict(clim_u=clim_u, clim_v=clim_v, n_storms=n_storms, n_years=n_years, n_samples=n_samples,
                insufficient=bool(n_storms < MIN_REFERENCE_STORMS),
                boot_u_std=float(bu.std(ddof=1)) if n_boot > 1 else np.nan,
                boot_v_std=float(bv.std(ddof=1)) if n_boot > 1 else np.nan,
                _boot_u=bu, _boot_v=bv)


def conditioned_anomaly(u_event, v_event, clim):
    """
    TC-conditioned anomaly dVs,TC = V_event - V_clim,TC, its magnitude, and the projection onto the
    climatological TC-conditioned steering DIRECTION. Projection is flagged unreliable (NaN) if the
    climatological vector is weak. Includes a storm-level bootstrap CI on the projection when the
    climatology dict carries the bootstrap draws.
    """
    cu, cv = clim.get("clim_u", np.nan), clim.get("clim_v", np.nan)
    if not np.isfinite(cu):
        return dict(anom_u=np.nan, anom_v=np.nan, anom_mag=np.nan, proj=np.nan,
                    proj_reliable=False, proj_boot_std=np.nan)
    au, av = u_event - cu, v_event - cv
    mag = float(np.hypot(au, av))
    cmag = float(np.hypot(cu, cv))
    reliable = cmag >= WEAK_VECTOR_MS
    if reliable:
        chu, chv = cu / cmag, cv / cmag
        proj = float(au * chu + av * chv)
    else:
        proj = np.nan
    proj_boot_std = np.nan
    if reliable and "_boot_u" in clim:
        bu, bv = clim["_boot_u"], clim["_boot_v"]
        bmag = np.hypot(bu, bv)
        ok = bmag >= WEAK_VECTOR_MS
        if ok.any():
            pau, pav = u_event - bu[ok], v_event - bv[ok]
            pproj = (pau * bu[ok] + pav * bv[ok]) / bmag[ok]
            proj_boot_std = float(pproj.std(ddof=1)) if ok.sum() > 1 else np.nan
    return dict(anom_u=round(au, 3), anom_v=round(av, 3), anom_mag=round(mag, 3),
                proj=round(proj, 3) if np.isfinite(proj) else np.nan, proj_reliable=bool(reliable),
                proj_boot_std=round(proj_boot_std, 3) if np.isfinite(proj_boot_std) else np.nan)
