# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Environmental steering-flow diagnostics.

Hassanzadeh-style pressure-weighted steering flow (Hassanzadeh et al. 2020, Eq. 1-2, after Lee et
al. 2018):

    u_s = 0.8 * u850 + 0.2 * u200
    v_s = 0.8 * v850 + 0.2 * v200

averaged over a disc of radius steer_radius_deg (default 5 deg) around the TC centre. Averaging a
(roughly) axisymmetric vortex over a disc cancels its own rotational wind to leading order, leaving
the environmental flow that steers it.

NOTE (Phase 4.1 audit item): `box_values` (airwie.tc_tracker) selects grid points by great-circle
distance <= radius, i.e. a genuine spherical *disc*, not an unweighted lat/lon rectangle, and is
dateline-safe. The disc mean here is an unweighted mean over those points; an area/cos-lat weighting
is a possible refinement but is not applied, to preserve the original behaviour exactly.

Steering *anomalies* (event steering minus a day-of-year steering climatology) and the separation of
steering from actual TC translation are Checkpoint-3 work and live in airwie.tc_motion; this module
provides only the instantaneous environmental steering vector that both the original stall criterion
and the later anomaly diagnostics build on.
"""

import numpy as np
import pandas as pd

from airwie.blocking_tracker import DEFAULT_BLOCK_CFG
from airwie.tc_tracker import KM_PER_DEG, box_values, haversine_km


def steering_from_fields(u850, v850, u200, v200, grid, lat0, lon0, cfg=DEFAULT_BLOCK_CFG):
    """Disc-mean steering wind (u, v) at (lat0, lon0). Inputs are 2-D (lat, lon) arrays on `grid`."""
    r = cfg["steer_radius_deg"]
    u = cfg["steer_w850"] * box_values(u850, grid, lat0, lon0, r) + cfg["steer_w200"] * box_values(u200, grid, lat0, lon0, r)
    v = cfg["steer_w850"] * box_values(v850, grid, lat0, lon0, r) + cfg["steer_w200"] * box_values(v200, grid, lat0, lon0, r)
    return float(u.mean()), float(v.mean())


def steering_speed_direction(u, v):
    """(speed m/s, meteorological direction the flow is heading TOWARDS, degrees from north)."""
    speed = float(np.hypot(u, v))
    bearing = float((np.degrees(np.arctan2(u, v))) % 360.0)   # atan2(east, north)
    return speed, bearing


# --------------------------------------------------------------------------- steering climatology
# Checkpoint 3: steering ANOMALIES and their projection onto the climatologically expected direction
# of motion (reviewer's S_parallel = dVs . Vhat_clim). "Expected direction of motion" is not directly
# observable; it is proxied here by the direction of the CLIMATOLOGICAL steering flow at the storm's
# location/day-of-year (a TC moves approximately with its steering), and we ALSO report the projection
# onto the storm's observed PRE-INTERACTION motion direction as an independent cross-check. Both proxies
# are reported so the choice is transparent (AIRWIE principle 7).

def _disc_mask(wg, lat0, lon0, radius_deg):
    LA, LO = np.meshgrid(wg.lat, wg.lon, indexing="ij")
    return haversine_km(lat0, lon0, LA, LO) <= radius_deg * KM_PER_DEG


def disc_mean_series(arrs_t, wg, lat0, lon0, cfg=DEFAULT_BLOCK_CFG):
    """Per-time disc-mean steering (u[t], v[t]) from (ntime, ny, nx) window arrays (one shared disc mask)."""
    mask = _disc_mask(wg, lat0, lon0, cfg["steer_radius_deg"])

    def dm(f):
        return f[:, mask].mean(axis=1)

    u = cfg["steer_w850"] * dm(arrs_t["u850"]) + cfg["steer_w200"] * dm(arrs_t["u200"])
    v = cfg["steer_w850"] * dm(arrs_t["v850"]) + cfg["steer_w200"] * dm(arrs_t["v200"])
    return u, v


def _clim_target_times(when, clim_years, doy_window, hour, exclude_year, valid_start, valid_stop):
    when = pd.Timestamp(when)
    out = []
    for yr in range(clim_years[0], clim_years[1] + 1):
        if exclude_year is not None and yr == exclude_year:
            continue
        try:
            base = pd.Timestamp(year=yr, month=when.month, day=when.day, hour=hour)
        except ValueError:          # e.g. 29 Feb in a non-leap year
            base = pd.Timestamp(year=yr, month=when.month, day=28, hour=hour)
        for dd in range(-doy_window, doy_window + 1):
            t = base + pd.Timedelta(days=dd)
            if valid_start <= t <= valid_stop:
                out.append(t)
    return out


def climatological_steering(ds, lat0, lon0, when, clim_years=(1991, 2020), cfg=DEFAULT_BLOCK_CFG,
                            doy_window=2, exclude_year=None):
    """
    Mean environmental steering vector at (lat0, lon0) for the day-of-year of `when`, over clim_years
    (+/- doy_window days), from one batched ERA5 read. exclude_year supports leave-one-year-out.
    Returns (u_clim, v_clim, n_samples).
    """
    from airwie.era5_io import read_steering_window_times
    tvals = pd.DatetimeIndex(ds["time"].values)
    targets = _clim_target_times(when, clim_years, doy_window, pd.Timestamp(when).hour,
                                 exclude_year, tvals.min(), tvals.max())
    if not targets:
        return np.nan, np.nan, 0
    arrs, wg, lon_w = read_steering_window_times(ds, lat0, lon0, targets)
    u, v = disc_mean_series(arrs, wg, lat0, lon_w, cfg)
    return float(np.nanmean(u)), float(np.nanmean(v)), int(np.isfinite(u).sum())


def _unit(u, v):
    m = np.hypot(u, v)
    return (u / m, v / m) if m > 1e-9 else (np.nan, np.nan)


def steering_anomaly_for_track(ds, track, cfg=DEFAULT_BLOCK_CFG, clim_years=(1991, 2020),
                               doy_window=2, leave_one_out=True, preinteraction_points=4, step_hours=6):
    """
    Per 6-hourly track point: event steering, climatological steering, steering anomaly dVs, and the
    projection S_parallel of dVs onto (a) the climatological-steering direction and (b) the storm's
    pre-interaction mean motion direction. `track` needs time, lat, lon.
    """
    from airwie.era5_io import read_steering_inputs
    from airwie.tc_motion import translation_velocity

    g = track.sort_values("time").reset_index(drop=True)
    g6 = g[pd.DatetimeIndex(g["time"]).hour % step_hours == 0].reset_index(drop=True)
    if len(g6) < 2:
        g6 = g.copy()
    g6 = translation_velocity(g6)
    # pre-interaction motion direction: mean of the first N valid translation bearings
    pre = g6["trans_bearing"].dropna().head(preinteraction_points)
    if len(pre):
        pu, pv = _unit(np.sin(np.radians(pre)).mean(), np.cos(np.radians(pre)).mean())
    else:
        pu, pv = np.nan, np.nan

    rows = []
    for _, p in g6.iterrows():
        arrs, wg, lon_w = read_steering_inputs(ds, p["time"], p["lat"], p["lon"])
        ue, ve = steering_from_fields(arrs["u850"], arrs["v850"], arrs["u200"], arrs["v200"], wg, p["lat"], lon_w, cfg)
        uc, vc, n = climatological_steering(ds, p["lat"], p["lon"], p["time"], clim_years, cfg, doy_window,
                                            exclude_year=pd.Timestamp(p["time"]).year if leave_one_out else None)
        au, av = ue - uc, ve - vc
        ch_u, ch_v = _unit(uc, vc)                 # climatological steering direction (expected motion proxy)
        s_par_clim = au * ch_u + av * ch_v if np.isfinite(ch_u) else np.nan
        s_par_pre = au * pu + av * pv if np.isfinite(pu) else np.nan
        rows.append(dict(
            time=p["time"], lat=p["lat"], lon=p["lon"],
            steer_u=round(ue, 3), steer_v=round(ve, 3), steer_mag=round(float(np.hypot(ue, ve)), 3),
            clim_u=round(uc, 3), clim_v=round(vc, 3), clim_mag=round(float(np.hypot(uc, vc)), 3), clim_n=n,
            anom_u=round(au, 3), anom_v=round(av, 3), anom_mag=round(float(np.hypot(au, av)), 3),
            s_parallel_clim=round(float(s_par_clim), 3) if np.isfinite(s_par_clim) else np.nan,
            s_parallel_preint=round(float(s_par_pre), 3) if np.isfinite(s_par_pre) else np.nan,
            trans_speed_kmh=round(float(p["trans_speed_kmh"]), 2) if pd.notna(p["trans_speed_kmh"]) else np.nan,
            trans_bearing=round(float(p["trans_bearing"]), 1) if pd.notna(p["trans_bearing"]) else np.nan,
        ))
    return pd.DataFrame(rows)
