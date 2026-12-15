# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Baseline diagnostics (AIRWIE plan Tasks 1-3): instrument the UNCHANGED detector so we can see *why*
it accepts or rejects a storm point, and assemble per-timestep tables joining detection, blocking,
steering and translation. Nothing here changes a threshold -- it only reports.

`diagnose_detection_at` re-evaluates the five detection gates (local MSLP minimum; closed contour;
10 m wind; 850 hPa vorticity; warm core) at the nearest local minimum to an observed position and
records which gate fails first, mirroring `tc_tracker.detect_candidates` exactly.
"""

import numpy as np
import pandas as pd

from airwie.blocking_tracker import block_proximity
from airwie.steering import steering_from_fields
from airwie.tc_tracker import (KM_PER_DEG, box_values, haversine_km,
                               relative_vorticity, ring_values)

GATES = ["mslp", "closed_contour", "wind", "vorticity", "warm_core"]


def diagnose_detection_at(fields, grid, lat0, lon0, cfg, search_deg=5.0):
    """
    Find the nearest local MSLP minimum to (lat0, lon0) within search_deg and evaluate every detection
    gate at it. Returns a dict with the candidate position, separation, each gate's value + pass flag,
    `detected` (all gates pass) and `first_fail` (the first failing gate, or "" if detected / "no_local_min").
    """
    from scipy import ndimage
    mslp = fields["mslp"]
    k_lat = int(round(cfg["min_filter_deg"] / abs(grid.dlat))) | 1
    k_lon = int(round(cfg["min_filter_deg"] / grid.dlon)) | 1
    mn = ndimage.minimum_filter(mslp, size=(k_lat, k_lon), mode=("nearest", "wrap"))
    iys, ixs = np.nonzero(mslp == mn)
    if len(iys) == 0:
        return dict(first_fail="no_local_min", detected=False, sep_km=np.nan)
    la_c, lo_c = grid.lat[iys], grid.lon[ixs]
    d = haversine_km(lat0, lon0, la_c, (lo_c + 180) % 360 - 180)
    within = d <= search_deg * KM_PER_DEG
    if not within.any():
        return dict(first_fail="no_local_min", detected=False, sep_km=float(d.min()))
    k = int(np.argmin(np.where(within, d, np.inf)))
    iy, ix = iys[k], ixs[k]
    la, lo, p0 = grid.lat[iy], grid.lon[ix], float(mslp[iy, ix])

    wind10 = np.hypot(fields["u10"], fields["v10"])
    vort = relative_vorticity(fields["u850"], fields["v850"], grid) * np.sign(grid.lat)[:, None]
    thick = fields["z300"] - fields["z500"]

    ring = ring_values(mslp, grid, la, lo, cfg["closed_contour_radius_deg"])
    closed_frac = float(np.mean(ring >= p0 + cfg["closed_contour_hpa"])) if len(ring) >= 8 else np.nan
    vmax = float(box_values(wind10, grid, la, lo, cfg["wind_radius_deg"]).max())
    zeta = float(box_values(vort, grid, la, lo, cfg["vort_radius_deg"]).max())
    core = float(box_values(thick, grid, la, lo, 1.0).max())
    rv = ring_values(thick, grid, la, lo, cfg["warm_core_radius_deg"])
    dphi = float(core - rv.mean()) if len(rv) >= 8 else np.nan

    passed = dict(
        mslp=(p0 < cfg["mslp_max_hpa"]) and (abs(la) <= cfg["lat_band"]),
        closed_contour=(not np.isnan(closed_frac)) and (closed_frac >= cfg["closed_contour_frac"]),
        wind=vmax >= cfg["cand_wind_min_ms"],
        vorticity=zeta >= cfg["vort_min"],
        warm_core=(not cfg["warm_core"]) or ((not np.isnan(dphi)) and dphi >= cfg["warm_core_dphi"]),
    )
    first_fail = next((g for g in GATES if not passed[g]), "")
    return dict(
        cand_lat=float(la), cand_lon=float((lo + 180) % 360 - 180), sep_km=float(d[k]),
        mslp_hpa=p0, closed_frac=closed_frac, vmax_ms=vmax, vort850=zeta, dphi_warm=dphi,
        pass_mslp=passed["mslp"], pass_closed_contour=passed["closed_contour"], pass_wind=passed["wind"],
        pass_vorticity=passed["vorticity"], pass_warm_core=passed["warm_core"],
        detected=all(passed.values()), first_fail=first_fail,
    )


MS_PER_KMH = 1.0 / 3.6


def _bearing_to_uv(speed_ms, bearing_deg):
    """Meteorological bearing (towards, deg from N) + speed -> (u east, v north) in the same units."""
    if not np.isfinite(speed_ms) or not np.isfinite(bearing_deg):
        return np.nan, np.nan
    b = np.radians(bearing_deg)
    return speed_ms * np.sin(b), speed_ms * np.cos(b)


def per_timestep_diagnostics(ds, ref_track, cfg, bcfg, block_ids=None, day_times=None, blk_lat=None,
                             blk_lon=None, step_hours=6, anomaly=False, clim_years=(1991, 2020),
                             doy_window=2, leave_one_out=True, preinteraction_points=4):
    """
    One row per 6-hourly observed track point joining: IBTrACS state; instrumented detection (nearest
    candidate + first failing gate); environmental steering vector (u,v,|V|, m/s); observed TC
    translation VECTOR (u,v,|V| in m/s + bearing); the steering-minus-translation RESIDUAL (u,v,|r| and
    the angle between steering and translation); nearest active block distance/id; and -- when
    anomaly=True -- the leave-one-year-out climatological steering, the steering anomaly, and its
    projection S_parallel onto the climatological-steering and pre-interaction-motion directions.

    The residual tests the reviewer's prerequisite: whether the diagnosed environmental steering is
    consistent with the observed TC translation (a TC moves ~ with steering plus a ~1-2 m/s beta drift,
    so a small residual validates the steering fields; a large one flags a steering-calculation problem).
    """
    from airwie.era5_io import read_steering_inputs, read_step_fields
    from airwie.steering import _unit, climatological_steering
    from airwie.tc_motion import translation_velocity

    ref = ref_track.sort_values("time").reset_index(drop=True)
    ref6 = ref[pd.DatetimeIndex(ref["time"]).hour % step_hours == 0].reset_index(drop=True)
    if len(ref6) < 2:
        ref6 = ref.copy()
    ref6 = translation_velocity(ref6)

    pu = pv = np.nan
    if anomaly:
        pre = ref6["trans_bearing"].dropna().head(preinteraction_points)
        if len(pre):
            pu, pv = _unit(np.sin(np.radians(pre)).mean(), np.cos(np.radians(pre)).mean())

    rows = []
    for _, p in ref6.iterrows():
        fields, grid = read_step_fields(ds, p["time"], cfg)
        det = diagnose_detection_at(fields, grid, p["lat"], p["lon"], cfg)
        arrs, wg, lon_w = read_steering_inputs(ds, p["time"], p["lat"], p["lon"])
        us, vs = steering_from_fields(arrs["u850"], arrs["v850"], arrs["u200"], arrs["v200"], wg, p["lat"], lon_w, bcfg)
        tmag_ms = float(p["trans_speed_kmh"]) * MS_PER_KMH if pd.notna(p["trans_speed_kmh"]) else np.nan
        tu, tv = _bearing_to_uv(tmag_ms, p["trans_bearing"])
        ru, rv = (us - tu, vs - tv) if np.isfinite(tu) else (np.nan, np.nan)
        rmag = float(np.hypot(ru, rv)) if np.isfinite(ru) else np.nan
        ang = _angle_between(us, vs, tu, tv)
        bdist, bid = (np.nan, 0)
        if block_ids is not None:
            di = pd.DatetimeIndex(day_times).get_indexer([p["time"]], method="nearest")[0]
            bdist, bid = block_proximity(block_ids[di], blk_lat, blk_lon, p["lat"], p["lon"])
        row = dict(
            time=p["time"], ib_lat=p["lat"], ib_lon=p["lon"], ib_wind_kt=p.get("wind_kt", np.nan),
            ib_mslp_hpa=p.get("mslp_hpa", np.nan), nature=p.get("nature", ""),
            detected=det.get("detected", False), first_fail=det.get("first_fail", ""),
            cand_sep_km=round(det.get("sep_km", np.nan), 1) if pd.notna(det.get("sep_km", np.nan)) else np.nan,
            cand_mslp_hpa=round(det.get("mslp_hpa", np.nan), 1) if "mslp_hpa" in det else np.nan,
            cand_vmax_ms=round(det.get("vmax_ms", np.nan), 1) if "vmax_ms" in det else np.nan,
            cand_closed_frac=round(det.get("closed_frac", np.nan), 2) if "closed_frac" in det else np.nan,
            cand_dphi_warm=round(det.get("dphi_warm", np.nan), 1) if "dphi_warm" in det else np.nan,
            steer_u_ms=round(us, 2), steer_v_ms=round(vs, 2), steer_mag_ms=round(float(np.hypot(us, vs)), 2),
            trans_u_ms=round(tu, 2) if np.isfinite(tu) else np.nan, trans_v_ms=round(tv, 2) if np.isfinite(tv) else np.nan,
            trans_mag_ms=round(tmag_ms, 2) if np.isfinite(tmag_ms) else np.nan,
            trans_bearing_deg=round(float(p["trans_bearing"]), 1) if pd.notna(p["trans_bearing"]) else np.nan,
            trans_speed_kmh=round(float(p["trans_speed_kmh"]), 2) if pd.notna(p["trans_speed_kmh"]) else np.nan,
            steer_minus_trans_u_ms=round(ru, 2) if np.isfinite(ru) else np.nan,
            steer_minus_trans_v_ms=round(rv, 2) if np.isfinite(rv) else np.nan,
            steer_trans_residual_ms=round(rmag, 2) if np.isfinite(rmag) else np.nan,
            steer_trans_angle_deg=round(ang, 1) if np.isfinite(ang) else np.nan,
            block_dist_km=round(bdist, 0) if np.isfinite(bdist) else np.nan, block_id=int(bid),
        )
        if anomaly:
            uc, vc, n = climatological_steering(ds, p["lat"], p["lon"], p["time"], clim_years, bcfg, doy_window,
                                                exclude_year=pd.Timestamp(p["time"]).year if leave_one_out else None)
            au, av = us - uc, vs - vc
            chu, chv = _unit(uc, vc)
            s_clim = au * chu + av * chv if np.isfinite(chu) else np.nan
            s_pre = au * pu + av * pv if np.isfinite(pu) else np.nan
            row.update(clim_u_ms=round(uc, 2), clim_v_ms=round(vc, 2), clim_mag_ms=round(float(np.hypot(uc, vc)), 2),
                       clim_n=n, anom_u_ms=round(au, 2), anom_v_ms=round(av, 2),
                       anom_mag_ms=round(float(np.hypot(au, av)), 2),
                       s_parallel_clim_ms=round(float(s_clim), 2) if np.isfinite(s_clim) else np.nan,
                       s_parallel_preint_ms=round(float(s_pre), 2) if np.isfinite(s_pre) else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def _angle_between(u1, v1, u2, v2):
    """Smallest unsigned angle (deg) between vectors (u1,v1) and (u2,v2); NaN if either is ~zero."""
    m1, m2 = np.hypot(u1, v1), np.hypot(u2, v2)
    if m1 < 1e-6 or m2 < 1e-6 or not np.isfinite(m1) or not np.isfinite(m2):
        return np.nan
    c = np.clip((u1 * u2 + v1 * v2) / (m1 * m2), -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def block_object_summary(events, block_ids, day_times, blk_lat, blk_lon, ref_track, radius_km):
    """
    For each detected blocking object, its metadata plus its relationship to the storm: minimum
    TC-block distance and when, and the number of (unbuffered) days the storm is within radius_km.
    Clarifies nearest_block_days vs buffered_block_days (see the returned 'note').
    """
    if events is None or len(events) == 0:
        return pd.DataFrame()
    day_times = pd.DatetimeIndex(day_times)
    ref = ref_track.sort_values("time")
    tpos = pd.DatetimeIndex(ref["time"])
    rows = []
    for _, ev in events.iterrows():
        bid = int(ev["block_id"])
        min_d, min_t, prox_days = np.inf, None, 0
        for di, day in enumerate(day_times):
            mask = block_ids[di] == bid
            if not mask.any():
                continue
            k = int(np.argmin(np.abs(tpos.values - np.datetime64(day))))
            d, _ = block_proximity((block_ids[di] == bid).astype(int) * bid, blk_lat, blk_lon,
                                   ref["lat"].iloc[k], ref["lon"].iloc[k])
            if d < min_d:
                min_d, min_t = d, day
            if d <= radius_km:
                prox_days += 1
        rows.append(dict(
            block_id=bid, start=ev["start"], end=ev["end"], duration_days=int(ev["duration_days"]),
            centroid_lat=round(float(ev["centroid_lat"]), 1), centroid_lon=round(float(ev["centroid_lon"]), 1),
            peak_area_km2=float(ev["peak_area_km2"]), max_zscore=round(float(ev.get("max_zscore", np.nan)), 2),
            min_tc_block_km=round(min_d, 0) if np.isfinite(min_d) else np.nan,
            min_dist_time=min_t, days_within_radius=prox_days,
            note="days_within_radius counts block-active days with the storm inside radius_km; the "
                 "baseline's buffered_block_days additionally pads the storm window by +/-buffer_days.",
        ))
    return pd.DataFrame(rows)
