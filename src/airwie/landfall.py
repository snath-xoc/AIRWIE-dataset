# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Landfall / coastal, landward-deflection and intensity-evolution diagnostics for the AIRWIE diversity
layer, plus the physical-category labelling. All of this is computed from the IBTrACS track already in
the reference table (time, lat, lon, wind_kt) and the actual coastline (airwie.coastline). NO ERA5 is
read here; the physical episode classifier is NOT changed -- this only DESCRIBES the episode-qualified
candidates so the final set can be made diverse.

Conventions follow the rest of the package: durations are elapsed time between qualifying 6-hourly
timestamps (airwie.tc_motion.max_duration_below / sustained_run_mask), and bearings are (east, north)
unit vectors.
"""

import numpy as np
import pandas as pd

from airwie.blocking_enrichment import max_true_duration
from airwie.tc_motion import sustained_run_mask

COAST_RADIUS_KM = 200.0        # "near the coast" band
TS_WIND_KT = 34.0             # tropical-storm-strength threshold
RI_24H_KT = 30.0             # |24 h intensity change| flagged as an intensity transition
LANDWARD_COS = 0.5           # translation within 60 deg of the direction to the coast = landward
LANDWARD_MIN_HOURS = 12.0    # sustained landward motion needed to call it a landward deflection


def _bearing_unit(lat1, lon1, lat2, lon2):
    """(east, north) unit vector of the initial great-circle bearing from point 1 to point 2."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlon = np.radians(np.asarray(lon2) - np.asarray(lon1))
    y = np.sin(dlon) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dlon)
    th = np.arctan2(y, x)
    return np.sin(th), np.cos(th)


def _episode_mask(times, start, end):
    t = pd.DatetimeIndex(times)
    if start is None or end is None or pd.isna(pd.Timestamp(start)) or pd.isna(pd.Timestamp(end)):
        return np.zeros(len(t), bool)
    return np.asarray((t >= pd.Timestamp(start)) & (t <= pd.Timestamp(end)))


def coastal_landfall(g6, coast, episode_start, episode_end, stall_episode,
                     stall_speed_kmh, stall_min_hours, coast_radius_km=COAST_RADIUS_KM):
    """Landfall / coastal-proximity diagnostics for one storm."""
    t = pd.DatetimeIndex(g6["time"])
    lat = g6["lat"].to_numpy(float); lon = g6["lon"].to_numpy(float)
    dist = np.asarray(coast.distance_km(lat, lon), float)
    land = np.asarray(coast.is_land(lat, lon), bool)
    speed = g6["trans_speed_kmh"].to_numpy(float)
    stall_episode = np.asarray(stall_episode, bool)

    made = bool(land.any())
    lf_time = t[land][0] if made else None
    ep = _episode_mask(t, episode_start, episode_end)
    # episode timing relative to first landfall
    if not made:
        ep_vs_lf = "no_landfall"
    elif ep.any():
        es, ee = t[ep].min(), t[ep].max()
        ep_vs_lf = "before" if ee <= lf_time else ("after" if es >= lf_time else "during")
    else:
        ep_vs_lf = "unknown"
    near = dist <= coast_radius_km
    slow_near = (speed <= stall_speed_kmh) & near
    slow_near_hours = max_true_duration(slow_near, t)[0]
    post = (t >= lf_time) if made else np.zeros(len(t), bool)
    stall_after_landfall = bool(sustained_run_mask((speed <= stall_speed_kmh) & post, t, stall_min_hours).any())
    # THREE DISTINCT CONCEPTS kept separate (Task 4):
    #   coastal_setting        -- the interaction happened within the near-coast band (proximity only)
    #   made_landfall          -- the track centre actually crossed onto land at some point
    #   post_landfall_interaction -- the interaction EPISODE continued after the first landfall
    coastal_setting = bool((near & ep).any()) if ep.any() else bool(near.any())
    post_landfall_interaction = bool(made and ep.any() and (ep & (t >= lf_time)).any())
    return dict(
        made_landfall=made, first_landfall_time=str(lf_time) if lf_time is not None else None,
        min_dist_coast_km=round(float(np.nanmin(dist)), 0),
        episode_vs_landfall=ep_vs_lf,
        slow_within_200km_hours=round(float(slow_near_hours), 1),
        sustained_stall_after_landfall=stall_after_landfall,
        coastal_setting=coastal_setting,
        post_landfall_interaction=post_landfall_interaction,
        _dist=dist,                              # kept for the landward test (not written)
    )


def landward_deflection(g6, coast, episode_start, episode_end, stall_speed_kmh):
    """Did the storm's translation turn TOWARD the coastline during the episode (distinct from generic
    curvature)? Uses the observed translation vector and the bearing to the nearest coast; requires a net
    approach to the coast, so a storm merely curving out at sea is not counted as landward."""
    t = pd.DatetimeIndex(g6["time"])
    lat = g6["lat"].to_numpy(float); lon = g6["lon"].to_numpy(float)
    speed = g6["trans_speed_kmh"].to_numpy(float)
    bearing = g6["trans_bearing"].to_numpy(float)
    ep = _episode_mask(t, episode_start, episode_end)
    if not ep.any():
        return dict(landward_deflection=False, landward_motion_hours=0.0, approached_coast_km=np.nan,
                    landward_fraction=np.nan)
    # translation unit vector (east, north)
    tu_e, tu_n = np.sin(np.radians(bearing)), np.cos(np.radians(bearing))
    # direction to the nearest coast at each point
    ce = np.full(len(t), np.nan); cn = np.full(len(t), np.nan)
    for i in np.nonzero(ep)[0]:
        cla, clo = coast.nearest_coast(lat[i], lon[i])
        e, n = _bearing_unit(lat[i], lon[i], cla, clo)
        ce[i], cn[i] = e, n
    landward_cos = tu_e * ce + tu_n * cn
    moving = speed > stall_speed_kmh
    landward_pt = ep & moving & (landward_cos >= LANDWARD_COS)
    landward_hours = max_true_duration(landward_pt, t)[0]
    d = np.asarray(coast.distance_km(lat, lon), float)
    es_i, ee_i = np.nonzero(ep)[0][0], np.nonzero(ep)[0][-1]
    approached = float(d[es_i] - d[ee_i])                 # positive = got closer to the coast
    frac = float(np.nanmean(landward_cos[ep] >= LANDWARD_COS)) if ep.any() else np.nan
    is_landward = bool(landward_hours >= LANDWARD_MIN_HOURS and approached > 0)
    return dict(landward_deflection=is_landward, landward_motion_hours=round(float(landward_hours), 1),
                approached_coast_km=round(approached, 0), landward_fraction=round(frac, 2) if np.isfinite(frac) else np.nan)


def intensity_descriptors(g6, episode_start, episode_end, first_landfall_time, ts_wind_kt=TS_WIND_KT):
    """Intensity-evolution descriptors from the IBTrACS wind already in the reference table."""
    t = pd.DatetimeIndex(g6["time"]); hr = np.timedelta64(1, "h")
    w = g6["wind_kt"].to_numpy(float)
    tv = t.values
    max_int, max_wk = np.nan, np.nan
    for i in range(len(t)):
        dt = (tv - tv[i]) / hr
        j = np.where((dt >= 24) & (dt <= 36))[0]          # ~24 h ahead
        if len(j) and np.isfinite(w[i]) and np.isfinite(w[j[0]]):
            ch = w[j[0]] - w[i]
            max_int = ch if not np.isfinite(max_int) else max(max_int, ch)
            max_wk = ch if not np.isfinite(max_wk) else min(max_wk, ch)
    ep = _episode_mask(t, episode_start, episode_end)
    ep_change = np.nan
    if ep.any() and np.isfinite(w[ep]).any():
        we = w[ep]
        ep_change = float(we[np.isfinite(we)][-1] - we[np.isfinite(we)][0])
    maintained = False; max_post = np.nan
    if first_landfall_time is not None and not pd.isna(pd.Timestamp(first_landfall_time)):
        post = t >= pd.Timestamp(first_landfall_time)
        if post.any() and np.isfinite(w[post]).any():
            max_post = float(np.nanmax(w[post]))
            maintained = bool(sustained_run_mask((w >= ts_wind_kt) & post, t, 24.0).any())
    return dict(
        max_24h_intensification_kt=round(float(max_int), 1) if np.isfinite(max_int) else np.nan,
        max_24h_weakening_kt=round(float(max_wk), 1) if np.isfinite(max_wk) else np.nan,
        intensity_change_during_episode_kt=round(float(ep_change), 1) if np.isfinite(ep_change) else np.nan,
        peak_wind_kt=round(float(np.nanmax(w)), 1) if np.isfinite(w).any() else np.nan,
        max_wind_after_landfall_kt=round(max_post, 1) if np.isfinite(max_post) else np.nan,
        maintained_ts_after_landfall=maintained,
    )


def physical_categories(g6, episode_start, episode_end, stall_episode, deflection_episode,
                        coastal, intensity):
    """Assign the applicable physical-category labels (multiple allowed).

    Category names describe the SETTING (coastal vs oceanic) and the MOTION (stall vs deflection) only;
    they deliberately DO NOT imply landfall (Task 4). Whether the storm actually made landfall is a
    separate flag (coastal_landfall.made_landfall), and the intensity-transition label is kept separate
    from the landfall/coastal classification."""
    t = pd.DatetimeIndex(g6["time"])
    ep = _episode_mask(t, episode_start, episode_end)
    ep = ep if ep.any() else np.ones(len(t), bool)
    has_stall = bool((np.asarray(stall_episode, bool) & ep).any())
    has_defl = bool((np.asarray(deflection_episode, bool) & ep).any())
    setting = "coastal" if coastal else "oceanic"
    labels = []
    if has_stall:
        labels.append(f"{setting}_stall")
    if has_defl:
        labels.append(f"{setting}_deflection")
    intens_change = max(abs(intensity.get("intensity_change_during_episode_kt") or 0),
                        abs(intensity.get("max_24h_intensification_kt") or 0),
                        abs(intensity.get("max_24h_weakening_kt") or 0))
    if intens_change >= RI_24H_KT:
        labels.append("intensity_transition_interaction")
    return labels, setting, has_stall, has_defl
