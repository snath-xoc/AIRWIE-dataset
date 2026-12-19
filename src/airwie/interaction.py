# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Checkpoint 3 / plan Phase 5: dynamical-consistency screening and the separation of block-associated
STALL from block-associated DEFLECTION.

Reviewer's directives, implemented here:
  * 2000 km proximity is a SEARCH criterion only (block_nearby); it is never treated as coupling.
  * Coupling is assessed by DYNAMICAL CONSISTENCY: does the anticyclonic circulation implied by the
    block's position produce, at the TC, a flow in the same direction as the observed steering ANOMALY?
    `dynamical_consistency` returns the cosine similarity between the two; near +1 means the block's
    circulation can account for the steering anomaly the TC actually experienced.
  * Motion is classified from the OBSERVED TC translation/deflection (airwie.tc_motion), not from the
    environmental-steering magnitude: a STALL is sustained low translation speed; a DEFLECTION is a
    large sustained change of heading.

All acceptance thresholds here are PROVISIONAL (reviewer: do not hard-code final thresholds). The
continuous diagnostics are reported alongside the boolean flags so the thresholds can be revised from
the data; they live in configs/default.yaml under `interaction`.
"""

import numpy as np
import pandas as pd


def tc_to_block_bearing(tc_lat, tc_lon, blk_lat, blk_lon):
    """Initial great-circle bearing from the TC to the block centroid (deg from north, 0=N, 90=E)."""
    p1, p2 = np.radians(tc_lat), np.radians(blk_lat)
    dlon = np.radians(blk_lon - tc_lon)
    y = np.sin(dlon) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dlon)
    return float(np.degrees(np.arctan2(y, x)) % 360.0)


def expected_anticyclonic_flow(tc_lat, tc_lon, blk_lat, blk_lon):
    """
    Unit (east, north) vector of the anticyclonic (high-pressure) tangential flow expected AT the TC due
    to a block centred at (blk_lat, blk_lon). NH highs circulate clockwise, SH anticlockwise.
    Derivation: for a TC-to-block bearing theta, clockwise tangential flow at the TC is
    (east=-cos theta, north=sin theta); sign flips in the SH. (Sanity: a block due north -> westward
    flow, matching Sandy's northward block and westward deflection.)
    """
    th = np.radians(tc_to_block_bearing(tc_lat, tc_lon, blk_lat, blk_lon))
    east, north = -np.cos(th), np.sin(th)
    if tc_lat < 0:
        east, north = -east, -north
    return float(east), float(north)


def dynamical_consistency(tc_lat, tc_lon, blk_lat, blk_lon, anom_u, anom_v):
    """
    Cosine similarity in (-1, 1) between the observed steering ANOMALY (anom_u east, anom_v north) and
    the block-induced anticyclonic flow expected at the TC. +1 = the block's circulation fully explains
    the anomaly's direction; ~0 = unrelated; <0 = opposed. NaN if the anomaly is ~zero.
    """
    m = np.hypot(anom_u, anom_v)
    if not np.isfinite(m) or m < 1e-6 or not np.isfinite(blk_lat):
        return np.nan
    ex, en = expected_anticyclonic_flow(tc_lat, tc_lon, blk_lat, blk_lon)
    return float(np.clip((anom_u * ex + anom_v * en) / m, -1.0, 1.0))


def add_block_consistency(perts, events):
    """
    Add, per track point, the nearest active block's centroid, the TC-to-block bearing/distance, the
    expected anticyclonic flow direction, and `dyn_consistency_cos` (anomaly vs that flow). Requires
    perts to carry block_id, anom_u_ms, anom_v_ms (i.e. per_timestep_diagnostics(anomaly=True)).
    """
    out = perts.copy()
    cen = {}
    if events is not None and len(events):
        cen = {int(r["block_id"]): (float(r["centroid_lat"]), float(r["centroid_lon"]))
               for _, r in events.iterrows()}
    blat, blon, bbear, cons = [], [], [], []
    has_anom = "anom_u_ms" in out.columns
    for _, p in out.iterrows():
        bid = int(p.get("block_id", 0) or 0)
        if bid in cen and has_anom and pd.notna(p.get("anom_u_ms")):
            cla, clo = cen[bid]
            blat.append(cla); blon.append(clo)
            bbear.append(round(tc_to_block_bearing(p["ib_lat"], p["ib_lon"], cla, clo), 1))
            cons.append(round(dynamical_consistency(p["ib_lat"], p["ib_lon"], cla, clo,
                                                    p["anom_u_ms"], p["anom_v_ms"]), 3))
        else:
            blat.append(np.nan); blon.append(np.nan); bbear.append(np.nan); cons.append(np.nan)
    out["block_centroid_lat"] = blat
    out["block_centroid_lon"] = blon
    out["tc_block_bearing_deg"] = bbear
    out["dyn_consistency_cos"] = cons
    return out


DEFAULTS = dict(
    block_radius_km=2000.0,        # screening only
    stall_speed_kmh=8.0, stall_min_hours=48.0,
    deflection_deg=60.0, deflection_window_hours=24.0,
    deflection_min_speed_kmh=8.0,  # below this translation speed the heading is noise -> masked
    anomaly_min_ms=3.0,            # a "present" steering anomaly
    opposing_s_parallel_ms=-3.0,   # anomaly opposing expected motion
    consistency_cos=0.5,           # anomaly aligned with the block's anticyclonic flow
    min_interaction_hours=24.0,    # block + anomaly + unusual motion must co-occur this long (4 x 6 h)
)


def classify_storm(perts, cfg=DEFAULTS):
    """
    Interpretable, NON-binary classification (plan Phase 5.3). Returns the continuous diagnostics plus
    provisional flags: block_nearby / steering_anomaly_present / opposing_steering / unusual_tc_motion
    (stall and/or deflection) / dynamically_consistent_interaction, and a summary `label`.
    `perts` must include dyn_consistency_cos (run add_block_consistency first).
    """
    from airwie.tc_motion import max_duration_below, track_deflection

    p = perts.copy().reset_index(drop=True)
    stall_h = max_duration_below(p["trans_speed_kmh"], p["time"], cfg["stall_speed_kmh"])[0]
    motion = p[["time", "ib_lat", "ib_lon"]].rename(columns={"ib_lat": "lat", "ib_lon": "lon"})
    dfl = track_deflection(motion, window_hours=cfg["deflection_window_hours"]).reset_index(drop=True)
    abs_defl = dfl["abs_bearing_change"].to_numpy()
    max_defl = float(np.nanmax(abs_defl)) if np.isfinite(abs_defl).any() else np.nan
    anom_max = float(p["anom_mag_ms"].max()) if "anom_mag_ms" in p else np.nan
    s_par_min = float(p["s_parallel_clim_ms"].min()) if "s_parallel_clim_ms" in p else np.nan
    block_min_km = float(p["block_dist_km"].min()) if p["block_dist_km"].notna().any() else np.nan

    # dynamical consistency during the unusual-motion phase (low translation OR large deflection)
    unusual = (p["trans_speed_kmh"].to_numpy() <= cfg["stall_speed_kmh"]) | \
              (np.nan_to_num(abs_defl, nan=0.0) >= cfg["deflection_deg"])
    cons_vals = p.loc[unusual, "dyn_consistency_cos"].dropna() if "dyn_consistency_cos" in p else pd.Series(dtype=float)
    cons_median = float(cons_vals.median()) if len(cons_vals) else np.nan

    block_nearby = np.isfinite(block_min_km) and block_min_km <= cfg["block_radius_km"]
    anomaly_present = np.isfinite(anom_max) and anom_max >= cfg["anomaly_min_ms"]
    opposing = np.isfinite(s_par_min) and s_par_min <= cfg["opposing_s_parallel_ms"]
    is_stall = np.isfinite(stall_h) and stall_h >= cfg["stall_min_hours"]
    is_deflection = np.isfinite(max_defl) and max_defl >= cfg["deflection_deg"]
    consistent = np.isfinite(cons_median) and cons_median >= cfg["consistency_cos"]

    labels = []
    if block_nearby and consistent and is_stall:
        labels.append("block_associated_stall")
    if block_nearby and consistent and is_deflection and opposing:
        labels.append("block_associated_deflection")
    if not labels:
        if is_stall or is_deflection:
            labels.append("unusual_motion_not_block_consistent")
        else:
            labels.append("no_unusual_motion")

    return dict(
        label="+".join(labels),
        block_nearby=bool(block_nearby), min_block_dist_km=round(block_min_km, 0) if np.isfinite(block_min_km) else np.nan,
        steering_anomaly_present=bool(anomaly_present), max_anomaly_ms=round(anom_max, 2) if np.isfinite(anom_max) else np.nan,
        opposing_steering=bool(opposing), min_s_parallel_clim_ms=round(s_par_min, 2) if np.isfinite(s_par_min) else np.nan,
        stall=bool(is_stall), max_stall_hours=round(stall_h, 1),
        deflection=bool(is_deflection), max_deflection_deg=round(max_defl, 1) if np.isfinite(max_defl) else np.nan,
        dynamically_consistent=bool(consistent), consistency_cos_median=round(cons_median, 3) if np.isfinite(cons_median) else np.nan,
    )
