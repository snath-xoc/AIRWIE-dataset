# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Compound block + TC-stall event detection -- the ORIGINAL (baseline) criterion.

A TC step is "compounded" when a steering stall is active AND an active Z500 block lies within
block_radius_km (default 2000 km) of the TC centre on that day. A TC is flagged `compound` when it
has >= min_compound_steps such steps. The individual ingredients -- block-only overlap steps,
stall-only hours, and a buffered +/-buffer_days daily overlap -- are all reported so any one
criterion can be relaxed without rerunning the ERA5 extraction.

Stall (baseline definition): disc-mean steering speed <= stall_steer_ms (2 m/s) for >=
stall_min_hours (48 h). This is the WEAK-STEERING proxy for stalling.

SCIENTIFIC CAVEAT (AIRWIE plan Phases 4-5, preserved here): this baseline criterion
(i)  equates weak steering with stalling -- but a TC can stall because anomalous steering *opposes*
     its climatological motion even when the steering vector is not weak;
(ii) treats 2000 km spatial proximity as the interaction -- proximity is a search criterion, not
     evidence of dynamical coupling.
The revised, interpretable classification (block_nearby / steering_anomaly_present /
unusual_tc_motion / dynamically_consistent_interaction) is Checkpoint-4 work and will live alongside
this module; `assess_compound` is deliberately retained unchanged as the baseline to compare against.
"""

import numpy as np
import pandas as pd

from airwie.blocking_tracker import DEFAULT_BLOCK_CFG, block_proximity


def _runs_at_least(flag, min_len):
    """Boolean mask of positions belonging to runs of True of length >= min_len."""
    out = np.zeros(len(flag), bool)
    i = 0
    while i < len(flag):
        if flag[i]:
            j = i
            while j < len(flag) and flag[j]:
                j += 1
            if j - i >= min_len:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def assess_compound(points, block_ids, day_times, lat, lon, step_hours, cfg=DEFAULT_BLOCK_CFG):
    """
    points: one TC's track points (time, lat, lon, steer_speed_ms), time-sorted.
    block_ids / day_times / lat / lon: output of airwie.blocking_tracker.detect_blocks and its grid.
    Returns a dict of flags/metrics for the storm.
    """
    day_times = pd.DatetimeIndex(day_times)
    pts = points.sort_values("time").reset_index(drop=True)
    day_idx = day_times.get_indexer(pts["time"], method="nearest")
    dist, bid = np.full(len(pts), np.inf), np.zeros(len(pts), int)
    for i, (di, la, lo) in enumerate(zip(day_idx, pts["lat"], pts["lon"])):
        dist[i], bid[i] = block_proximity(block_ids[di], lat, lon, la, lo)
    near = dist <= cfg["block_radius_km"]
    stall_raw = (pts["steer_speed_ms"].to_numpy() <= cfg["stall_steer_ms"])
    stall = _runs_at_least(stall_raw, int(np.ceil(cfg["stall_min_hours"] / step_hours)))
    compound = near & stall

    # buffered (+/- buffer_days) daily overlap: TC position held at nearest-in-time track point
    d0 = pts["time"].iloc[0].normalize() - pd.Timedelta(days=cfg["buffer_days"])
    d1 = pts["time"].iloc[-1].normalize() + pd.Timedelta(days=cfg["buffer_days"])
    buffered = 0
    t_ns = pts["time"].astype("int64").to_numpy()
    for d in pd.date_range(d0, d1, freq="D"):
        di = day_times.get_indexer([d], method="nearest")[0]
        if abs(day_times[di] - d) > pd.Timedelta(days=1):
            continue
        k = int(np.argmin(np.abs(t_ns - (d + pd.Timedelta(hours=12)).value)))
        if block_proximity(block_ids[di], lat, lon, pts["lat"][k], pts["lon"][k])[0] <= cfg["block_radius_km"]:
            buffered += 1
    return dict(
        n_points=len(pts),
        block_overlap_steps=int(near.sum()),
        min_block_dist_km=float(dist.min()) if np.isfinite(dist.min()) else np.nan,
        nearest_block_id=int(bid[np.argmin(dist)]) if np.isfinite(dist.min()) else 0,
        stall_steps=int(stall.sum()),
        stall_hours=int(stall.sum()) * step_hours,
        compound_steps=int(compound.sum()),
        compound_block_ids=",".join(str(x) for x in sorted(set(bid[compound]))) if compound.any() else "",
        buffered_block_days=int(buffered),
        block_only=bool(near.sum() >= cfg["min_compound_steps"]),
        stall_only=bool(stall.sum() >= cfg["min_compound_steps"]),
        compound=bool(compound.sum() >= cfg["min_compound_steps"]),
    )
