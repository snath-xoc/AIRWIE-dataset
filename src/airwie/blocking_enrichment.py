# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
AIRWIE blocking-interaction enrichment (correction item 3).

The reference-only stage (airwie.airwie_pipeline) establishes UNUSUAL MOTION and an ANOMALOUS STEERING
environment. This module adds the third, explicitly dynamical criterion: a PERSISTENT Z500 blocking /
ridge object (airwie.blocking_tracker) that is near the storm AND contemporaneous with the unusual
motion and the steering anomaly. The three must OVERLAP IN TIME -- a block that forms after the storm
has left, or a stall that predates the ridge, is not an interaction.

Design decisions (matching the review directives):
  * DAILY blocking geometry is used, not a lifetime-averaged centroid: every 6-hourly TC position is
    tested against the block's actual cell footprint ON ITS OWN DAY (airwie.blocking_tracker.block_ids
    is a (day, lat, lon) field of active-block cells), via great-circle distance.
  * 2000 km is a SEARCH/proximity radius only. It gates "block near the storm", not causal coupling.
  * The temporal-interaction duration is the longest window over which block-near AND steering-anomaly-
    present AND unusual-motion hold simultaneously, measured in elapsed hours (gap-aware), not in a count
    of array rows. A storm is block-interacting only if that duration reaches `min_interaction_hours`.
  * Original blocking thresholds (1.5 sigma, 1.5e6 km^2, 5-day persistence, 2000 km) are used unchanged;
    they live in configs/default.yaml (`blocking`, `interaction`) and are not tuned to any storm.

This module does no ERA5 I/O. The ERA5 Z500 read + block detection run in scripts/airwie_blocking_
enrichment.py (on a GCS-reachable VM); the functions here operate on the already-detected block field
and the storm track, so they are unit-tested on synthetic blocks.
"""

import numpy as np
import pandas as pd

from airwie.blocking_tracker import block_proximity


def max_true_duration(mask, times, max_gap_factor=1.5):
    """Longest continuous span (HOURS, by timestamp) over which boolean `mask` is True.

    Gap-aware exactly like airwie.tc_motion.max_duration_below: a run is broken when the step to the next
    True point exceeds max_gap_factor x the median sampling interval, so a missing synoptic time cannot
    silently bridge two separate episodes. Returns (max_hours, start_time, end_time)."""
    t = pd.DatetimeIndex(times)
    m = np.asarray(mask, bool)
    order = np.argsort(t.values)
    t, m = t[order], m[order]
    if len(t) < 2:
        return (0.0, None, None)
    tv = t.values
    hr = np.timedelta64(1, "h")
    dt_h = np.diff(tv) / hr
    step = np.nanmedian(dt_h[dt_h > 0]) if np.any(dt_h > 0) else np.nan
    best = (0.0, None, None)
    i, n = 0, len(t)
    while i < n:
        if not m[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and m[j + 1] and (tv[j + 1] - tv[j]) / hr <= max_gap_factor * step:
            j += 1
        hours = (tv[j] - tv[i]) / hr
        if hours > best[0]:
            best = (float(hours), t[i], t[j])
        i = j + 1
    return best


def interaction_point_mask(times, start, end):
    """Boolean array marking the track points inside the [start, end] interaction episode (for the
    validation figures). Empty episode (None/NaN bounds) -> all False."""
    t = pd.DatetimeIndex(times)
    if start is None or end is None or pd.isna(pd.Timestamp(start)) or pd.isna(pd.Timestamp(end)):
        return np.zeros(len(t), bool)
    return np.asarray((t >= pd.Timestamp(start)) & (t <= pd.Timestamp(end)))


def associate_blocks_to_track(track, block_ids, block_times, blat, blon, radius_km=2000.0):
    """
    Per TC position, the great-circle distance to the nearest ACTIVE block cell on that position's day.

    track: DataFrame with time, lat, lon (one storm, time-sorted, 6-hourly).
    block_ids: int (nday, nlat, nlon) -- >0 only on cells/days belonging to a persistent, large block
               (airwie.blocking_tracker.detect_blocks second return value).
    block_times: DatetimeIndex of length nday (the daily block field's dates).
    blat, blon: 1-D coordinates of the block grid.

    Returns per-point arrays (same length/order as track): block_dist_km, block_id_at_point,
    block_near (dist <= radius_km). A point whose day has no block field maps to inf / 0 / False.
    """
    g = track.sort_values("time").reset_index(drop=True)
    tp = pd.DatetimeIndex(g["time"])
    bdates = pd.DatetimeIndex(block_times).normalize()
    day_index = {d: k for k, d in enumerate(bdates)}        # date -> row in block_ids
    dist = np.full(len(g), np.inf)
    bid = np.zeros(len(g), int)
    for i in range(len(g)):
        d = tp[i].normalize()
        k = day_index.get(d)
        if k is None:                                        # nearest available day within 1 calendar day
            near = np.argmin(np.abs((bdates.values - np.datetime64(d)) / np.timedelta64(1, "D")))
            if abs((bdates[near] - d).days) <= 1:
                k = int(near)
        if k is None:
            continue
        dk, bk = block_proximity(block_ids[k], blat, blon, float(g["lat"].iloc[i]), float(g["lon"].iloc[i]))
        dist[i], bid[i] = dk, bk
    near = dist <= radius_km
    return dist, bid, near


def _dominant_block(bid, near, events):
    """The block id present (within radius) at the most TC positions, and its event attributes
    (strength, duration, peak area, and the block object's own start/end dates)."""
    blank = dict(block_strength_sigma=np.nan, block_duration_days=np.nan, block_peak_area_km2=np.nan,
                 block_start=None, block_end=None)
    ids = bid[near & (bid > 0)]
    if len(ids) == 0:
        return 0, blank
    vals, counts = np.unique(ids, return_counts=True)
    dom = int(vals[int(np.argmax(counts))])
    attr = dict(blank)
    if events is not None and len(events):
        row = events[events["block_id"] == dom]
        if len(row):
            r = row.iloc[0]
            attr = dict(block_strength_sigma=round(float(r.get("max_zscore", np.nan)), 2),
                        block_duration_days=int(r.get("duration_days", 0)),
                        block_peak_area_km2=round(float(r.get("peak_area_km2", np.nan)), 0),
                        block_start=str(r["start"]) if "start" in r and pd.notna(r["start"]) else None,
                        block_end=str(r["end"]) if "end" in r and pd.notna(r["end"]) else None)
    return dom, attr


def enrich_storm(track, anomaly_present, unusual_motion, block_ids, block_times, blat, blon, events,
                 radius_km=2000.0, min_interaction_hours=24.0):
    """
    Combine the daily block field with a storm's per-point steering-anomaly and unusual-motion masks.

    track: DataFrame time, lat, lon (6-hourly, time-sorted).
    anomaly_present: bool array per track point -- the TC-conditioned steering anomaly is present then.
    unusual_motion: bool array per track point -- the point is inside a stall OR a sustained deflection.
    block_ids/block_times/blat/blon: the detected daily block field (see associate_blocks_to_track).
    events: the detect_blocks events DataFrame (for the dominant block's strength/duration/area).

    Returns a dict of blocking diagnostics + flags:
      block_id, block_strength_sigma, block_duration_days, block_peak_area_km2, min_tc_block_km,
      interaction_hours (contemporaneous block+anomaly+motion), blocking_pass (persistent block within
      radius during the storm), interaction_pass (interaction_hours >= min_interaction_hours),
      block_status.
    """
    g = track.sort_values("time").reset_index(drop=True)
    anomaly_present = np.asarray(anomaly_present, bool)
    unusual_motion = np.asarray(unusual_motion, bool)
    dist, bid, near = associate_blocks_to_track(g, block_ids, block_times, blat, blon, radius_km)
    dom, attr = _dominant_block(bid, near, events)
    min_km = float(np.nanmin(dist)) if np.isfinite(dist).any() else np.nan

    # contemporaneous interaction: block-near on the dominant block AND anomaly AND unusual motion
    near_dom = near & ((bid == dom) if dom else near)
    combined = near_dom & anomaly_present & unusual_motion
    inter_h, i0, i1 = max_true_duration(combined, g["time"])

    blocking_pass = bool(dom > 0)                            # a persistent, large block was near the storm
    interaction_pass = bool(blocking_pass and inter_h >= min_interaction_hours)
    status = ("block_interaction" if interaction_pass else
              ("block_near_no_interaction" if blocking_pass else "no_persistent_block"))
    return dict(
        block_id=int(dom), min_tc_block_km=round(min_km, 0) if np.isfinite(min_km) else np.nan,
        interaction_hours=round(float(inter_h), 1),
        interaction_start=str(i0) if i0 is not None else None,
        interaction_end=str(i1) if i1 is not None else None,
        blocking_pass=blocking_pass, interaction_pass=interaction_pass, block_status=status,
        **attr,
    )
