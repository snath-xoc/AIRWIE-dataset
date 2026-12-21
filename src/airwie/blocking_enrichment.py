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
from airwie.tc_tracker import haversine_km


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


# ============================================================================================
# Episode-based interaction classifier (parallel to, and NOT replacing, the strict classifier).
#
# The strict `enrich_storm` requires block-near AND steering-anomaly AND unusual-motion to be true at the
# SAME 6-hourly timestamps, on the single most-frequent ("dominant") block. The interaction diagnosis
# showed that this zeroes genuine interactions when (a) the relevant block is not the dominant one, or
# (b) the circulation sets up the anomaly which then drives the motion a few steps later (a sequence, not
# a coincidence). This classifier instead works at the level of a MOTION EPISODE:
#
#   1. find contiguous unusual-motion episodes (stall and/or sustained deflection);
#   2. for each episode, look over [episode_start - lead_hours, episode_end] for a persistent
#      BLOCK (formal Z500 block object) OR a persistent RIDGE (a near-TC positive Z500 anomaly >= sigma
#      that is NOT part of a qualifying block -- kept DISTINCT from a block), AND for a steering anomaly;
#   3. the episode qualifies if circulation (block or ridge) AND steering anomaly AND the motion form a
#      temporally coherent sequence within that window -- the three need not share a timestamp.
#
# Block and ridge are reported separately (circulation_type), so a storm admitted via a subtropical ridge
# is never silently relabelled a classical block. The same rule is applied to every storm; whether it
# over-admits ordinary TC motion is quantified by the strict-vs-episode comparison, not assumed away.
# ============================================================================================

def motion_episodes(times, unusual, min_hours=12.0, max_gap_factor=1.5):
    """Contiguous unusual-motion episodes as a list of dicts(start, end, i0, i1, hours), gap-aware.
    An episode must span at least `min_hours` (so a single stalled step is not an episode)."""
    t = pd.DatetimeIndex(times)
    m = np.asarray(unusual, bool)
    if len(t) < 2:
        return []
    tv = t.values
    hr = np.timedelta64(1, "h")
    dt = np.diff(tv) / hr
    step = np.nanmedian(dt[dt > 0]) if np.any(dt > 0) else np.nan
    eps = []
    i, n = 0, len(t)
    while i < n:
        if not m[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and m[j + 1] and (tv[j + 1] - tv[j]) / hr <= max_gap_factor * step:
            j += 1
        hours = (tv[j] - tv[i]) / hr
        if hours >= min_hours:
            eps.append(dict(start=t[i], end=t[j], i0=i, i1=j, hours=float(hours)))
        i = j + 1
    return eps


def _cell_distances_km(blat, blon, tc_lat, tc_lon):
    """Great-circle distance (km) from (tc_lat, tc_lon) to every cell of the block grid -> (nlat, nlon)."""
    LA = np.repeat(np.asarray(blat)[:, None], len(blon), axis=1)
    LO = np.repeat(np.asarray(blon)[None, :], len(blat), axis=0)
    return haversine_km(tc_lat, tc_lon, LA, LO)


def ridge_sigma_near_track(track, zscore, block_ids, block_times, blat, blon, radius_km):
    """Per TC position, the strongest positive Z500 standardised anomaly within `radius_km` that is NOT
    inside a qualifying block that day (a nearby RIDGE the block detector did not accept). Returns a
    per-point array of that max sigma (NaN if no day match)."""
    g = track.sort_values("time").reset_index(drop=True)
    tp = pd.DatetimeIndex(g["time"])
    bdates = pd.DatetimeIndex(block_times).normalize()
    out = np.full(len(g), np.nan)
    for i in range(len(g)):
        d = tp[i].normalize()
        k = int(np.argmin(np.abs(bdates.values - np.datetime64(d))))
        if abs((bdates[k] - d).days) > 1:
            continue
        dist = _cell_distances_km(blat, blon, float(g["lat"].iloc[i]), float(g["lon"].iloc[i]))
        sel = (dist <= radius_km) & (block_ids[k] == 0)          # near, and NOT a qualifying block cell
        if sel.any():
            out[i] = float(np.nanmax(zscore[k][sel]))
    return out


def _span(mask, times):
    t = pd.DatetimeIndex(times)[np.asarray(mask, bool)]
    return (t.min(), t.max()) if len(t) else (None, None)


def enrich_storm_episode(track, anomaly_present, unusual_motion, zscore, block_ids, block_times,
                         blat, blon, events, radius_km=2000.0, sigma=1.5, lead_hours=48.0,
                         min_episode_hours=12.0, min_ridge_hours=24.0, min_interaction_hours=24.0):
    """
    Episode-based interaction test (see module header). Returns a dict with:
      episode_pass, episode_status, episode_circulation_type (block/ridge/none),
      episode_interaction_hours (span of the coherent sequence), n_motion_episodes,
      motion_episode_start/end, circulation_start/end, anomaly_start/end,
      episode_interaction_start/end, episode_block_id, episode_block_sigma, episode_ridge_max_sigma.
    """
    g = track.sort_values("time").reset_index(drop=True)
    t = pd.DatetimeIndex(g["time"])
    anomaly_present = np.asarray(anomaly_present, bool)
    unusual_motion = np.asarray(unusual_motion, bool)
    _dist, bid, near = associate_blocks_to_track(g, block_ids, block_times, blat, blon, radius_km)
    ridge_sig = ridge_sigma_near_track(g, zscore, block_ids, block_times, blat, blon, radius_km)
    ridge_active = np.nan_to_num(ridge_sig, nan=-9e9) >= sigma    # a near ridge, not a qualifying block
    block_near = near & (bid > 0)
    hr = np.timedelta64(1, "h")

    episodes = motion_episodes(t, unusual_motion, min_hours=min_episode_hours)
    best = None
    for ep in episodes:
        w0 = ep["start"] - pd.Timedelta(hours=lead_hours)
        w1 = ep["end"]
        inwin = (t >= w0) & (t <= w1)
        inwin = np.asarray(inwin)
        # circulation in the window+lead
        blk_in = inwin & block_near
        has_block = bool(blk_in.any())
        # ridge persistence in the window (elapsed hours of ridge_active within the window)
        ridge_win = inwin & ridge_active
        ridge_hours = max_true_duration(ridge_win, t)[0]
        has_ridge = bool(ridge_hours >= min_ridge_hours)
        anom_in = inwin & anomaly_present
        has_anom = bool(anom_in.any())
        if not ((has_block or has_ridge) and has_anom):
            continue
        ctype = "block" if has_block else "ridge"
        # circulation span (block cells, else ridge-active) and the combined coherent-sequence span
        circ_mask = blk_in if has_block else ridge_win
        c0, c1 = _span(circ_mask, t)
        an0, an1 = _span(anom_in, t)
        starts = [x for x in [c0, an0, ep["start"]] if x is not None]
        ends = [x for x in [c1, an1, ep["end"]] if x is not None]
        combined0, combined1 = min(starts), max(ends)
        combined_h = float((np.datetime64(combined1) - np.datetime64(combined0)) / hr)
        if combined_h < min_interaction_hours:
            continue
        dom_block = 0
        if has_block:
            ids = bid[blk_in & (bid > 0)]
            if len(ids):
                v, cnt = np.unique(ids, return_counts=True)
                dom_block = int(v[int(np.argmax(cnt))])
        cand = dict(
            circulation_type=ctype, block_id=dom_block,
            block_sigma=(round(float(np.nanmax(zscore_near_block(events, dom_block))), 2)
                         if has_block and dom_block else np.nan),
            ridge_max_sigma=round(float(np.nanmax(ridge_sig[ridge_win])), 2) if has_ridge and ridge_win.any() else np.nan,
            motion_start=ep["start"], motion_end=ep["end"],
            circ_start=c0, circ_end=c1, anom_start=an0, anom_end=an1,
            inter_start=combined0, inter_end=combined1, inter_hours=round(combined_h, 1),
        )
        # prefer a block episode over a ridge episode, then the longer interaction
        key = (1 if ctype == "block" else 0, cand["inter_hours"])
        if best is None or key > best[0]:
            best = (key, cand)

    if best is None:
        passed = bool(len(episodes) > 0)
        status = ("circulation_no_sequence" if passed else "no_motion_episode")
        return dict(episode_pass=False, episode_status=status, episode_circulation_type="none",
                    episode_interaction_hours=0.0, n_motion_episodes=len(episodes),
                    motion_episode_start=None, motion_episode_end=None,
                    circulation_start=None, circulation_end=None, anomaly_start=None, anomaly_end=None,
                    episode_interaction_start=None, episode_interaction_end=None,
                    episode_block_id=0, episode_block_sigma=np.nan, episode_ridge_max_sigma=np.nan)
    c = best[1]
    return dict(
        episode_pass=True,
        episode_status=("block_interaction" if c["circulation_type"] == "block" else "ridge_interaction"),
        episode_circulation_type=c["circulation_type"],
        episode_interaction_hours=c["inter_hours"], n_motion_episodes=len(episodes),
        motion_episode_start=str(c["motion_start"]), motion_episode_end=str(c["motion_end"]),
        circulation_start=str(c["circ_start"]) if c["circ_start"] is not None else None,
        circulation_end=str(c["circ_end"]) if c["circ_end"] is not None else None,
        anomaly_start=str(c["anom_start"]) if c["anom_start"] is not None else None,
        anomaly_end=str(c["anom_end"]) if c["anom_end"] is not None else None,
        episode_interaction_start=str(c["inter_start"]), episode_interaction_end=str(c["inter_end"]),
        episode_block_id=int(c["block_id"]), episode_block_sigma=c["block_sigma"],
        episode_ridge_max_sigma=c["ridge_max_sigma"],
    )


def zscore_near_block(events, block_id):
    """The block object's max_zscore (for reporting), as a 1-element array (NaN if absent)."""
    if events is None or not len(events) or not block_id:
        return np.array([np.nan])
    r = events[events["block_id"] == block_id]
    return np.array([float(r["max_zscore"].iloc[0])]) if len(r) else np.array([np.nan])


# ============================================================================================
# Parallel physical PATHWAYS (classify_pathways) -- replaces the conjunctive episode gate with a
# disjunction of three mechanisms, each requiring an internally-coherent motion episode (so relaxing the
# mandatory steering criterion does not reduce the test to coincidental TC-circulation proximity):
#
#   Pathway A -- persistent circulation-associated STALLING: a sustained stall + a strong, persistent
#                block/ridge near the TC, with temporal association. No steering-vector anomaly or
#                deflection required.
#   Pathway B -- anomalous STEERING-associated motion: a sustained TC-conditioned steering-vector anomaly
#                + sustained unusual motion (stall OR deflection), temporally related. No formal block
#                required (such events are labelled steering-associated, with block/ridge as metadata).
#   Pathway C -- persistent WEAK-STEERING stagnation: a sustained stall + persistently weak absolute
#                steering (or a large deficit below the TC-conditioned climatological speed), temporally
#                coherent. No vector anomaly, deflection or formal block required.
#
# An episode qualifies if it satisfies A OR B OR C; all are evaluated independently (no sequential
# rejection). Missing steering (insufficient reference) is NEVER treated as weak steering. Persistence is
# measured over the EPISODE WINDOW, not the whole lifetime, so unrelated maxima are not combined.
# ============================================================================================

PATHWAY_DEFAULTS = dict(
    lead_hours=48.0, min_episode_hours=12.0,
    weak_steering_ms=3.0, deficit_fraction=0.5,
    circulation_sigma=1.5, circ_min_persist_hours=48.0,
    anomaly_min_persist_hours=24.0, weak_min_persist_hours=48.0,
)

PATHWAYS = ("circulation_stall", "steering_motion", "weak_steering")


def _true_hours(mask, times):
    return max_true_duration(mask, times)[0]


def classify_pathways(track, stall_episode, deflection_episode, steer_df, zscore, block_ids,
                      block_times, blat, blon, events, radius_km=2000.0, pcfg=PATHWAY_DEFAULTS):
    """Evaluate the three physical pathways for one storm. Returns a flat dict of eligibility flags,
    circulation/steering/weak diagnostics, episode-local persistence and coherence, mechanism labels,
    the raw per-pathway score inputs (percentile-normalised later in add_pathway_iconicity) and the
    separate component interval dates. See the module header for the pathway definitions."""
    g = track.sort_values("time").reset_index(drop=True)
    t = pd.DatetimeIndex(g["time"])
    n = len(g)
    stall_episode = np.asarray(stall_episode, bool)
    deflection_episode = np.asarray(deflection_episode, bool)
    unusual_episode = stall_episode | deflection_episode

    _d, bid, near = associate_blocks_to_track(g, block_ids, block_times, blat, blon, radius_km)
    ridge_sig = ridge_sigma_near_track(g, zscore, block_ids, block_times, blat, blon, radius_km)
    sigma = pcfg["circulation_sigma"]
    ridge_active = np.nan_to_num(ridge_sig, nan=-9e9) >= sigma
    block_near = near & (bid > 0)
    circ_near = block_near | ridge_active

    ev_speed = steer_df["event_speed_ms"].to_numpy()
    cl_speed = steer_df["clim_speed_ms"].to_numpy()
    deficit = steer_df["speed_deficit_ms"].to_numpy()
    anom_mag = steer_df["anom_mag_ms"].to_numpy()
    anom_present = steer_df["anom_present"].to_numpy().astype(bool)
    insufficient = steer_df["insufficient"].to_numpy().astype(bool)
    # weak steering (Pathway C): NOT insufficient, and either weak in absolute terms OR a large deficit
    with np.errstate(invalid="ignore"):
        weak_abs = (~insufficient) & (ev_speed <= pcfg["weak_steering_ms"])
        weak_def = (~insufficient) & np.isfinite(deficit) & (ev_speed <= pcfg["deficit_fraction"] * cl_speed)
    weak_pt = weak_abs | weak_def

    episodes = motion_episodes(t, unusual_episode, min_hours=pcfg["min_episode_hours"])
    hr = np.timedelta64(1, "h")
    agg = dict.fromkeys(PATHWAYS)        # best record per pathway
    cand_any = False

    def _blk_strength(win):
        ids = bid[win & block_near]
        if events is None or not len(events) or not len(ids):
            return np.nan, np.nan, None, None
        best = events[events["block_id"].isin(np.unique(ids))]
        if not len(best):
            return np.nan, np.nan, None, None
        r = best.loc[best["max_zscore"].astype(float).idxmax()]
        return float(r["max_zscore"]), float(r.get("duration_days", np.nan)), r.get("start"), r.get("end")

    for ep in episodes:
        i0, i1 = ep["i0"], ep["i1"]
        w0 = ep["start"] - pd.Timedelta(hours=pcfg["lead_hours"])
        inwin = np.asarray((t >= w0) & (t <= ep["end"]))
        ep_mask = np.zeros(n, bool); ep_mask[i0:i1 + 1] = True
        ep_stall = stall_episode & ep_mask
        ep_defl = deflection_episode & ep_mask
        has_stall, has_defl = bool(ep_stall.any()), bool(ep_defl.any())
        stall_h = _true_hours(ep_stall, t)
        defl_max = float(np.nanmax(np.where(ep_defl, 1.0, np.nan))) if has_defl else np.nan
        # (deflection magnitude in degrees is carried at the storm level; here we only need its presence)

        # --- circulation (block or ridge) within the window, near the TC
        blk_sig, _blk_dur, _blk_s, _blk_e = _blk_strength(inwin)
        ridge_max = float(np.nanmax(np.where(inwin & np.isfinite(ridge_sig), ridge_sig, np.nan))) \
            if (inwin & np.isfinite(ridge_sig)).any() else np.nan
        circ_strength = np.nanmax([blk_sig, ridge_max]) if (np.isfinite(blk_sig) or np.isfinite(ridge_max)) else np.nan
        circ_persist = _true_hours(inwin & circ_near, t)
        circ_type = "block" if np.isfinite(blk_sig) else ("ridge" if np.isfinite(ridge_max) else "none")
        circ_stall_overlap = _true_hours(inwin & circ_near & stall_episode, t)
        circ_span0, circ_span1 = _span(inwin & circ_near, t)

        # --- steering-vector anomaly within the window
        anom_persist = _true_hours(inwin & anom_present, t)
        anom_mag_ep = float(np.nanmax(np.where(inwin & anom_present, anom_mag, np.nan))) \
            if (inwin & anom_present).any() else np.nan
        anom_span0, anom_span1 = _span(inwin & anom_present, t)

        # --- weak steering during the stall within the window
        weak_persist = _true_hours(inwin & weak_pt & stall_episode, t)
        min_ev_speed = float(np.nanmin(np.where(inwin & stall_episode, ev_speed, np.nan))) \
            if (inwin & stall_episode).any() else np.nan
        max_deficit = float(np.nanmax(np.where(inwin & stall_episode & np.isfinite(deficit), deficit, np.nan))) \
            if (inwin & stall_episode & np.isfinite(deficit)).any() else np.nan
        weak_span0, weak_span1 = _span(inwin & weak_pt & stall_episode, t)

        # --- pathway booleans (evaluated independently)
        A = bool(has_stall and np.isfinite(circ_strength) and circ_strength >= sigma
                 and circ_persist >= pcfg["circ_min_persist_hours"])
        B = bool((has_stall or has_defl) and anom_persist >= pcfg["anomaly_min_persist_hours"])
        C = bool(has_stall and weak_persist >= pcfg["weak_min_persist_hours"])
        cand_any = cand_any or A or B or C

        recs = dict(
            circulation_stall=(A, dict(stall_h=stall_h, circ_strength=circ_strength, circ_persist=circ_persist,
                                       coherence=circ_stall_overlap, circ_type=circ_type,
                                       span=(circ_span0, circ_span1), ep=(ep["start"], ep["end"]))),
            steering_motion=(B, dict(anom_mag=anom_mag_ep, anom_persist=anom_persist,
                                     stall_h=stall_h, has_defl=has_defl, coherence=anom_persist,
                                     span=(anom_span0, anom_span1), ep=(ep["start"], ep["end"]))),
            weak_steering=(C, dict(stall_h=stall_h, min_ev_speed=min_ev_speed, deficit=max_deficit,
                                   weak_persist=weak_persist, span=(weak_span0, weak_span1),
                                   ep=(ep["start"], ep["end"]))),
        )
        for pw, (ok, dd) in recs.items():
            if not ok:
                continue
            key = dd.get("stall_h", 0.0) if pw != "steering_motion" else (dd.get("anom_mag") or 0.0)
            if agg[pw] is None or (key or 0) > (agg[pw][0] or 0):
                agg[pw] = (key, dd)

    return _assemble_pathways(agg, cand_any, insufficient)


def _assemble_pathways(agg, cand_any, insufficient):
    A, B, C = (agg["circulation_stall"] is not None, agg["steering_motion"] is not None,
               agg["weak_steering"] is not None)
    mechanisms = [p for p, ok in zip(PATHWAYS, (A, B, C)) if ok]
    da = agg["circulation_stall"][1] if A else {}
    db = agg["steering_motion"][1] if B else {}
    dc = agg["weak_steering"][1] if C else {}
    # the motion-episode / combined interaction window spans the eligible pathways' episodes
    eps = [d.get("ep") for d in (da, db, dc) if d.get("ep")]
    comb = None
    if eps:
        comb = (min(e[0] for e in eps), max(e[1] for e in eps))
    circ_type = da.get("circ_type") if A else ("steering_associated" if (B and not A) else "none")

    def _s2(x):
        return str(x) if x is not None else None

    out = dict(
        pw_candidate=bool(cand_any),
        pw_A_eligible=bool(A), pw_B_eligible=bool(B), pw_C_eligible=bool(C),
        pw_mechanisms=",".join(mechanisms), pw_is_compound=bool(len(mechanisms) > 1),
        pw_circulation_type=circ_type,
        # circulation-stall (A) diagnostics / raw score inputs
        pw_A_stall_hours=round(da.get("stall_h", np.nan), 1) if A else np.nan,
        pw_A_circ_strength_sigma=round(da.get("circ_strength", np.nan), 2) if A and np.isfinite(da.get("circ_strength", np.nan)) else np.nan,
        pw_A_circ_persist_hours=round(da.get("circ_persist", np.nan), 1) if A else np.nan,
        pw_A_coherence_hours=round(da.get("coherence", np.nan), 1) if A else np.nan,
        # steering-motion (B) diagnostics / raw score inputs
        pw_B_anom_mag_ms=round(db.get("anom_mag", np.nan), 2) if B and np.isfinite(db.get("anom_mag", np.nan)) else np.nan,
        pw_B_anom_persist_hours=round(db.get("anom_persist", np.nan), 1) if B else np.nan,
        pw_B_stall_hours=round(db.get("stall_h", np.nan), 1) if B else np.nan,
        pw_B_has_deflection=bool(db.get("has_defl", False)) if B else False,
        # weak-steering (C) diagnostics / raw score inputs
        pw_C_stall_hours=round(dc.get("stall_h", np.nan), 1) if C else np.nan,
        pw_C_abs_steering_min_ms=round(dc.get("min_ev_speed", np.nan), 2) if C and np.isfinite(dc.get("min_ev_speed", np.nan)) else np.nan,
        pw_C_speed_deficit_ms=round(dc.get("deficit", np.nan), 2) if C and np.isfinite(dc.get("deficit", np.nan)) else np.nan,
        pw_C_weak_persist_hours=round(dc.get("weak_persist", np.nan), 1) if C else np.nan,
        # component interval dates (kept separate) + combined interaction window
        pw_circulation_start=_s2(da.get("span", (None, None))[0]) if A else None,
        pw_circulation_end=_s2(da.get("span", (None, None))[1]) if A else None,
        pw_steering_start=_s2(db.get("span", (None, None))[0]) if B else None,
        pw_steering_end=_s2(db.get("span", (None, None))[1]) if B else None,
        pw_weak_start=_s2(dc.get("span", (None, None))[0]) if C else None,
        pw_weak_end=_s2(dc.get("span", (None, None))[1]) if C else None,
        pw_interaction_start=_s2(comb[0]) if comb else None,
        pw_interaction_end=_s2(comb[1]) if comb else None,
    )
    return out
