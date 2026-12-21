# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Episode-based interaction classifier: motion episodes, block-vs-ridge circulation over the
episode+48h-lead window, the coherent-sequence rule (three flags need not share a timestamp), and the
guard that ordinary motion with no circulation/anomaly does NOT qualify."""

import numpy as np
import pandas as pd

from airwie import blocking_enrichment as be


def _track(n=8, start="2017-08-25", lat=30.0, lon=290.0):
    t = pd.date_range(start, periods=n, freq="6h")
    return pd.DataFrame(dict(time=t, lat=[lat] * n, lon=[lon] * n))


def _grid():
    blat = np.array([26.0, 28.0, 30.0, 32.0, 34.0])
    blon = np.array([286.0, 288.0, 290.0, 292.0, 294.0])
    btimes = pd.DatetimeIndex(pd.date_range("2017-08-23", periods=6, freq="D"))   # covers 48h lead
    return blat, blon, btimes


def test_motion_episodes_contiguous_and_min_hours():
    t = pd.date_range("2017-08-25", periods=8, freq="6h")
    unusual = np.array([0, 1, 1, 1, 0, 1, 1, 0], bool)       # an 18h run, then a 6h run
    eps = be.motion_episodes(t, unusual, min_hours=12.0)
    assert len(eps) == 1                                     # only the 18h run clears 12h
    assert eps[0]["start"] == t[1] and eps[0]["end"] == t[3] and eps[0]["hours"] == 12.0


def test_episode_block_passes_when_not_simultaneous():
    # stall episode at points 4-7; a qualifying block is near THEN; the steering anomaly is present only
    # at points 1-2 (in the 48h lead). The STRICT gate (same timestamp) fails; the episode gate passes.
    blat, blon, btimes = _grid()
    tr = _track(8)
    unusual = np.array([0, 0, 0, 0, 1, 1, 1, 1], bool)       # 18h stall episode
    anomaly = np.array([0, 1, 1, 0, 0, 0, 0, 0], bool)       # anomaly precedes the stall (lead-up)
    zscore = np.zeros((len(btimes), 5, 5), np.float32)
    block_ids = np.zeros((len(btimes), 5, 5), np.int32)
    # block id 7 active on the stall days (25-26 Aug) at the cell over the TC (30N, 290E)
    for di in (2, 3):                                         # 2017-08-25, 2017-08-26
        block_ids[di, 2, 2] = 7
    events = pd.DataFrame([dict(block_id=7, max_zscore=2.4, duration_days=5, peak_area_km2=2e6,
                                start=btimes[1], end=btimes[4], centroid_lat=30.0, centroid_lon=290.0)])

    strict = be.enrich_storm(tr[["time", "lat", "lon"]], anomaly, unusual, block_ids, btimes, blat, blon,
                             events, radius_km=2000.0, min_interaction_hours=24.0)
    assert strict["interaction_hours"] == 0.0                # strict: never simultaneous -> fails

    ep = be.enrich_storm_episode(tr[["time", "lat", "lon"]], anomaly, unusual, zscore, block_ids, btimes,
                                 blat, blon, events, radius_km=2000.0, sigma=1.5,
                                 lead_hours=48.0, min_interaction_hours=24.0)
    assert ep["episode_pass"] and ep["episode_status"] == "block_interaction"
    assert ep["episode_circulation_type"] == "block" and ep["episode_block_id"] == 7
    # intervals stored separately
    assert ep["motion_episode_start"] is not None and ep["circulation_start"] is not None
    assert ep["anomaly_start"] is not None and ep["episode_interaction_hours"] >= 24.0


def test_episode_ridge_distinct_from_block():
    # no qualifying block anywhere, but a persistent near-TC positive anomaly (>= sigma) = a RIDGE, plus a
    # steering anomaly -> qualifies as ridge_interaction, kept DISTINCT from a block.
    blat, blon, btimes = _grid()
    tr = _track(8)
    unusual = np.array([0, 0, 0, 0, 1, 1, 1, 1], bool)
    anomaly = np.array([0, 0, 1, 1, 1, 1, 0, 0], bool)
    block_ids = np.zeros((len(btimes), 5, 5), np.int32)      # NO blocks at all
    zscore = np.zeros((len(btimes), 5, 5), np.float32)
    for di in (2, 3, 4):                                     # ridge (>=1.5 sigma) near TC on 25-27 Aug
        zscore[di, 2, 2] = 2.0
    events = pd.DataFrame(columns=["block_id", "max_zscore", "duration_days", "peak_area_km2",
                                   "start", "end", "centroid_lat", "centroid_lon"])
    ep = be.enrich_storm_episode(tr[["time", "lat", "lon"]], anomaly, unusual, zscore, block_ids, btimes,
                                 blat, blon, events, radius_km=2000.0, sigma=1.5,
                                 lead_hours=48.0, min_ridge_hours=24.0, min_interaction_hours=24.0)
    assert ep["episode_pass"] and ep["episode_status"] == "ridge_interaction"
    assert ep["episode_circulation_type"] == "ridge" and ep["episode_block_id"] == 0
    assert ep["episode_ridge_max_sigma"] >= 1.5


def test_episode_ordinary_motion_rejected():
    # a motion episode with NO circulation (no block, flat Z500) and no steering anomaly must NOT qualify.
    blat, blon, btimes = _grid()
    tr = _track(8)
    unusual = np.array([0, 0, 0, 0, 1, 1, 1, 1], bool)
    anomaly = np.zeros(8, bool)
    block_ids = np.zeros((len(btimes), 5, 5), np.int32)
    zscore = np.zeros((len(btimes), 5, 5), np.float32)       # no ridge
    events = pd.DataFrame(columns=["block_id", "max_zscore", "duration_days", "peak_area_km2",
                                   "start", "end", "centroid_lat", "centroid_lon"])
    ep = be.enrich_storm_episode(tr[["time", "lat", "lon"]], anomaly, unusual, zscore, block_ids, btimes,
                                 blat, blon, events, radius_km=2000.0, sigma=1.5)
    assert not ep["episode_pass"] and ep["episode_circulation_type"] == "none"
    assert ep["n_motion_episodes"] == 1                      # the episode exists, it just doesn't qualify


def test_episode_requires_steering_anomaly():
    # a ridge is present but there is NO steering anomaly anywhere -> must not qualify (anomaly required).
    blat, blon, btimes = _grid()
    tr = _track(8)
    unusual = np.array([0, 0, 0, 0, 1, 1, 1, 1], bool)
    anomaly = np.zeros(8, bool)
    block_ids = np.zeros((len(btimes), 5, 5), np.int32)
    zscore = np.zeros((len(btimes), 5, 5), np.float32)
    for di in (2, 3, 4):
        zscore[di, 2, 2] = 2.0
    events = pd.DataFrame(columns=["block_id", "max_zscore", "duration_days", "peak_area_km2",
                                   "start", "end", "centroid_lat", "centroid_lon"])
    ep = be.enrich_storm_episode(tr[["time", "lat", "lon"]], anomaly, unusual, zscore, block_ids, btimes,
                                 blat, blon, events, radius_km=2000.0, sigma=1.5)
    assert not ep["episode_pass"]
