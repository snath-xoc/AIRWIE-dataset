# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Revised deflection criterion (item 2) and the blocking-interaction enrichment core (item 3)."""

import numpy as np
import pandas as pd

from airwie import blocking_enrichment as be
from airwie.tc_motion import sustained_track_deflection, track_deflection


def _track(lats, lons, start="2005-08-25", freq="6h"):
    t = pd.date_range(start, periods=len(lats), freq=freq)
    return pd.DataFrame(dict(time=t, lat=lats, lon=lons))


def test_sustained_deflection_ignores_stationary_wobble():
    # a near-stationary storm jittering around one point: the instantaneous bearing swings wildly, but
    # there is no SUSTAINED course change -> the revised criterion must not flag a deflection.
    rng = np.random.default_rng(0)
    n = 16
    lat = 20.0 + 0.03 * rng.standard_normal(n)        # ~3 km wobble per step (<< 8 km/h)
    lon = -80.0 + 0.03 * rng.standard_normal(n)
    tr = _track(lat, lon)
    raw = track_deflection(tr)["abs_bearing_change"]
    sust = sustained_track_deflection(tr, window_hours=24.0, min_speed_kmh=8.0)["sustained_deflection_deg"]
    assert np.nanmax(raw) > 60                          # the OLD metric is fooled by the wobble
    assert not (np.nan_to_num(sust.to_numpy(), nan=0.0) >= 60).any()   # the revised metric is not


def test_sustained_deflection_detects_real_turn():
    # moving east (~17 km/h) for 30 h then north for 30 h -> a genuine, sustained ~90 deg turn.
    east_lon = -80.0 + np.arange(6) * 1.0              # 1 deg lon/step at 20N ~ 104 km/6h
    seg1 = _track([20.0] * 6, list(east_lon))
    north_lat = 20.0 + np.arange(1, 6) * 1.0
    seg2 = pd.DataFrame(dict(time=pd.date_range("2005-08-26 12:00", periods=5, freq="6h"),
                             lat=list(north_lat), lon=[-75.0] * 5))
    tr = pd.concat([seg1, seg2], ignore_index=True)
    sust = sustained_track_deflection(tr, window_hours=24.0, min_speed_kmh=8.0)["sustained_deflection_deg"]
    assert np.nanmax(sust.to_numpy()) >= 60            # the real turn is detected
    assert np.nanmax(sust.to_numpy()) <= 120


def test_max_true_duration_is_gap_aware():
    t = pd.date_range("2005-08-25", periods=8, freq="6h")
    mask = np.array([1, 1, 1, 0, 1, 1, 0, 0], bool)    # a 3-point (12 h) run then a 2-point run
    hours, s, e = be.max_true_duration(mask, t)
    assert hours == 12.0 and s == t[0] and e == t[2]


def _block_grid(nday, nlat, nlon):
    return np.zeros((nday, nlat, nlon), np.int32)


def test_associate_and_enrich_requires_temporal_overlap():
    # 8 six-hourly TC points over 2 days at (30N, 300E). A block cell sits one grid-point away on BOTH
    # days. Anomaly + unusual motion both hold on day 1 only -> overlap is only ~18 h.
    track = _track([30.0] * 8, [300.0] * 8)
    blat = np.array([28.0, 30.0, 32.0]); blon = np.array([298.0, 300.0, 302.0])
    btimes = pd.DatetimeIndex(["2005-08-25", "2005-08-26"])
    block_ids = _block_grid(2, 3, 3)
    block_ids[:, 1, 1] = 7                              # block id 7 right at the TC on both days
    events = pd.DataFrame([dict(block_id=7, max_zscore=2.3, duration_days=6, peak_area_km2=2.0e6)])

    _dist, bid, near = be.associate_blocks_to_track(track, block_ids, btimes, blat, blon, radius_km=2000.0)
    assert near.all() and set(bid[near]) == {7}        # block is near at every point

    anomaly = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)  # day 1 only
    motion = np.array([1, 1, 1, 1, 1, 0, 0, 0], bool)
    enr = be.enrich_storm(track, anomaly, motion, block_ids, btimes, blat, blon, events,
                          radius_km=2000.0, min_interaction_hours=24.0)
    assert enr["block_id"] == 7 and enr["blocking_pass"]
    assert enr["block_strength_sigma"] == 2.3 and enr["block_duration_days"] == 6
    assert enr["interaction_hours"] == 18.0            # 4 contemporaneous points = 18 h span
    assert enr["interaction_pass"] is False            # < 24 h -> not accepted
    assert enr["block_status"] == "block_near_no_interaction"


def test_enrich_accepts_when_overlap_sufficient():
    track = _track([30.0] * 8, [300.0] * 8)
    blat = np.array([28.0, 30.0, 32.0]); blon = np.array([298.0, 300.0, 302.0])
    btimes = pd.DatetimeIndex(["2005-08-25", "2005-08-26"])
    block_ids = _block_grid(2, 3, 3)
    block_ids[:, 1, 1] = 7
    events = pd.DataFrame([dict(block_id=7, max_zscore=2.3, duration_days=6, peak_area_km2=2.0e6)])
    on = np.ones(8, bool)                               # block + anomaly + motion all hold throughout
    enr = be.enrich_storm(track, on, on, block_ids, btimes, blat, blon, events,
                          radius_km=2000.0, min_interaction_hours=24.0)
    assert enr["interaction_hours"] >= 24.0 and enr["interaction_pass"] is True
    assert enr["block_status"] == "block_interaction"


def test_enrich_reports_block_object_dates():
    track = _track([30.0] * 8, [300.0] * 8)
    blat = np.array([28.0, 30.0, 32.0]); blon = np.array([298.0, 300.0, 302.0])
    btimes = pd.DatetimeIndex(["2005-08-25", "2005-08-26"])
    block_ids = _block_grid(2, 3, 3); block_ids[:, 1, 1] = 7
    events = pd.DataFrame([dict(block_id=7, max_zscore=2.5, duration_days=6, peak_area_km2=2.1e6,
                                start=pd.Timestamp("2005-08-22"), end=pd.Timestamp("2005-08-28"))])
    on = np.ones(8, bool)
    enr = be.enrich_storm(track, on, on, block_ids, btimes, blat, blon, events,
                          radius_km=2000.0, min_interaction_hours=24.0)
    assert enr["block_start"] == "2005-08-22 00:00:00" and enr["block_end"] == "2005-08-28 00:00:00"
    # the interaction episode is the contemporaneous window, distinct from the block object's own dates
    assert enr["interaction_start"] is not None and enr["interaction_end"] is not None


def test_interaction_point_mask():
    t = pd.date_range("2005-08-25", periods=8, freq="6h")
    m = be.interaction_point_mask(t, "2005-08-25 12:00", "2005-08-26 06:00")
    assert m.tolist() == [False, False, True, True, True, True, False, False]
    assert not be.interaction_point_mask(t, None, None).any()        # empty episode -> no points


def test_enrich_no_block_when_far():
    track = _track([0.0] * 8, [100.0] * 8)             # equator, far from the NH block
    blat = np.array([58.0, 60.0, 62.0]); blon = np.array([298.0, 300.0, 302.0])
    btimes = pd.DatetimeIndex(["2005-08-25", "2005-08-26"])
    block_ids = _block_grid(2, 3, 3); block_ids[:, 1, 1] = 7
    events = pd.DataFrame([dict(block_id=7, max_zscore=2.3, duration_days=6, peak_area_km2=2.0e6)])
    on = np.ones(8, bool)
    enr = be.enrich_storm(track, on, on, block_ids, btimes, blat, blon, events,
                          radius_km=2000.0, min_interaction_hours=24.0)
    assert enr["block_id"] == 0 and enr["blocking_pass"] is False
    assert enr["block_status"] == "no_persistent_block"
