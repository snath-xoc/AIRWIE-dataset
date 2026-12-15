# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Checkpoint-3 dynamical-consistency geometry and classification."""

import numpy as np
import pandas as pd

from airwie.interaction import (DEFAULTS, add_block_consistency,
                                classify_storm, dynamical_consistency,
                                expected_anticyclonic_flow,
                                tc_to_block_bearing)


def test_expected_anticyclonic_flow_geometry():
    # NH high due NORTH of the TC -> anticyclonic (clockwise) flow at the TC points WEST (Sandy case)
    e, n = expected_anticyclonic_flow(30.0, -70.0, 50.0, -70.0)
    assert e < -0.9 and abs(n) < 0.1
    # high due EAST -> flow points NORTH
    e, n = expected_anticyclonic_flow(30.0, -70.0, 30.0, -50.0)
    assert n > 0.9 and abs(e) < 0.15
    # SH high due north -> flow reversed (east, i.e. anticlockwise)
    e, n = expected_anticyclonic_flow(-30.0, 100.0, -10.0, 100.0)
    assert e > 0.9


def test_dynamical_consistency_sign():
    # block due north -> expected westward flow; a westward anomaly is consistent (+1)
    assert dynamical_consistency(30, -70, 50, -70, -5.0, 0.0) > 0.95
    # an eastward anomaly opposes it (-1)
    assert dynamical_consistency(30, -70, 50, -70, 5.0, 0.0) < -0.95
    # a northward anomaly is orthogonal (~0)
    assert abs(dynamical_consistency(30, -70, 50, -70, 0.0, 5.0)) < 0.05
    # near-zero anomaly -> NaN
    assert np.isnan(dynamical_consistency(30, -70, 50, -70, 0.0, 0.0))


def test_tc_to_block_bearing():
    assert abs(tc_to_block_bearing(30, -70, 50, -70) - 0.0) < 1.0      # due north
    # same-latitude target: great-circle initial bearing is slightly poleward of due east (~85 deg at 30N)
    assert 83.0 < tc_to_block_bearing(30, -70, 30, -50) < 90.0


def test_add_block_consistency_and_classify():
    # synthetic stall: 10 points, translation ~3 km/h for >48 h, block due north, westward anomaly
    t = pd.date_range("2017-08-27", periods=12, freq="6h")
    perts = pd.DataFrame(dict(
        time=t, ib_lat=28.0, ib_lon=-97.0, trans_speed_kmh=3.0,
        anom_u_ms=-4.0, anom_v_ms=0.0, anom_mag_ms=4.0, s_parallel_clim_ms=-4.0,
        block_dist_km=900.0, block_id=1))
    events = pd.DataFrame([dict(block_id=1, centroid_lat=45.0, centroid_lon=-97.0, start=t[0], end=t[-1],
                                duration_days=9, peak_area_km2=5e6, max_zscore=3.0)])
    p2 = add_block_consistency(perts, events)
    assert "dyn_consistency_cos" in p2 and p2["dyn_consistency_cos"].iloc[0] > 0.9   # westward anomaly, N block
    cls = classify_storm(p2, DEFAULTS)
    assert cls["stall"] and cls["block_nearby"] and cls["dynamically_consistent"]
    assert cls["label"] == "block_associated_stall"


def test_classify_fast_mover_is_not_block_associated():
    t = pd.date_range("2008-09-10", periods=12, freq="6h")
    perts = pd.DataFrame(dict(
        time=t, ib_lat=25.0, ib_lon=-90.0, trans_speed_kmh=25.0,         # fast -> no stall
        anom_u_ms=1.0, anom_v_ms=2.0, anom_mag_ms=2.236, s_parallel_clim_ms=1.5,
        block_dist_km=800.0, block_id=1, dyn_consistency_cos=0.2))
    cls = classify_storm(perts, DEFAULTS)
    assert not cls["stall"] and not cls["deflection"]
    assert cls["label"] == "no_unusual_motion"
