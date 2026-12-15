# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""TC-conditioned climatology: matching filters, per-storm weighting, bootstrap, weak-vector flag."""

import numpy as np
import pandas as pd

from airwie.tc_conditioned import (conditioned_anomaly, match_reference,
                                   tc_conditioned_climatology)


def _ref():
    # three reference storms near (28N, -95E) in late August, plus decoys to be filtered out
    rows = []
    # storm A: 10 positions, steering (u=-5, v=0)  -- long-lived, must not dominate
    for i in range(10):
        rows.append(dict(sid="A", season=2001, basin="NA", time=pd.Timestamp("2001-08-25") + pd.Timedelta(hours=6 * i),
                         lat=28.0, lon=-95.0, wind_kt=60, steer_u=-5.0, steer_v=0.0))
    # storm B: 1 position, steering (u=-1, v=0)
    rows.append(dict(sid="B", season=2003, basin="NA", time=pd.Timestamp("2003-08-26"), lat=28.5, lon=-95.5,
                     wind_kt=90, steer_u=-1.0, steer_v=0.0))
    # storm C: 1 position, steering (u=-3, v=2)
    rows.append(dict(sid="C", season=2005, basin="NA", time=pd.Timestamp("2005-08-24"), lat=27.5, lon=-94.5,
                     wind_kt=40, steer_u=-3.0, steer_v=2.0))
    # decoys: wrong basin, far away, wrong season, and the target storm/year
    rows.append(dict(sid="D", season=2004, basin="EP", time=pd.Timestamp("2004-08-25"), lat=28, lon=-95, wind_kt=60, steer_u=9, steer_v=9))
    rows.append(dict(sid="E", season=2006, basin="NA", time=pd.Timestamp("2006-08-25"), lat=10, lon=-40, wind_kt=60, steer_u=9, steer_v=9))
    rows.append(dict(sid="F", season=2007, basin="NA", time=pd.Timestamp("2007-01-25"), lat=28, lon=-95, wind_kt=60, steer_u=9, steer_v=9))
    rows.append(dict(sid="TARGET", season=2017, basin="NA", time=pd.Timestamp("2017-08-25"), lat=28, lon=-95, wind_kt=60, steer_u=9, steer_v=9))
    return pd.DataFrame(rows)


def test_matching_filters():
    r = _ref()
    m = match_reference(r, 28.0, -95.0, pd.Timestamp("2017-08-25"), "NA",
                        exclude_sid="TARGET", exclude_year=2017, radius_deg=10.0, doy_window=30)
    assert set(m["sid"]) == {"A", "B", "C"}            # EP / far / off-season / target all excluded


def test_per_storm_weighting():
    r = _ref()
    clim = tc_conditioned_climatology(r, 28.0, -95.0, pd.Timestamp("2017-08-25"), "NA",
                                      exclude_sid="TARGET", exclude_year=2017, n_boot=200, seed=1)
    # equal per-storm weight: mean of A(-5), B(-1), C(-3) = -3.0 ; NOT dominated by A's 10 points
    assert abs(clim["clim_u"] - (-3.0)) < 1e-6
    assert abs(clim["clim_v"] - (2.0 / 3.0)) < 1e-6
    assert clim["n_storms"] == 3 and clim["n_years"] == 3 and clim["n_samples"] == 12
    assert clim["insufficient"] is True               # 3 < MIN_REFERENCE_STORMS (5)
    assert clim["boot_u_std"] >= 0


def test_target_storm_excluded():
    r = _ref()
    m = match_reference(r, 28.0, -95.0, pd.Timestamp("2017-08-25"), "NA", exclude_sid="TARGET", exclude_year=2017)
    assert "TARGET" not in set(m["sid"])
    # and excluding by year alone also removes 2017
    m2 = match_reference(r, 28.0, -95.0, pd.Timestamp("2017-08-25"), "NA", exclude_year=2017)
    assert (m2["season"] != 2017).all()


def test_no_silent_radius_widening():
    r = _ref()
    m = match_reference(r, 60.0, 0.0, pd.Timestamp("2017-08-25"), "NA", radius_deg=5.0, doy_window=30)
    assert len(m) == 0                                 # nothing within 5 deg -> empty, not widened
    clim = tc_conditioned_climatology(r, 60.0, 0.0, pd.Timestamp("2017-08-25"), "NA", radius_deg=5.0)
    assert clim["insufficient"] and clim["n_storms"] == 0


def test_conditioned_anomaly_and_weak_flag():
    r = _ref()
    clim = tc_conditioned_climatology(r, 28.0, -95.0, pd.Timestamp("2017-08-25"), "NA",
                                      exclude_sid="TARGET", exclude_year=2017, n_boot=200)
    # event steering (u=-9, v=0): anomaly = event - clim(-3, 0.667) = (-6, -0.667)
    a = conditioned_anomaly(-9.0, 0.0, clim)
    assert abs(a["anom_u"] - (-6.0)) < 1e-6 and a["proj_reliable"] is True
    assert np.isfinite(a["proj"]) and np.isfinite(a["proj_boot_std"])
    # weak climatological vector -> projection flagged unreliable
    weak = dict(clim_u=0.2, clim_v=-0.1, n_storms=6)
    aw = conditioned_anomaly(3.0, 1.0, weak)
    assert aw["proj_reliable"] is False and np.isnan(aw["proj"])
