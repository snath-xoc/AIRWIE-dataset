# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Tests for TC-motion diagnostics and the instrumented detector."""

import numpy as np
import pandas as pd

from airwie.diagnostics import diagnose_detection_at
from airwie.tc_motion import max_duration_below, translation_velocity
from airwie.tc_tracker import DEFAULT_CFG
from tests._fixtures import TIMES, build_ds


def test_translation_velocity_eastward():
    t = pd.date_range("2017-08-20", periods=6, freq="6h")
    g = pd.DataFrame(dict(time=t, lat=0.0, lon=np.arange(6).astype(float)))   # 1 deg east / 6 h at equator
    out = translation_velocity(g, smooth_points=1)
    assert abs(out["trans_speed_kmh"].iloc[2] - 18.53) < 0.5                  # 111.195 km / 6 h
    assert abs(out["trans_bearing"].iloc[2] - 90.0) < 1.0                     # due east


def test_translation_velocity_stationary():
    t = pd.date_range("2017-08-20", periods=6, freq="6h")
    g = pd.DataFrame(dict(time=t, lat=28.0, lon=-95.0))
    out = translation_velocity(g, smooth_points=1)
    assert float(np.nanmax(out["trans_speed_kmh"])) < 0.5


def test_max_duration_below_counts_time_not_points():
    t = pd.date_range("2017-08-20", periods=8, freq="6h")
    v = [5, 1, 1, 1, 5, 5, 1, 5]                       # a 3-point low run = 2 intervals = 12 h
    hours, t0, t1 = max_duration_below(v, t, threshold=2.0)
    assert abs(hours - 12.0) < 1e-6
    assert t0 == t[1] and t1 == t[3]


def test_max_duration_below_breaks_on_time_gap():
    # same low values but with the middle timestamp missing -> run must break, not bridge the gap
    t = pd.to_datetime(["2017-08-20 00:00", "2017-08-20 06:00", "2017-08-21 06:00", "2017-08-21 12:00"])
    v = [1, 1, 1, 1]                                    # 24 h gap between pts 2 and 3
    hours, _, _ = max_duration_below(v, t, threshold=2.0, max_gap_factor=1.5)
    assert abs(hours - 6.0) < 1e-6                      # longest unbroken run is just pts 1-2 (6 h)


def test_diagnose_detection_gates():
    ds, truth = build_ds()
    cfg = dict(DEFAULT_CFG)
    import airwie.pipeline as pipe
    t = TIMES[12]
    fields, grid = pipe.read_step_fields(ds, t, cfg)
    i = list(TIMES).index(t)
    # strong storm A -> detected
    la, lo = truth[i]["A"]
    a = diagnose_detection_at(fields, grid, la, (lo + 180) % 360 - 180, cfg)
    assert a["detected"] is True and a["first_fail"] == ""
    # cold-core decoy at (38, 200 -> -160) -> fails on warm_core
    d = diagnose_detection_at(fields, grid, 38.0, -160.0, cfg)
    assert d["detected"] is False and d["first_fail"] == "warm_core"


def test_bearing_to_uv_and_angle():
    from airwie.diagnostics import _angle_between, _bearing_to_uv
    u, v = _bearing_to_uv(10.0, 90.0)                      # due east, 10 m/s
    assert abs(u - 10.0) < 1e-6 and abs(v) < 1e-6
    u, v = _bearing_to_uv(5.0, 0.0)                        # due north
    assert abs(u) < 1e-6 and abs(v - 5.0) < 1e-6
    assert abs(_angle_between(1, 0, 0, 1) - 90.0) < 1e-6   # east vs north
    assert abs(_angle_between(1, 0, 1, 0)) < 1e-6          # identical
    assert abs(_angle_between(1, 0, -1, 0) - 180.0) < 1e-6
    assert np.isnan(_angle_between(0, 0, 1, 0))            # zero vector -> nan


def test_per_timestep_vectors_and_residual():
    from airwie import config as cfgmod
    from airwie.diagnostics import per_timestep_diagnostics
    ds, truth = build_ds()
    conf = cfgmod.load_config()
    cfg = cfgmod.tc_cfg_from(conf)
    ref = pd.DataFrame(dict(time=TIMES,
                            lat=[truth[i]["A"][0] for i in range(len(TIMES))],
                            lon=[(truth[i]["A"][1] + 180) % 360 - 180 for i in range(len(TIMES))],
                            wind_kt=120.0, mslp_hpa=915.0, nature="TS"))
    out = per_timestep_diagnostics(ds, ref, cfg, cfgmod.block_cfg_from(conf), step_hours=cfg["step_hours"])
    assert len(out) == len(TIMES)
    assert out["detected"].mean() > 0.6
    for col in ["trans_u_ms", "trans_v_ms", "trans_mag_ms", "trans_bearing_deg",
                "steer_minus_trans_u_ms", "steer_minus_trans_v_ms", "steer_trans_residual_ms",
                "steer_trans_angle_deg"]:
        assert col in out.columns
    # residual vector identity: steer - trans == residual, componentwise
    r = out.dropna(subset=["trans_u_ms", "steer_trans_residual_ms"]).iloc[len(out) // 2]
    assert abs((r["steer_u_ms"] - r["trans_u_ms"]) - r["steer_minus_trans_u_ms"]) < 0.05
    assert abs(np.hypot(r["steer_minus_trans_u_ms"], r["steer_minus_trans_v_ms"]) - r["steer_trans_residual_ms"]) < 0.05


def test_climatological_steering_loo_and_samples():
    from airwie import config as cfgmod
    from airwie.steering import climatological_steering
    bcfg = cfgmod.block_cfg_from(cfgmod.load_config())
    ds, _ = build_ds()                                     # synthetic ds has only 2005
    # without LOO, 2005 is inside 1991-2020 -> doy_window=2 gives ~5 samples
    uc, vc, n = climatological_steering(ds, 25.0, 281.0, pd.Timestamp("2005-08-22 12:00"), (1991, 2020), bcfg)
    assert n == 5 and np.isfinite(uc) and np.isfinite(vc)
    # leave-one-year-out removes 2005 -> no samples remain in a 2005-only dataset -> graceful NaN
    uc2, vc2, n2 = climatological_steering(ds, 25.0, 281.0, pd.Timestamp("2005-08-22 12:00"), (1991, 2020),
                                           bcfg, exclude_year=2005)
    assert n2 == 0 and np.isnan(uc2) and np.isnan(vc2)
