# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Ported synthetic-data suite (was test.py), now under the airwie package namespace."""

import tempfile

import numpy as np
import pandas as pd

import airwie.pipeline as pipe
import airwie.validation as val
from airwie.blocking_tracker import (DEFAULT_BLOCK_CFG, build_climatology,
                                     detect_blocks, standardised_anomaly)
from airwie.compound_events import assess_compound
from airwie.tc_tracker import (DEFAULT_CFG, category_diagnostic,
                               category_from_pressure_hpa,
                               category_from_wind_kt, combine_categories,
                               detect_candidates, haversine_km, link_tracks,
                               summarize_tracks)
from tests._fixtures import NSTEP, TIMES, build_ds, daily_z


def test_categories():
    w = [63.9, 64, 82.9, 83, 95.9, 96, 112.9, 113, 136.9, 137, 190, np.nan]
    assert list(category_from_wind_kt(w)) == [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0]
    p = [1000, 989, 980, 979, 965, 964, 945, 944, 920, 919, np.nan]
    assert list(category_from_pressure_hpa(p)) == [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 0]
    cw, cp = np.array([5, 2]), np.array([3, 4])
    assert list(combine_categories(cw, cp, "either")) == [5, 4]
    assert list(combine_categories(cw, cp, "both")) == [3, 2]
    assert list(combine_categories(cw, cp, "wind")) == [5, 2]


def test_tracker():
    ds, truth = build_ds()
    cfg = dict(DEFAULT_CFG)
    frames = []
    for t in TIMES:
        fields, grid = pipe.read_step_fields(ds, t, cfg)
        if t == TIMES[0]:
            assert fields["mslp"].max() < 2000                      # Pa -> hPa conversion
        frames.append(detect_candidates(fields, grid, t, cfg))
    cands = pd.concat(frames, ignore_index=True)
    assert not ((cands.lat.sub(38).abs() < 3) & (cands.lon.sub(-160).abs() < 3)).any()   # cold-core decoy rejected
    assert len(cands) == 2 * NSTEP
    err = []
    for i, t in enumerate(TIMES):
        c = cands[cands.time == t]
        for key in ("A", "B"):
            la, lo = truth[i][key]
            err.append(haversine_km(la, (lo + 180) % 360 - 180, c.lat.values, c.lon.values).min())
    assert max(err) < 60
    tracks = link_tracks(cands, cfg)
    assert tracks.track_id.nunique() == 2
    pts, storms = summarize_tracks(tracks, cfg)
    storms = storms.sort_values("era5_vmax_kt", ascending=False).reset_index(drop=True)
    assert storms.loc[0, "era5_category"] == 5 and storms.loc[0, "cat_wind"] == 5 and storms.loc[0, "cat_pressure"] == 5
    assert storms.loc[1, "era5_category"] == 2
    assert "Cat5" in category_diagnostic(storms)


def test_blocking():
    z, times, lat, lon = daily_z()
    clim = build_climatology(z, times, lat)
    zs = standardised_anomaly(z, times, lat, clim)
    events, bids = detect_blocks(zs, times, lat, lon)
    assert len(events) == 2
    nh = events[events.centroid_lat > 0].iloc[0]
    assert nh.start == pd.Timestamp("2002-07-10 12:00") and nh.end == pd.Timestamp("2002-07-18 12:00") and nh.duration_days == 9
    assert abs(nh.centroid_lat - 55) < 6 and abs(((nh.centroid_lon - 270 + 180) % 360) - 180) < 12
    sh = events[events.centroid_lat < 0].iloc[0]
    assert sh.duration_days >= 7 and (abs(sh.centroid_lon) < 15 or abs(sh.centroid_lon - 360) < 15)
    assert bids[(times < "2002-07-10") & (times >= "2002-01-01")].max() == 0
    assert "max_zscore" in events.columns and np.isfinite(nh.max_zscore)


def test_compound():
    z, times, lat, lon = daily_z()
    clim = build_climatology(z, times, lat)
    _, bids = detect_blocks(standardised_anomaly(z, times, lat, clim), times, lat, lon)

    def mk(start, n, la, lo, steer):
        t = pd.date_range(start, periods=n, freq="6h")
        return pd.DataFrame(dict(time=t, lat=la, lon=lo, steer_speed_ms=steer))

    cfg = DEFAULT_BLOCK_CFG
    a = assess_compound(mk("2002-07-12 00:00", 20, 45.0, 270.0, 0.5), bids, times, lat, lon, 6, cfg)
    b = assess_compound(mk("2002-07-12 00:00", 20, 45.0, 270.0, 8.0), bids, times, lat, lon, 6, cfg)
    c = assess_compound(mk("2002-07-12 00:00", 20, 15.0, 140.0, 0.5), bids, times, lat, lon, 6, cfg)
    s = np.r_[np.full(6, 0.5), np.full(14, 8.0)]
    d = assess_compound(mk("2002-07-12 00:00", 20, 45.0, 270.0, s), bids, times, lat, lon, 6, cfg)
    e = assess_compound(mk("2002-07-20 00:00", 8, 45.0, 270.0, 8.0), bids, times, lat, lon, 6, cfg)
    assert a["compound"] and a["compound_steps"] == 20
    assert b["block_only"] and not b["compound"] and b["stall_steps"] == 0
    assert c["stall_only"] and not c["compound"] and c["block_overlap_steps"] == 0
    assert not d["compound"] and d["stall_steps"] == 0
    assert e["block_overlap_steps"] == 0 and e["buffered_block_days"] >= 3
    assert a["min_block_dist_km"] < 2000


def test_readers():
    import xarray as xr
    lat = np.arange(90, -90.01, -1.25); lon = np.arange(0, 360, 1.25)
    t = pd.date_range("2010-03-01", periods=72, freq="h")
    z = np.zeros((72, 1, len(lat), len(lon)), np.float32)
    for i in range(72):
        z[i] = i
    ds = xr.Dataset({"geopotential": (("time", "level", "latitude", "longitude"), z)},
                    coords=dict(time=t, level=[500], latitude=lat, longitude=lon))
    zz, tt, la, lo = pipe.read_daily_z500_coarse(ds, 2010)
    assert zz.shape[0] == 3 and list(zz[:, 0, 0]) == [12.0, 36.0, 60.0]
    assert la[0] < la[-1] and abs(la[1] - la[0] - 2.5) < 1e-6


def test_end_to_end():
    ds, _ = build_ds()
    with tempfile.TemporaryDirectory() as td:
        pipe.OUT = td
        cfg = dict(DEFAULT_CFG)
        pipe.stage_tracks(ds, 2005, 2005, cfg, workers=2)
        pipe.stage_storms(cfg)
        storms = pd.read_csv(f"{td}/era5_tc_storm_summary.csv")
        assert len(storms) == 2 and (storms.era5_category == 5).sum() == 1
        lat = np.arange(-90, 90.01, 2.5); lon = np.arange(0, 360, 2.5)
        days = pd.date_range("2005-08-20 12:00", "2005-08-30 12:00", freq="D")
        ids = np.zeros((len(days), len(lat), len(lon)), np.int32)
        LA, LO = np.meshgrid(lat, lon, indexing="ij")
        ids[:, (np.abs(LA - 40) <= 8) & (np.abs(LO - 281) <= 15)] = 1
        np.savez_compressed(f"{td}/block_ids.npz", block_ids=ids, t=days.values.astype("datetime64[ns]"), lat=lat, lon=lon)
        pd.DataFrame([dict(block_id=1, start=days[0], end=days[-1], duration_days=len(days), peak_area_km2=5e6)]).to_csv(
            f"{td}/blocking_events.csv", index=False)
        pipe.stage_compound(ds, cfg, DEFAULT_BLOCK_CFG, min_cat=2)
        out = pd.read_csv(f"{td}/cat5_block_compound_events.csv")
        a = out[out.era5_category == 5].iloc[0]
        b = out[out.era5_category == 2].iloc[0]
        assert bool(a.compound) and a.stall_hours >= 48
        assert not bool(b.compound) and b.stall_hours == 0
        assert a.nearest_block_days == 11


def test_validation_matcher():
    t = pd.date_range("2005-08-20", periods=10, freq="6h")
    era5 = pd.DataFrame(dict(track_id=1, time=t, lat=20.0, lon=-60.0 + 0.5 * np.arange(10)))
    ref = pd.concat([
        pd.DataFrame(dict(sid="S1", name="X", time=t, lat=20.1, lon=-60.0 + 0.5 * np.arange(10), wind_kt=140.0, mslp_hpa=915.0)),
        pd.DataFrame(dict(sid="S2", name="Y", time=t, lat=-20.0, lon=100.0, wind_kt=60.0, mslp_hpa=990.0))])
    m = val.match_storms(era5, ref)
    assert len(m) == 1 and m.iloc[0]["sid"] == "S1"
