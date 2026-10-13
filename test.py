"""
Synthetic-data tests for the ERA5 Cat-5 x blocking pipeline. No network needed.
Run:  python test_era5_blocking_pipeline.py

Covers: category boundaries; tracker on ERA5-like fields (ARCO layout: Pa pressure, descending lat,
0..360 lon, pressure-level dim) including a warm-core/cold-core decoy and a storm crossing the 0/360
seam; Z500 blocking incl. warming-trend immunity, short/small decoys and a seam-straddling block;
block/stall compound logic; the I/O reader functions on a tiny dataset; and an end-to-end
tracks -> storms -> compound run through the real stage functions.
"""

import os
import tempfile

import numpy as np
import pandas as pd
import xarray as xr

import era5_vs_IBTRACS as val
import overall_pipeline as pipe
from blocking_tracker import (DEFAULT_BLOCK_CFG, assess_compound,
                              build_climatology, detect_blocks,
                              standardised_anomaly)
from TC_tracker import (DEFAULT_CFG, category_from_pressure_hpa,
                        category_from_wind_kt, combine_categories,
                        haversine_km)


def check(cond, msg):
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        raise AssertionError(msg)


# ------------------------------------------------------------------ 1. categories
def test_categories():
    w = [63.9, 64, 82.9, 83, 95.9, 96, 112.9, 113, 136.9, 137, 190, np.nan]
    check(list(category_from_wind_kt(w)) == [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0], "SS wind-bin boundaries")
    p = [1000, 989, 980, 979, 965, 964, 945, 944, 920, 919, np.nan]
    check(list(category_from_pressure_hpa(p)) == [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 0], "pressure-bin boundaries")
    cw, cp = np.array([5, 2]), np.array([3, 4])
    check(list(combine_categories(cw, cp, "either")) == [5, 4] and list(combine_categories(cw, cp, "both")) == [3, 2]
          and list(combine_categories(cw, cp, "wind")) == [5, 2], "category modes either/both/wind")


# ------------------------------------------------------------------ 2. synthetic ERA5-like dataset
LAT = np.arange(56, -56.01, -0.5)                 # descending, like ARCO-ERA5
LON = np.arange(0, 360, 0.5)
LEVELS = [200, 300, 500, 850]
T0 = pd.Timestamp("2005-08-20 00:00")
NSTEP = 24
TIMES = pd.date_range(T0, periods=NSTEP, freq="6h")
LATG, LONG = np.meshgrid(LAT, LON, indexing="ij")
PATCH = (26.0, 281.0)                              # weak-steering patch over TC-A's stall location


def _vortex(lat0, lon0, vmax, depth_hpa, warm=True, hemi=1):
    r = haversine_km(lat0, lon0, LATG, LONG)
    dlon = (LONG - lon0 + 180) % 360 - 180
    dx, dy = dlon * 111.195 * np.cos(np.radians(lat0)), (LATG - lat0) * 111.195
    rr = np.maximum(np.hypot(dx, dy), 1.0)
    Rm = 120.0
    v = vmax * (rr / Rm) * np.exp(1 - rr / Rm)
    u_t, v_t = -v * dy / rr * hemi, v * dx / rr * hemi
    g = np.exp(-(r / (3.0 * 111.195)) ** 2)
    return dict(dp=depth_hpa * 100 * g, u=u_t, v=v_t, dz300=(400.0 * g if warm else 0 * g))


def build_ds():
    d_patch = haversine_km(PATCH[0], PATCH[1], LATG, LONG) / 111.195
    w = np.exp(-(d_patch / 9.0) ** 6)
    u_bg = (-8.0 + 8.5 * w).astype(np.float32)           # -8 m/s everywhere, ~0.5 m/s inside the patch
    nt = NSTEP
    mslp = np.full((nt, len(LAT), len(LON)), 101200.0, np.float32)
    u10 = np.zeros_like(mslp); v10 = np.zeros_like(mslp)
    lev = {k: np.zeros((nt, len(LEVELS), len(LAT), len(LON)), np.float32) for k in "uvz"}
    z_base = {200: 120000.0, 300: 95000.0, 500: 55000.0, 850: 14000.0}
    for k, L in enumerate(LEVELS):
        lev["z"][:, k] = z_base[L]
        lev["u"][:, k] = u_bg if L in (200, 850) else 0.0
    truth = {}
    for i in range(nt):
        # TC-A: Cat-5-strength, moves WNW for 8 steps then stalls inside the weak-steering patch
        la_a = 20.0 + 6.0 * min(i, 8) / 8.0
        lo_a = 290.0 - 9.0 * min(i, 8) / 8.0
        # TC-B: moderate, fast, crosses the 0/360 seam
        la_b, lo_b = 15.0, (5.0 - 1.2 * i) % 360
        # decoy: strong cold-core low (no warm core) -- must be rejected
        la_d, lo_d = 38.0, 200.0
        truth[i] = dict(A=(la_a, lo_a), B=(la_b, lo_b))
        for name, (la, lo), vmax, dep, warm in [("A", (la_a, lo_a), 85.0, 100.0, True),
                                                ("B", (la_b, lo_b), 45.0, 35.0, True),
                                                ("D", (la_d, lo_d), 30.0, 40.0, False)]:
            vx = _vortex(la, lo, vmax, dep, warm)
            mslp[i] -= vx["dp"].astype(np.float32)
            u10[i] += vx["u"].astype(np.float32); v10[i] += vx["v"].astype(np.float32)
            k850 = LEVELS.index(850)
            lev["u"][i, k850] += 1.15 * vx["u"].astype(np.float32)
            lev["v"][i, k850] += 1.15 * vx["v"].astype(np.float32)
            lev["z"][i, LEVELS.index(300)] += vx["dz300"].astype(np.float32)
    ds = xr.Dataset(
        {"mean_sea_level_pressure": (("time", "latitude", "longitude"), mslp),
         "10m_u_component_of_wind": (("time", "latitude", "longitude"), u10),
         "10m_v_component_of_wind": (("time", "latitude", "longitude"), v10),
         "u_component_of_wind": (("time", "level", "latitude", "longitude"), lev["u"]),
         "v_component_of_wind": (("time", "level", "latitude", "longitude"), lev["v"]),
         "geopotential": (("time", "level", "latitude", "longitude"), lev["z"])},
        coords=dict(time=TIMES, level=LEVELS, latitude=LAT, longitude=LON))
    return ds, truth


# ------------------------------------------------------------------ 3. tracker on synthetic fields
def test_tracker(ds, truth):
    from era5_tc_tracker import (category_diagnostic, detect_candidates,
                                 link_tracks, summarize_tracks)
    cfg = dict(DEFAULT_CFG)
    frames = []
    for t in TIMES:
        fields, grid = pipe.read_step_fields(ds, t, cfg)
        check(fields["mslp"].max() < 2000, "MSLP converted Pa -> hPa") if t == TIMES[0] else None
        frames.append(detect_candidates(fields, grid, t, cfg))
    cands = pd.concat(frames, ignore_index=True)
    check(not ((cands.lat.sub(38).abs() < 3) & (cands.lon.sub(-160).abs() < 3)).any(),
          "cold-core decoy low rejected by warm-core test")
    check(len(cands) == 2 * NSTEP, f"exactly 2 candidates/step recovered ({len(cands)} over {NSTEP} steps)")
    err = []
    for i, t in enumerate(TIMES):
        c = cands[cands.time == t]
        for key in ("A", "B"):
            la, lo = truth[i][key]
            d = haversine_km(la, (lo + 180) % 360 - 180, c.lat.values, c.lon.values).min()
            err.append(d)
    check(max(err) < 60, f"centre position error < 60 km everywhere (max {max(err):.0f} km; crosses 0/360 seam)")
    tracks = link_tracks(cands, cfg)
    check(tracks.track_id.nunique() == 2, "linked into exactly 2 tracks (incl. seam-crossing storm)")
    pts, storms = summarize_tracks(tracks, cfg)
    storms = storms.sort_values("era5_vmax_kt", ascending=False).reset_index(drop=True)
    check(storms.loc[0, "era5_category"] == 5 and storms.loc[0, "cat_wind"] == 5 and storms.loc[0, "cat_pressure"] == 5,
          f"strong storm is ERA5 Cat5 on wind AND pressure ({storms.loc[0, 'era5_vmax_kt']:.0f} kt, "
          f"{storms.loc[0, 'era5_min_mslp_hpa']:.0f} hPa)")
    check(storms.loc[1, "era5_category"] == 2, f"moderate storm is Cat2 ({storms.loc[1, 'era5_vmax_kt']:.0f} kt, "
          f"{storms.loc[1, 'era5_min_mslp_hpa']:.0f} hPa)")
    print(category_diagnostic(storms))
    return tracks, pts, storms


# ------------------------------------------------------------------ 4. blocking
def _daily_z(seed=0):
    lat = np.arange(-90, 90.01, 2.5)
    lon = np.arange(0, 360, 2.5)
    times = pd.date_range("2000-01-01 12:00", "2003-12-31 12:00", freq="D")
    rng = np.random.default_rng(seed)
    n = len(times)
    doy = times.dayofyear.to_numpy()
    z = 5500 + 60 * np.cos(2 * np.pi * doy / 365.25)[:, None, None] * np.ones((1, len(lat), len(lon)))
    z = z + 0.02 * np.arange(n)[:, None, None]                      # warming-like secular rise (uniform)
    z = z + rng.normal(0, 30, z.shape)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")

    def bump(lat0, lon0, s_lat, s_lon, amp, d0, d1):
        dl = (LO - lon0 + 180) % 360 - 180
        shape = amp * np.exp(-0.5 * ((LA - lat0) / s_lat) ** 2 - 0.5 * ((dl * np.cos(np.radians(lat0))) / (s_lon * np.cos(np.radians(lat0)))) ** 2)
        m = (times >= d0) & (times <= d1)
        z[m] += shape.astype(np.float32)

    bump(55, 270, 8, 15, 250, "2002-07-10 12:00", "2002-07-18 12:00")      # 9-day NH block
    bump(-60, 0, 8, 15, 250, "2001-01-05 12:00", "2001-01-12 12:00")       # 8-day block straddling 0/360
    bump(-55, 100, 8, 15, 250, "2001-06-01 12:00", "2001-06-03 12:00")     # 3-day: too short
    bump(50, 180, 2, 3, 250, "2003-03-01 12:00", "2003-03-12 12:00")       # 12-day but tiny: too small
    return z.astype(np.float32), times, lat, lon


def test_blocking():
    z, times, lat, lon = _daily_z()
    clim = build_climatology(z, times, lat)
    zs = standardised_anomaly(z, times, lat, clim)
    events, bids = detect_blocks(zs, times, lat, lon)
    print(events.to_string(index=False))
    check(len(events) == 2, f"exactly 2 qualifying blocks (short + tiny decoys and warming trend rejected): got {len(events)}")
    nh = events[events.centroid_lat > 0].iloc[0]
    check(nh.start == pd.Timestamp("2002-07-10 12:00") and nh.end == pd.Timestamp("2002-07-18 12:00") and nh.duration_days == 9,
          "NH block start/end/duration = 2002-07-10 -> 2002-07-18 (9 d)")
    check(abs(nh.centroid_lat - 55) < 6 and abs(((nh.centroid_lon - 270 + 180) % 360) - 180) < 12, "NH block centroid near (55N, 270E)")
    sh = events[events.centroid_lat < 0].iloc[0]
    check(sh.duration_days >= 7 and (abs(sh.centroid_lon) < 15 or abs(sh.centroid_lon - 360) < 15),
          f"seam-straddling block merged into ONE event, centroid lon {sh.centroid_lon:.0f}")
    check(bids[(times < "2002-07-10") & (times >= "2002-01-01")].max() == 0, "no active block cells outside event days")
    return events, bids, times, lat, lon


def test_compound(bids, times, lat, lon):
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
    check(a["compound"] and a["compound_steps"] == 20, "stalled + under block -> COMPOUND")
    check(b["block_only"] and not b["compound"] and b["stall_steps"] == 0, "fast storm under block -> block-only, not compound")
    check(c["stall_only"] and not c["compound"] and c["block_overlap_steps"] == 0, "stalled far from any block -> stall-only")
    check(not d["compound"] and d["stall_steps"] == 0, "36 h of weak steering < 48 h minimum -> no stall")
    check(e["block_overlap_steps"] == 0 and e["buffered_block_days"] >= 3,
          f"TC after block ended: no direct overlap but +/-5-day buffer sees it ({e['buffered_block_days']} days)")
    check(a["min_block_dist_km"] < 2000, f"min block distance reported ({a['min_block_dist_km']:.0f} km)")


# ------------------------------------------------------------------ 5. I/O readers + end-to-end
def test_readers():
    lat = np.arange(90, -90.01, -1.25); lon = np.arange(0, 360, 1.25)
    t = pd.date_range("2010-03-01", periods=72, freq="h")
    z = np.zeros((72, 1, len(lat), len(lon)), np.float32)
    for i in range(72):
        z[i] = i
    ds = xr.Dataset({"geopotential": (("time", "level", "latitude", "longitude"), z)},
                    coords=dict(time=t, level=[500], latitude=lat, longitude=lon))
    zz, tt, la, lo = pipe.read_daily_z500_coarse(ds, 2010)
    check(zz.shape[0] == 3 and list(zz[:, 0, 0]) == [12.0, 36.0, 60.0], "daily Z500 reader picks 12 UTC only")
    check(la[0] < la[-1] and abs(la[1] - la[0] - 2.5) < 1e-6, "daily Z500 reader returns ascending ~2.5-degree lat")


def test_end_to_end(ds):
    with tempfile.TemporaryDirectory() as td:
        pipe.OUT = td
        cfg = dict(DEFAULT_CFG)
        pipe.stage_tracks(ds, 2005, 2005, cfg, workers=2)
        pipe.stage_storms(cfg)
        storms = pd.read_csv(f"{td}/era5_tc_storm_summary.csv")
        check(len(storms) == 2 and (storms.era5_category == 5).sum() == 1, "stage_tracks/stage_storms: 2 storms, 1 Cat5")
        # hand-built block field over the stall location (2.5-degree daily grid, ascending lat)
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
        check(bool(a.compound) and a.stall_hours >= 48, f"Cat5 storm: stalled {a.stall_hours:.0f} h under block -> compound")
        check(not bool(b.compound) and b.stall_hours == 0, "fast Cat2 storm far from block: not compound, no stall")
        check(a.nearest_block_days == 11, "block metadata joined onto result")


def test_validation():
    t = pd.date_range("2005-08-20", periods=10, freq="6h")
    era5 = pd.DataFrame(dict(track_id=1, time=t, lat=20.0, lon=-60.0 + 0.5 * np.arange(10)))
    ref = pd.concat([
        pd.DataFrame(dict(sid="S1", name="X", time=t, lat=20.1, lon=-60.0 + 0.5 * np.arange(10), wind_kt=140.0, mslp_hpa=915.0)),
        pd.DataFrame(dict(sid="S2", name="Y", time=t, lat=-20.0, lon=100.0, wind_kt=60.0, mslp_hpa=990.0))])
    m = val.match_storms(era5, ref)
    check(len(m) == 1 and m.iloc[0]["sid"] == "S1", "validation matcher pairs ERA5 track with the right IBTrACS storm")


if __name__ == "__main__":
    test_categories()
    test_validation()
    ds, truth = build_ds()
    test_tracker(ds, truth)
    events, bids, times, lat, lon = test_blocking()
    test_compound(bids, times, lat, lon)
    test_readers()
    test_end_to_end(ds)
    print("\nALL TESTS PASSED")
