# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Physical-impact layer: area weighting, hourly-accumulation convention, storm-following swath, rainfall
and wind extremes, percentile labels, and a mocked end-to-end of the driver (ERA5 reader stubbed)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airwie import impact_labels as il
from airwie import precip as pr
from airwie import wind as wd
from airwie.coastline import CoastlineIndex

ROOT = Path(__file__).resolve().parents[1]


def _stationary_track(lat0, lon0, start="2017-08-25", hours=120):
    t = pd.date_range(start, periods=hours // 6 + 1, freq="6h")
    return pd.DataFrame(dict(time=t, lat=[lat0] * len(t), lon=[lon0] * len(t)))


def _box(lat0, lon0, half=2.0, res=0.25):
    lat = np.arange(lat0 - half, lat0 + half + 1e-9, res)
    lon = np.arange(lon0 - half, lon0 + half + 1e-9, res)
    return lat, lon


# ----------------------------------------------------------------------------- area weighting
def test_cell_area_sums_to_earth():
    lat = np.arange(-89.5, 90, 1.0)
    lon = np.arange(0.5, 360, 1.0)
    tot = pr.cell_areas_km2(lat, lon).sum()
    assert abs(tot - 5.10e8) / 5.10e8 < 0.01            # Earth's surface area within 1%


def test_cell_area_cos_latitude():
    lat = np.array([0.0, 60.0])
    lon = np.array([0.0, 1.0])
    a = pr.cell_areas_km2(lat, lon)
    assert a[0, 0] > a[1, 0]                             # equatorial cell larger than 60N cell
    assert abs(a[1, 0] / a[0, 0] - np.cos(np.radians(60))) < 0.02


# ----------------------------------------------------------------------------- accumulation convention
def test_hourly_accumulation_rolling_sum():
    lat, lon = _box(25.0, -90.0, half=1.0)
    trk = _stationary_track(25.0, -90.0, start="2017-08-25", hours=150)
    times = pd.date_range("2017-08-25", periods=130, freq="1h")
    precip = np.full((len(times), len(lat), len(lon)), 4.0)   # 4 mm/h everywhere
    m = pr.rainfall_metrics(precip, times, lat, lon, trk, land=None, radius_km=500.0)
    assert abs(m["max_24h_rain_mm"] - 96.0) < 1e-6           # 24 h x 4 mm
    assert abs(m["max_72h_rain_mm"] - 288.0) < 1e-6          # 72 h x 4 mm
    assert abs(m["max_120h_rain_mm"] - 480.0) < 1e-6         # 120 h x 4 mm


def test_area_ge_200mm_uses_area_weight():
    lat, lon = _box(25.0, -90.0, half=1.0)
    trk = _stationary_track(25.0, -90.0, start="2017-08-25", hours=150)
    times = pd.date_range("2017-08-25", periods=130, freq="1h")
    precip = np.full((len(times), len(lat), len(lon)), 4.0)   # 288 mm/72h > 200 everywhere in swath
    m = pr.rainfall_metrics(precip, times, lat, lon, trk, land=None, radius_km=500.0)
    swath_area = pr.cell_areas_km2(lat, lon).sum()
    assert 0 < m["max_area_ge200mm_72h_km2"] <= swath_area + 1


# ----------------------------------------------------------------------------- swath mask
def test_swath_mask_radius():
    lat, lon = _box(20.0, 140.0, half=5.0)
    trk = _stationary_track(20.0, 140.0, start="2016-07-28", hours=12)
    times = pd.date_range("2016-07-28", periods=5, freq="1h")
    mask = pr.swath_mask(times, lat, lon, trk, radius_km=300.0)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    from airwie.tc_tracker import haversine_km
    d = haversine_km(20.0, 140.0, LAT, LON)
    assert mask[0][d <= 300.0].all() and not mask[0][d > 300.0].any()


# ----------------------------------------------------------------------------- wind extremes
def test_wind_metrics_constant_field():
    lat, lon = _box(30.0, -70.0, half=2.0)
    trk = _stationary_track(30.0, -70.0, start="2012-10-28", hours=24)
    times = pd.date_range("2012-10-28", periods=24, freq="1h")
    u = np.full((len(times), len(lat), len(lon)), 20.0)
    v = np.zeros_like(u)
    w = wd.wind_metrics(u, v, times, lat, lon, trk, land=None, radius_km=500.0)
    assert abs(w["max_10m_wind_ms"] - 20.0) < 1e-6
    assert w["max_area_gt17_ms_km2"] > 0                      # 20 >= 17 over the swath
    assert w["max_area_gt25_ms_km2"] == 0.0                   # 20 < 25
    assert w["strong_wind_hours"] == 24.0                     # every hour strong


# ----------------------------------------------------------------------------- labels
def test_percentile_labels_and_missing_coastal():
    df = pd.DataFrame(dict(
        sid=list("abcd"),
        max_72h_rain_mm=[100, 200, 300, 400],
        max_120h_rain_mm=[150, 250, 350, 450],
        sustained_heavy_rain_hours=[10, 20, 30, 40],
        max_land_area_gt33_ms_km2=[0.0, 1e4, 2e4, 3e4],
        max_coastal_residual_m=[np.nan, np.nan, np.nan, np.nan]))
    out = il.add_impact_labels(il.add_percentile_ranks(df))
    assert out["extreme_rainfall"].is_monotonic_increasing
    assert out["extreme_coastal_water_level"].isna().all()    # no obs -> missing, never 0
    # compound ignores the all-missing coastal dimension but uses the others
    assert out["compound_physical_extremes"].notna().all()


# ----------------------------------------------------------------------------- mocked end-to-end driver
class _FakeReader:
    def __init__(self, p=4.0, w=22.0, res=0.25):
        self.p, self.w, self.res = p, w, res

    def _grid(self, t0, t1, box):
        lat = np.arange(box[0], box[1] + 1e-9, self.res)
        lon = np.arange(box[2], box[3] + 1e-9, self.res)
        times = pd.date_range(pd.Timestamp(t0), pd.Timestamp(t1), freq="1h")
        return times, lat, lon

    def precip_box(self, t0, t1, box):
        times, lat, lon = self._grid(t0, t1, box)
        return np.full((len(times), len(lat), len(lon)), self.p), times, lat, lon

    def wind_box(self, t0, t1, box):
        times, lat, lon = self._grid(t0, t1, box)
        u = np.full((len(times), len(lat), len(lon)), self.w)
        return u, np.zeros_like(u), times, lat, lon


def _load_driver():
    spec = importlib.util.spec_from_file_location("airwie_physical_impacts",
                                                  ROOT / "scripts" / "airwie_physical_impacts.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["airwie_physical_impacts"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not CoastlineIndex.available(), reason="global_land_mask not installed")
def test_driver_end_to_end(tmp_path):
    coast = CoastlineIndex.build(resolution_deg=0.5)
    # two storms: Harvey SID near the Texas coast, and a Pacific storm
    ref_rows = []
    for sid, lat0, lon0, start in [("2017228N14314", 28.0, -96.0, "2017-08-25"),
                                   ("2015200N10150", 15.0, 150.0, "2015-07-19")]:
        t = pd.date_range(start, periods=13, freq="6h")
        for tt in t:
            ref_rows.append(dict(sid=sid, season=int(start[:4]), basin="NA" if lon0 < 0 else "WP",
                                 time=tt, lat=lat0, lon=lon0, wind_kt=60))
    ref = pd.DataFrame(ref_rows)
    rp = tmp_path / "reference_snapshot.csv"; ref.to_csv(rp, index=False)

    cand = pd.DataFrame([
        dict(sid="2017228N14314", season=2017, basin="NA", episode_pass=True, motion_type="stall",
             genesis=pd.Timestamp("2017-08-25"), lysis=pd.Timestamp("2017-08-28"),
             episode_interaction_start=pd.Timestamp("2017-08-25 12:00"),
             episode_interaction_end=pd.Timestamp("2017-08-27 12:00")),
        dict(sid="2015200N10150", season=2015, basin="WP", episode_pass=True, motion_type="stall",
             genesis=pd.Timestamp("2015-07-19"), lysis=pd.Timestamp("2015-07-22"),
             episode_interaction_start=pd.Timestamp("2015-07-19 12:00"),
             episode_interaction_end=pd.Timestamp("2015-07-21 12:00"))])
    cp = tmp_path / "airwie_candidates.csv"; cand.to_csv(cp, index=False)

    mod = _load_driver()
    mod.main(["--candidates", str(cp), "--reference", str(rp), "--out", str(tmp_path),
              "--radius-km", "500", "--sensitivity-radius-km", "800"],
             reader=_FakeReader(), coast=coast)

    for f in ["airwie_physical_impacts.csv", "rainfall_ranking.csv", "wind_ranking.csv",
              "coastal_water_level_observations.csv", "physical_impact_comparison.md"]:
        assert (tmp_path / f).exists(), f"missing output {f}"
    imp = pd.read_csv(tmp_path / "airwie_physical_impacts.csv", keep_default_na=False,
                      na_values=["", "NaN", "nan"])
    assert len(imp) == 2
    assert abs(float(imp.loc[imp["sid"] == "2017228N14314", "max_72h_rain_mm"].iloc[0]) - 288.0) < 1.0
    # Harvey sits on the Texas coast -> land-restricted rainfall is finite
    assert np.isfinite(float(imp.loc[imp["sid"] == "2017228N14314", "max_72h_rain_land_mm"].iloc[0]))
    comp = (tmp_path / "physical_impact_comparison.md").read_text()
    assert "Harvey" in comp and "Sandy" in comp
    # coastal stub: never zero surge
    cws = pd.read_csv(tmp_path / "coastal_water_level_observations.csv")
    assert (cws["status"] == "no_observations").all()
    assert cws["max_coastal_residual_m"].isna().all()
    # Task 8 selection comparison written
    assert (tmp_path / "impact_selection_comparison.csv").exists()


# ----------------------------------------------------------------------------- Task-required edge cases
def test_incomplete_rainfall_window_is_missing_not_low():
    # only 30 hours of data: 24 h accumulation is valid, 72 h / 120 h must be NaN (missing), never a
    # partial sum that would read as "low rainfall"
    lat, lon = _box(25.0, -90.0, half=1.0)
    trk = _stationary_track(25.0, -90.0, start="2017-08-25", hours=48)
    times = pd.date_range("2017-08-25", periods=30, freq="1h")
    precip = np.full((len(times), len(lat), len(lon)), 5.0)
    m = pr.rainfall_metrics(precip, times, lat, lon, trk, land=None, radius_km=500.0)
    assert abs(m["max_24h_rain_mm"] - 120.0) < 1e-6
    assert np.isnan(m["max_72h_rain_mm"]) and m["cov_72h"] is False
    assert np.isnan(m["max_120h_rain_mm"]) and m["cov_120h"] is False


def test_footprint_and_box_boundaries():
    from airwie.era5_impacts import box_contains_footprint, swath_box
    lat, lon = _box(20.0, 140.0, half=6.0)
    trk = _stationary_track(20.0, 140.0, start="2016-07-28", hours=12)
    times = pd.date_range("2016-07-28", periods=4, freq="1h")
    fp = pr.footprint_mask(times, lat, lon, trk, radius_km=300.0)
    from airwie.tc_tracker import haversine_km
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    d = haversine_km(20.0, 140.0, LAT, LON)
    assert fp[d <= 300.0].all() and not fp[d > 300.0].any()
    box = swath_box(trk, radius_km=300.0)
    assert box_contains_footprint(box, trk, 300.0)[0]
    too_small = (19.9, 20.1, 139.9, 140.1)                   # cannot contain a 300 km disc
    assert not box_contains_footprint(too_small, trk, 300.0)[0]


def test_missing_land_mask_is_not_zero_exceedance():
    lat, lon = _box(25.0, -50.0, half=2.0)                   # open ocean -> no land in box
    trk = _stationary_track(25.0, -50.0, start="2012-09-01", hours=24)
    times = pd.date_range("2012-09-01", periods=24, freq="1h")
    land = np.zeros((len(lat), len(lon)), bool)              # explicitly no land
    u = np.full((len(times), len(lat), len(lon)), 40.0); v = np.zeros_like(u)
    w = wd.wind_metrics(u, v, times, lat, lon, trk, land=land, radius_km=500.0)
    assert np.isnan(w["max_land_area_gt33_ms_km2"]) and w["land_in_box"] is False
    assert w["max_area_gt33_ms_km2"] > 0                     # open-ocean exceedance still measured
    precip = np.full((len(times), len(lat), len(lon)), 4.0)
    m = pr.rainfall_metrics(precip, times, lat, lon, trk, land=land, radius_km=500.0)
    assert np.isnan(m["max_72h_rain_land_mm"]) and m["land_in_footprint"] is False


def test_coastline_crossing_box_is_small():
    from airwie.era5_impacts import box_contains_footprint, swath_box

    # a track straddling the 0/360 seam (358 -> 2 deg E) must yield a small contiguous box, not ~360 wide
    t = pd.date_range("2019-03-10", periods=5, freq="6h")
    trk = pd.DataFrame(dict(time=t, lat=[-18, -18, -18, -18, -18], lon=[358, 359, 0, 1, 2]))
    box = swath_box(trk, radius_km=300.0)
    _lat_min, _lat_max, lon_min, lon_max = box
    assert (lon_max - lon_min) < 20.0                        # contiguous, not wrapped to ~360
    assert box_contains_footprint(box, trk, 300.0)[0]


# ----------------------------------------------------------------------------- NOAA CO-OPS ingestion
class _FakeCoops:
    def __init__(self, with_obs=True, with_pred=True):
        self.with_obs, self.with_pred = with_obs, with_pred

    def stations(self):
        return pd.DataFrame([dict(id="8518750", name="The Battery", lat=40.70, lng=-74.014)])

    def series(self, station, begin, end, product, datum="MSL"):
        t = pd.date_range(begin, periods=48, freq="1h")
        if product == "water_level":
            if not self.with_obs:
                return pd.DataFrame(columns=["time", "value"])
            v = 1.0 + 2.5 * np.exp(-((np.arange(48) - 24) ** 2) / 8.0)   # 2.5 m surge peak
            return pd.DataFrame(dict(time=t, value=v))
        if not self.with_pred:
            return pd.DataFrame(columns=["time", "value"])
        return pd.DataFrame(dict(time=t, value=1.0 + 0.3 * np.sin(np.arange(48))))  # tide ~+/-0.3 m


def test_coops_residual_and_datum():
    from airwie import coastal_water as cwm
    trk = pd.DataFrame(dict(time=pd.date_range("2012-10-28", periods=8, freq="6h"),
                            lat=[39.5] * 8, lon=[-74.2] * 8))
    rec = cwm.storm_water_levels(_FakeCoops(), "2012296N14283", trk,
                                 landfall_time=pd.Timestamp("2012-10-30 00:00"), datum="MSL")
    assert rec["status"] == "ok" and rec["n_gauges_valid"] == 1
    assert rec["water_level_datum"] == "MSL" and rec["station_id"] == "8518750"
    assert rec["max_coastal_residual_m"] > 1.5                # ~2.5 m surge minus small tide
    assert rec["residual_method"] == "observed_minus_coops_prediction"


def test_missing_gauge_observations_never_zero():
    from airwie import coastal_water as cwm

    # no observations available -> status no_observations, NaN (never 0)
    trk = pd.DataFrame(dict(time=pd.date_range("2012-10-28", periods=8, freq="6h"),
                            lat=[39.5] * 8, lon=[-74.2] * 8))
    rec = cwm.storm_water_levels(_FakeCoops(with_obs=False), "x", trk, landfall_time=None)
    assert rec["status"] == "no_observations" and rec["n_gauges_valid"] == 0
    assert np.isnan(rec["max_coastal_residual_m"]) and np.isnan(rec["max_total_water_level_m"])
    # the offline default path is all-missing too
    cand = pd.DataFrame([dict(sid="a", season=2012, basin="NA"), dict(sid="b", season=2015, basin="WP")])
    tab = cwm.gauge_observations(cand, do_fetch=False)
    assert (tab["status"] == "no_observations").all() and tab["max_coastal_residual_m"].isna().all()


# ----------------------------------------------------------------------------- Sandy verification
@pytest.mark.skipif(not CoastlineIndex.available(), reason="global_land_mask not installed")
def test_sandy_landward_and_landfall_timing():
    from airwie import landfall as lf
    coast = CoastlineIndex.build(resolution_deg=0.25)
    # representative Sandy track (IBTrACS 2012296N14283): approaching NJ from the SE and moving NW onto
    # land near Brigantine around 2012-10-30 00Z. 6-hourly, lon increasing toward 0 (westward = landward).
    t = pd.date_range("2012-10-29 00:00", periods=6, freq="6h")
    lat = [36.0, 37.0, 38.0, 38.8, 39.5, 40.1]
    lon = [-72.0, -72.6, -73.2, -73.9, -74.6, -75.2]         # moving WNW toward the US east coast
    g6 = pd.DataFrame(dict(time=t, lat=lat, lon=lon, wind_kt=[70, 70, 65, 65, 60, 45],
                           trans_speed_kmh=[35] * 6, trans_bearing=[305] * 6))  # ~WNW heading
    stall = np.zeros(6, bool); defl = np.ones(6, bool)
    cl = lf.coastal_landfall(g6, coast, t[1], t[5], stall, 8.0, 48.0)
    assert cl["made_landfall"] is True
    lf_time = pd.Timestamp(cl["first_landfall_time"])
    assert pd.Timestamp("2012-10-29 12:00") <= lf_time <= pd.Timestamp("2012-10-30 12:00")
    lw = lf.landward_deflection(g6, coast, t[1], t[5], 8.0)
    assert lw["landward_deflection"] is True and lw["approached_coast_km"] > 0
    assert cl["coastal_setting"] is True


def test_coops_observations_without_predictions_no_merge_error():
    # observations present but NO tide predictions (the crash case): must not raise, residual is NaN,
    # total water level still recorded, status ok.
    from airwie import coastal_water as cwm
    trk = pd.DataFrame(dict(time=pd.date_range("2012-10-28", periods=8, freq="6h"),
                            lat=[39.5] * 8, lon=[-74.2] * 8))
    rec = cwm.storm_water_levels(_FakeCoops(with_pred=False), "2012296N14283", trk,
                                 landfall_time=pd.Timestamp("2012-10-30"), datum="MSL")
    assert rec["status"] == "ok" and rec["n_gauges_valid"] == 1
    assert np.isnan(rec["max_coastal_residual_m"])
    assert rec["max_total_water_level_m"] > 0 and rec["residual_method"] == "observed_only_no_prediction"
