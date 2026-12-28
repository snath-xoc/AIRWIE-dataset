# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
"""Unit tests for the exceptional-genesis-environment pathway (airwie.genesis_environment + driver).

No network / ARCO-ERA5: the ERA5 reader is exercised against a small synthetic global-longitude Dataset.
"""
import numpy as np
import pandas as pd
import pytest

import airwie.genesis_environment as ge
from airwie.era5_io import WindowGrid


# --------------------------------------------------------------------------- annulus + shear
def _grid(lat0=15.0, lon0=130.0, half=9.0, step=0.5):
    lat = np.arange(lat0 + half, lat0 - half - 1e-9, -step)        # descending
    lon = np.arange(lon0 - half, lon0 + half + 1e-9, step)
    return WindowGrid(lat, lon)


def test_annulus_mean_excludes_inner_and_ignores_nan():
    g = _grid()
    LAT, LON = np.meshgrid(g.lat, g.lon, indexing="ij")
    # field = 1 inside 150 km, 10 in the ring -> annulus mean must be ~10 (inner excluded)
    from airwie.tc_tracker import haversine_km
    d = haversine_km(15.0, 130.0, LAT, LON)
    field = np.where(d < 150, 1.0, 10.0)
    field[0, 0] = np.nan                                            # a NaN cell must be ignored
    assert abs(ge.annulus_mean(field, g, 15.0, 130.0, 200, 800) - 10.0) < 1e-6


def test_environmental_shear_vector_difference():
    g = _grid()
    u850 = np.full((g.nlat, g.nlon), 5.0); v850 = np.zeros((g.nlat, g.nlon))
    u200 = np.full((g.nlat, g.nlon), 20.0); v200 = np.zeros((g.nlat, g.nlon))
    sh, comp = ge.environmental_shear(u850, v850, u200, v200, g, 15.0, 130.0)
    assert abs(sh - 15.0) < 1e-4 and abs(comp["shear_u"] - 15.0) < 1e-4


def test_relative_vorticity_sign_solid_body():
    g = _grid(step=0.5)
    LAT, LON = np.meshgrid(g.lat, g.lon, indexing="ij")
    from airwie.tc_tracker import KM_PER_DEG

    # cyclonic (counter-clockwise, NH) solid-body rotation about the centre -> positive zeta
    x = (LON - 130.0) * KM_PER_DEG * np.cos(np.radians(15.0)) * 1000.0
    y = (LAT - 15.0) * KM_PER_DEG * 1000.0
    omega = 1e-5
    u = -omega * y; v = omega * x
    z = ge.relative_vorticity(u, v, g, 15.0)
    assert np.nanmean(z) > 0 and abs(np.nanmean(z) - 2 * omega) < 5e-6


def test_relative_humidity_saturated_is_full():
    # q equal to saturation specific humidity at 600 hPa, 273.15 K -> RH ~ 100 %
    t = 273.15
    es = 6.112 * np.exp(17.67 * (t - 273.15) / (t - 29.65))        # hPa
    qs = 0.622 * es / (600.0 - 0.378 * es)
    rh = ge.relative_humidity_from_qt(np.array([qs]), np.array([t]), 600.0)
    assert abs(float(rh[0]) - 100.0) < 1.5


# --------------------------------------------------------------------------- shear window stats
def test_shear_window_mean_min_and_at_genesis():
    times = pd.date_range("2004-03-20", "2004-03-22", freq="6h")
    shear = np.linspace(25, 8, len(times))
    st = ge.shear_window_stats(shear, times, "2004-03-22", lead_hours=48, low_threshold_ms=10)
    assert st["shear_min_ms"] == 8.0 and abs(st["shear_at_genesis_ms"] - 8.0) < 1e-9
    assert st["n_window_steps"] == len(times)


def test_low_shear_persistence_gap_aware():
    times = pd.date_range("2004-03-20", periods=6, freq="6h")
    shear = np.array([5.0, 5.0, 5.0, 20.0, 5.0, 5.0])              # 12 h low, break, 6 h low
    assert ge.low_shear_persistence(shear, times, 10.0) == 12.0


# --------------------------------------------------------------------------- percentiles
def test_empirical_percentile_low_and_high_with_se():
    p, n, se = ge.empirical_percentile(8.0, [5, 10, 15, 20, 25, 30], side="low")
    assert p == pytest.approx(1 / 6, abs=1e-3) and n == 6 and se > 0
    ph, _, _ = ge.empirical_percentile(8.0, [5, 10, 15, 20, 25, 30], side="high")
    assert ph == pytest.approx(5 / 6, abs=1e-3)
    assert ge.empirical_percentile(np.nan, [1, 2, 3])[0] != ge.empirical_percentile(np.nan, [1, 2, 3])[0]  # NaN


# --------------------------------------------------------------------------- genesis rarity
def _synthetic_genesis():
    rng = np.random.default_rng(1)
    rows = []
    for basin, n, (la, lo) in [("NA", 120, (15, 310)), ("WP", 200, (12, 140)), ("SA", 3, (-25, 320))]:
        for k in range(n):
            rows.append(dict(sid=f"{basin}{k:04d}", basin=basin, season=2000,
                             time=pd.Timestamp("2000-01-01"),
                             lat=la + rng.normal(0, 5), lon=lo + rng.normal(0, 8)))
    return pd.DataFrame(rows)


def test_genesis_rarity_sparse_basin_insufficient():
    rar = ge.genesis_rarity(_synthetic_genesis(), min_storms=30)
    sa = rar[rar["basin"] == "SA"]
    assert (sa["status"] == "insufficient_reference").all()
    assert sa["genesis_density_pct"].isna().all() and sa["genesis_rarity_pct"].isna().all()
    assert (rar[rar["basin"] == "NA"]["status"] == "ok").all()
    # percentiles in [0,1]
    ok = rar[rar["status"] == "ok"]
    assert ok["genesis_density_pct"].between(0, 1).all()


def test_genesis_rarity_by_basin_summary():
    by = ge.genesis_rarity_by_basin(ge.genesis_rarity(_synthetic_genesis(), min_storms=30))
    assert set(by["basin"]) == {"NA", "WP", "SA"}
    assert by[by["basin"] == "SA"]["n_storms"].iloc[0] == 3


def test_outlier_genesis_location_is_rarer():
    """A storm placed far from its basin cluster must get a higher rarity percentile than a central one."""
    df = _synthetic_genesis()
    df = pd.concat([df, pd.DataFrame([dict(sid="NAoutlier", basin="NA", season=2000,
                   time=pd.Timestamp("2000-01-01"), lat=45.0, lon=350.0)])], ignore_index=True)
    rar = ge.genesis_rarity(df, min_storms=30)
    out = rar[rar["sid"] == "NAoutlier"]["genesis_rarity_pct"].iloc[0]
    central = rar[(rar["basin"] == "NA") & (rar["sid"] != "NAoutlier")]["genesis_rarity_pct"].median()
    assert out > central


# --------------------------------------------------------------------------- candidate combination
def test_combine_requires_multiple_families():
    df = pd.DataFrame({
        "sid": ["A", "B", "C"],
        "shear_climo_pct": [0.03, 0.02, 0.5],      # A & B extreme-low shear
        "rh600_pct": [0.97, 0.5, 0.5],             # only A also moist
        "sst_pct": [0.6, 0.5, 0.5],
        "genesis_rarity_pct": [0.96, 0.5, 0.5],    # only A also unusual location
    })
    out = ge.combine_exceptional(df, tail=0.10, min_axes=3)
    r = out.set_index("sid")
    assert bool(r.loc["A", "exceptional_genesis_candidate"])       # 3 axes, 3 families
    assert not bool(r.loc["B", "exceptional_genesis_candidate"])      # 1 axis only
    assert r.loc["A", "n_exceptional_axes"] == 3


def test_single_rare_axis_never_qualifies():
    df = pd.DataFrame({"sid": ["X"], "shear_climo_pct": [0.001], "rh600_pct": [0.5],
                       "sst_pct": [0.5], "genesis_rarity_pct": [0.5]})
    out = ge.combine_exceptional(df, tail=0.10, min_axes=3)
    assert not bool(out["exceptional_genesis_candidate"].iloc[0])


# --------------------------------------------------------------------------- selection pathway
def test_assign_selection_pathway_both_one_none():
    s = pd.DataFrame({"sid": ["A", "B", "C", "D"], "blocking_pathway": [True, False, True, False],
                      "exceptional_genesis_candidate": [True, True, False, False]})
    out = ge.assign_selection_pathway(s).set_index("sid")
    assert out.loc["A", "selection_pathway"] == "blocking_interaction;exceptional_genesis_environment"
    assert out.loc["B", "selection_pathway"] == "exceptional_genesis_environment"
    assert out.loc["C", "selection_pathway"] == "blocking_interaction"
    assert out.loc["D", "selection_pathway"] == ""


# --------------------------------------------------------------------------- driver helpers + ERA5 reader
def test_driver_load_genesis_first_point_and_na_basin(tmp_path):
    import scripts.airwie_genesis_environment as drv
    p = tmp_path / "ib.csv"
    hdr = ("SID,SEASON,NUMBER,BASIN,SUBBASIN,NAME,ISO_TIME,NATURE,LAT,LON\n"
           ",Year,,,,,,,degrees_north,degrees_east\n")
    rows = ["A,2004,01,NA,MM,UNNAMED,2004-09-02 06:00:00,TS,14,-45",
            "A,2004,01,NA,MM,UNNAMED,2004-09-02 00:00:00,TS,13,-44",   # earlier -> genesis
            "B,2017,01,WP,MM,UNNAMED,2017-08-30 00:00:00,TS,12,140"]
    p.write_text(hdr + "\n".join(rows) + "\n")
    gen = drv.load_genesis(str(p), [1980, 2022])
    a = gen[gen["sid"] == "A"].iloc[0]
    assert a["basin"] == "NA" and a["lat"] == 13 and abs(a["lon"] - (360 - 44)) < 1e-6   # first point, lon%360
    assert len(drv.window_times(a["time"], 48)) == 9


def _global_syn_ds():
    """Small GLOBAL-longitude synthetic ERA5 Dataset (uniform shear 15 m/s) for the reader test."""
    import xarray as xr
    lat = np.arange(40, -40.01, -2.0)                   # descending
    lon = np.arange(0, 360, 2.0)                        # GLOBAL (Grid assumes dlon = 360/nlon)
    lev = [200, 600, 850]
    times = pd.date_range("2004-03-23", "2004-03-25", freq="6h")
    sh = (len(times), len(lev), len(lat), len(lon))
    u = np.zeros(sh, np.float32); v = np.zeros(sh, np.float32)
    u[:, lev.index(850)] = 5.0; u[:, lev.index(200)] = 20.0        # shear 15 east
    q = np.full(sh, 3e-3, np.float32); t = np.full(sh, 280.0, np.float32)
    sst = np.full((len(times), len(lat), len(lon)), 300.0, np.float32)
    return xr.Dataset(
        {"u_component_of_wind": (("time", "level", "latitude", "longitude"), u),
         "v_component_of_wind": (("time", "level", "latitude", "longitude"), v),
         "specific_humidity": (("time", "level", "latitude", "longitude"), q),
         "temperature": (("time", "level", "latitude", "longitude"), t),
         "sea_surface_temperature": (("time", "latitude", "longitude"), sst)},
        coords=dict(time=times, level=lev, latitude=lat, longitude=lon))


def test_era5_reader_and_feature_shear():
    import airwie.era5_io as io
    ds = _global_syn_ds()
    times = pd.date_range("2004-03-23", "2004-03-25", freq="6h")
    W, grid, lon0b = io.read_genesis_window_times(ds, 15.0, 130.0, times, radius_deg=9.0)
    assert set(["u850", "v850", "u200", "v200", "q600", "t600", "sst"]).issubset(W)
    assert W["u850"].shape[0] == len(times)
    f = dict(u850=W["u850"][0], v850=W["v850"][0], u200=W["u200"][0], v200=W["v200"][0],
             rh600=ge.relative_humidity_from_qt(W["q600"][0], W["t600"][0], 600.0), sst=W["sst"][0])
    d = ge.environmental_descriptors(f, grid, 15.0, lon0b)
    assert abs(d["shear_ms"] - 15.0) < 0.5 and np.isfinite(d["sst_env"]) and 0 <= d["rh600_env"] <= 100
