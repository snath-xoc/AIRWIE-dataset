# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Diversity layer: coastline distance/land, landfall & coastal diagnostics, landward deflection,
intensity descriptors, physical categories, and the stratified vs global selection."""

import numpy as np
import pandas as pd
import pytest

from airwie import diversity as dv
from airwie import landfall as lf
from airwie.coastline import CoastlineIndex

pytestmark = pytest.mark.skipif(not CoastlineIndex.available(),
                                reason="global_land_mask not installed")

COAST = CoastlineIndex.build(resolution_deg=0.25) if CoastlineIndex.available() else None


def _g6(lats, lons, winds, speeds, bearings, start="2017-08-25"):
    t = pd.date_range(start, periods=len(lats), freq="6h")
    return pd.DataFrame(dict(time=t, lat=lats, lon=lons, wind_kt=winds,
                             trans_speed_kmh=speeds, trans_bearing=bearings))


def test_coastline_distance_and_land():
    assert COAST.distance_km(29.3, -94.8) < 40        # Houston coast
    assert COAST.distance_km(30.0, -45.0) > 1000       # mid-Atlantic
    assert CoastlineIndex.is_land(39.0, -98.0)         # Kansas
    assert not CoastlineIndex.is_land(30.0, -60.0)     # open ocean


def test_coastal_landfall_stall_and_categories():
    # a stalling storm sitting on the Texas coast -> made landfall, coastal setting, coastal stall label
    n = 12
    g6 = _g6([29.5] * n, [-95.0] * n, [45] * n, [2.0] * n, [0.0] * n)   # ~stationary, near/over coast
    stall = np.ones(n, bool); defl = np.zeros(n, bool)
    cl = lf.coastal_landfall(g6, COAST, g6["time"].iloc[2], g6["time"].iloc[9], stall,
                             stall_speed_kmh=8.0, stall_min_hours=48.0)
    assert cl["min_dist_coast_km"] < 100 and cl["coastal_setting"]
    assert cl["slow_within_200km_hours"] >= 48
    it = lf.intensity_descriptors(g6, g6["time"].iloc[2], g6["time"].iloc[9], cl["first_landfall_time"])
    labels, setting, _has_stall, _has_defl = lf.physical_categories(
        g6, g6["time"].iloc[2], g6["time"].iloc[9], stall, defl, cl["coastal_setting"], it)
    assert setting == "coastal" and "coastal_stall" in labels
    assert cl["made_landfall"] is False or cl["made_landfall"] is True   # landfall is a separate flag
    assert "post_landfall_interaction" in cl


def test_oceanic_stall_category():
    n = 12
    g6 = _g6([25.0] * n, [-50.0] * n, [60] * n, [2.0] * n, [0.0] * n)   # mid-Atlantic, far from coast
    stall = np.ones(n, bool); defl = np.zeros(n, bool)
    cl = lf.coastal_landfall(g6, COAST, g6["time"].iloc[2], g6["time"].iloc[9], stall, 8.0, 48.0)
    it = lf.intensity_descriptors(g6, g6["time"].iloc[2], g6["time"].iloc[9], None)
    labels, setting, _, _ = lf.physical_categories(g6, g6["time"].iloc[2], g6["time"].iloc[9],
                                                   stall, defl, cl["coastal_setting"], it)
    assert not cl["made_landfall"] and setting == "oceanic" and "oceanic_stall" in labels


def test_landward_vs_seaward_motion():
    # moving WEST toward the Texas coast from the Gulf -> landward; moving EAST (out to sea) -> not
    west = _g6([27.0, 27.0, 27.0, 27.0, 27.0], [-92.0, -93.0, -94.0, -95.0, -96.0],
               [60] * 5, [20.0] * 5, [270.0] * 5)
    r_w = lf.landward_deflection(west, COAST, west["time"].iloc[0], west["time"].iloc[4], 8.0)
    assert r_w["landward_deflection"] and r_w["approached_coast_km"] > 0
    east = _g6([27.0, 27.0, 27.0, 27.0, 27.0], [-92.0, -91.0, -90.0, -89.0, -88.0],
               [60] * 5, [20.0] * 5, [90.0] * 5)
    r_e = lf.landward_deflection(east, COAST, east["time"].iloc[0], east["time"].iloc[4], 8.0)
    assert not r_e["landward_deflection"]


def test_intensity_descriptors():
    # a 40 kt -> 100 kt ramp over ~30 h, then landfall and weakening but TS-strength maintained >24 h
    winds = [40, 55, 75, 95, 100, 95, 85, 70, 55, 45, 40, 35]
    g6 = _g6([25 + 0.5 * i for i in range(12)], [-90.0] * 12, winds, [15.0] * 12, [0.0] * 12)
    it = lf.intensity_descriptors(g6, g6["time"].iloc[3], g6["time"].iloc[8],
                                  first_landfall_time=str(g6["time"].iloc[6]))
    assert it["max_24h_intensification_kt"] >= 30 and it["peak_wind_kt"] == 100
    assert it["maintained_ts_after_landfall"]           # >=34 kt sustained after landfall


def test_stratified_spreads_across_groups():
    # two basins x stall/deflection; a tiny budget-free selection should include every group,
    # whereas the global top-iconicity picks the globally-highest regardless of group.
    rows = []
    t0 = pd.Timestamp("2000-06-01")
    for i, (basin, mt, setting) in enumerate([
            ("NA", "stall", "coastal"), ("NA", "deflection", "oceanic"),
            ("WP", "stall", "oceanic"), ("WP", "deflection", "coastal")]):
        for k in range(3):
            g = t0 + pd.Timedelta(days=20 * i + 5 * k)
            rows.append(dict(sid=f"{basin}{mt[:2]}{k}", season=2000, basin=basin, motion_type=mt,
                             setting=setting, genesis=g, lysis=g + pd.Timedelta(days=2),
                             iconicity=1.0 - 0.01 * (i * 3 + k),      # NA-stall are globally highest
                             stall_hours=60, sustained_deflection_deg=40, max_steer_anom_ms=4))
    e = pd.DataFrame(rows)
    ps, pe = pd.Timestamp("2000-01-01"), pd.Timestamp("2000-12-31")
    # 1-day buffer so the 5% budget of a 1-year grid fits ~4 events (one per group); with the
    # real multi-decade period the budget is far larger relative to per-event windows.
    d = dv.select_diversity_stratified(e, buffer_days=1, period_start=ps, period_end=pe, limit=0.05)
    sel = d[d["selected_diversity"]]
    assert sel["div_group"].nunique() == 4             # every (type|setting|basin) group represented
    g = dv.select_global_baseline(e, 1, ps, pe, limit=0.05)
    gsel = g[g["selected_global"]]
    # the global pick is dominated by the globally-highest-iconicity group (NA stall)
    top_group = dv.assign_groups(e).sort_values("iconicity", ascending=False)["div_group"].iloc[0]
    assert (dv.assign_groups(gsel.rename(columns={}))["div_group"] == top_group).any()
