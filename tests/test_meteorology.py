# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Pure meteorological/geometry unit tests -- verify the math, not reproduce the implementation."""

import numpy as np

from airwie.steering import steering_from_fields, steering_speed_direction
from airwie.tc_tracker import Grid, box_values, haversine_km


def test_great_circle_distance():
    assert abs(haversine_km(0, 0, 0, 1) - 111.195) < 0.5          # 1 deg along the equator
    assert abs(haversine_km(0, 0, 0, 90) - 10007.5) < 5.0         # quarter of the equator
    assert haversine_km(45, 10, 45, 10) == 0.0
    # symmetric and dateline-safe
    assert abs(haversine_km(10, 179, 10, -179) - haversine_km(10, -179, 10, 179)) < 1e-6
    assert haversine_km(10, 179, 10, -179) < 500                  # 2 deg apart across the dateline


def test_grid_longitude_wrap():
    g = Grid(np.arange(60, -60.01, -0.5), np.arange(0, 360, 0.5))
    assert int(g.ix(0.0)) == 0
    assert int(g.ix(360.0)) == 0                                  # wraps
    assert int(g.ix(-0.5)) == g.nlon - 1                          # -0.5 -> 359.5
    assert int(g.ix(359.9)) == 0 or int(g.ix(359.9)) == g.nlon - 1
    assert int(g.iy(60.0)) == 0 and int(g.iy(-60.0)) == g.nlat - 1   # descending latitude


def test_box_values_is_a_disc():
    # Grid assumes a GLOBAL longitude axis (dlon = 360/nlon); latitude may be a regional band.
    lat = np.arange(40, 9.99, -0.5); lon = np.arange(0, 360, 0.5)
    field = np.ones((len(lat), len(lon)), np.float32)
    g = Grid(lat, lon)
    vals = box_values(field, g, 25.0, 285.0, 5.0)
    assert vals.size > 0 and np.all(vals == 1.0)
    # a disc selects fewer points than the enclosing square (pi/4 ~ 0.785)
    n_square = (int(np.ceil(5.0 / 0.5)) * 2 + 1) ** 2
    assert vals.size < n_square


def test_steering_weighting_and_direction():
    lat = np.arange(40, 9.99, -0.5); lon = np.arange(0, 360, 0.5)
    g = Grid(lat, lon)
    shp = (len(lat), len(lon))
    u850 = np.full(shp, 10.0, np.float32); u200 = np.zeros(shp, np.float32)
    v = np.zeros(shp, np.float32)
    us, vs = steering_from_fields(u850, v, u200, v, g, 25.0, 285.0)
    assert abs(us - 8.0) < 1e-5 and abs(vs) < 1e-6                # 0.8*10 + 0.2*0
    speed, bearing = steering_speed_direction(us, vs)
    assert abs(speed - 8.0) < 1e-5 and abs(bearing - 90.0) < 1e-4   # due-east flow
