# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Synthetic ERA5-like fixtures shared across tests. No network needed."""

import numpy as np
import pandas as pd
import xarray as xr

from airwie.tc_tracker import haversine_km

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


def build_ds(z500_high=None):
    """
    Synthetic ARCO-like dataset with TC-A (Cat5, stalls in the weak-steering patch), TC-B (moderate,
    crosses the 0/360 seam) and a cold-core decoy.
    z500_high: optional (lat0, lon0, s_lat_deg, s_lon_deg, amp) persistent Z500 high added at 500 hPa
               on every step (used by the baseline test to create a block over the stall location).
    """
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
    if z500_high is not None:
        lat0, lon0, s_lat, s_lon, amp = z500_high
        dl = (LONG - lon0 + 180) % 360 - 180
        bump = amp * np.exp(-0.5 * ((LATG - lat0) / s_lat) ** 2 - 0.5 * (dl / s_lon) ** 2)
        lev["z"][:, LEVELS.index(500)] += bump.astype(np.float32)[None]
    truth = {}
    for i in range(nt):
        la_a = 20.0 + 6.0 * min(i, 8) / 8.0
        lo_a = 290.0 - 9.0 * min(i, 8) / 8.0
        la_b, lo_b = 15.0, (5.0 - 1.2 * i) % 360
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


def daily_z(seed=0):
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
