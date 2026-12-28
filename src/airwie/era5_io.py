# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
ARCO-ERA5 I/O layer: opening the zarr store and reading the specific fields/time-slices the TC
tracker, blocking detector and steering diagnostics need.

THE DATA SOURCE IS gs://gcp-public-data-arco-era5 (anonymous read). THIS LAYER MUST RUN WHERE GOOGLE
CLOUD STORAGE IS REACHABLE -- a GCP VM / Colab / Coiled near the bucket is strongly recommended. The
variable names in VARS and the store path ARCO_PATH are assumptions about the zarr-v3 ARCO layout and
have NOT been exercised against the live bucket from the development sandbox (GCS is blocked there).
RUN `python -m airwie.pipeline inspect` FIRST and edit VARS / ARCO_PATH if the printout differs.

Everything below was unit-tested on synthetic ERA5-like xarray Datasets (tests/test_synthetic_*.py)
with the ARCO conventions: pressure in Pa, descending latitude, 0..360 longitude, a `level` dimension.
"""

import numpy as np
import pandas as pd

from airwie.tc_tracker import DEFAULT_CFG, Grid

ARCO_PATH = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
VARS = dict(mslp="mean_sea_level_pressure", u10="10m_u_component_of_wind", v10="10m_v_component_of_wind",
            u="u_component_of_wind", v="v_component_of_wind", z="geopotential",
            # genesis-environment pathway: 600 hPa humidity/temperature (RH is derived) and SST.
            # ARCO full_37 carries specific_humidity + temperature on levels; relative_humidity is NOT
            # assumed present, so RH600 is computed in airwie.genesis_environment from q,t,p.
            q="specific_humidity", t="temperature", sst="sea_surface_temperature")
PAD_DEG = 8.0               # extra latitude read beyond lat_band so ring tests are not truncated


def open_era5(path=ARCO_PATH):
    import pandas as pd
    import xarray as xr
    ds = xr.open_zarr(path, chunks=None, storage_options={"token": "anon"})
    # ARCO-ERA5 time stamps carry sub-second jitter (e.g. 2017-08-16T06:00:00.000039936). Round to
    # the hour so exact .sel(time=...) and merges against clean IBTrACS/synoptic times work, and so
    # ERA5-derived candidate times match IBTrACS best-track times in the baseline matcher.
    return ds.assign_coords(time=pd.DatetimeIndex(ds["time"].values).round("h"))


def inspect(ds, vars_=VARS):
    print(ds)
    t = ds["time"].values
    print("\ntime:", t[0], "->", t[-1], f"({len(t)} steps)")
    print("levels:", ds["level"].values if "level" in ds.coords else "n/a")
    for k, v in vars_.items():
        print(f"  {k:<5} -> {v:<32}", "OK" if v in ds.variables else "MISSING -- edit VARS")


def _lat_rows(ds, band):
    lat = ds["latitude"].values
    return np.nonzero(np.abs(lat) <= band)[0]


def _level_idx(ds, level):
    return int(np.nonzero(ds["level"].values == level)[0][0])


def read_step_fields(ds, time, cfg=DEFAULT_CFG):
    """All fields the tracker needs at one time, latitude-restricted. Returns (fields, Grid)."""
    rows = _lat_rows(ds, cfg["lat_band"] + PAD_DEG)
    sub = ds.isel(latitude=rows)
    t = sub.sel(time=time, method="nearest")

    def sfc(name):
        return np.asarray(t[VARS[name]].values, np.float32)

    def lev(name, level):
        return np.asarray(t[VARS[name]].isel(level=_level_idx(ds, level)).values, np.float32)

    mslp = sfc("mslp")
    if np.nanmedian(mslp) > 5000:      # Pa -> hPa
        mslp = mslp / 100.0
    fields = dict(mslp=mslp, u10=sfc("u10"), v10=sfc("v10"), u850=lev("u", 850), v850=lev("v", 850),
                  z300=lev("z", 300), z500=lev("z", 500))
    return fields, Grid(sub["latitude"].values, sub["longitude"].values)


class WindowGrid(Grid):
    """Sub-window grid with continuous (unwrapped) longitudes, so a window straddling the 0/360 seam
    or the dateline behaves like an ordinary small rectangle."""

    def __init__(self, lat, lon):
        self.lat = np.asarray(lat, float)
        self.lon = np.asarray(lon, float)
        self.nlat, self.nlon = len(self.lat), len(self.lon)
        self.dlat = (self.lat[-1] - self.lat[0]) / max(self.nlat - 1, 1)
        self.dlon = (self.lon[-1] - self.lon[0]) / max(self.nlon - 1, 1)

    def ix(self, lon):
        return np.clip(np.rint((np.asarray(lon) - self.lon[0]) / self.dlon).astype(int), 0, self.nlon - 1)


def read_steering_inputs(ds, time, lat0, lon0, radius_deg=7.0):
    """
    Small (+/- radius_deg) window of u/v at 850 and 200 hPa around (lat0, lon0).
    Returns (dict of 2-D arrays, WindowGrid, lon0 expressed on the window's longitude branch).
    The window's longitudes are continuous (not wrapped) so a window straddling the 0/360 seam or the
    dateline is handled correctly.
    """
    la, lo = ds["latitude"].values, ds["longitude"].values
    g = Grid(la, lo)
    ry = int(np.ceil(radius_deg / abs(g.dlat)))
    rx = int(np.ceil(radius_deg / (g.dlon * max(np.cos(np.radians(lat0)), 0.2))))
    iy0, ix0 = int(g.iy(lat0)), int(g.ix(lon0))
    ys = np.arange(max(iy0 - ry, 0), min(iy0 + ry, g.nlat - 1) + 1)
    xs_cont = np.arange(ix0 - rx, ix0 + rx + 1)                 # continuous (unwrapped) index
    t = ds.sel(time=time, method="nearest")
    out = {}
    for name, var, level in [("u850", "u", 850), ("v850", "v", 850), ("u200", "u", 200), ("v200", "v", 200)]:
        arr = t[VARS[var]].isel(level=_level_idx(ds, level), latitude=ys, longitude=xs_cont % g.nlon).values
        out[name] = np.asarray(arr, np.float32)
    wlon = lo[0] + g.dlon * xs_cont
    lon0_branch = lo[0] + ((lon0 - lo[0]) % 360.0)
    lon0_branch += 360.0 * np.round((wlon.mean() - lon0_branch) / 360.0)
    return out, WindowGrid(la[ys], wlon), float(lon0_branch)


def read_steering_window_times(ds, lat0, lon0, times, radius_deg=7.0):
    """
    Like read_steering_inputs but for MANY times at once (one batched read), for building a
    climatology of the steering flow at a fixed location. Returns (dict of (ntime, ny, nx) arrays for
    u850/v850/u200/v200, WindowGrid, lon0 on the window's branch). `times` may be any array of
    timestamps; nearest-in-time ERA5 steps are used.
    """
    la, lo = ds["latitude"].values, ds["longitude"].values
    g = Grid(la, lo)
    ry = int(np.ceil(radius_deg / abs(g.dlat)))
    rx = int(np.ceil(radius_deg / (g.dlon * max(np.cos(np.radians(lat0)), 0.2))))
    iy0, ix0 = int(g.iy(lat0)), int(g.ix(lon0))
    ys = np.arange(max(iy0 - ry, 0), min(iy0 + ry, g.nlat - 1) + 1)
    xs_cont = np.arange(ix0 - rx, ix0 + rx + 1)
    sub = ds.isel(latitude=ys, longitude=xs_cont % g.nlon).sel(time=list(times), method="nearest")
    out = {}
    for name, var, level in [("u850", "u", 850), ("v850", "v", 850), ("u200", "u", 200), ("v200", "v", 200)]:
        out[name] = np.asarray(sub[VARS[var]].isel(level=_level_idx(ds, level)).values, np.float32)
    wlon = lo[0] + g.dlon * xs_cont
    lon0_branch = lo[0] + ((lon0 - lo[0]) % 360.0)
    lon0_branch += 360.0 * np.round((wlon.mean() - lon0_branch) / 360.0)
    return out, WindowGrid(la[ys], wlon), float(lon0_branch)


def read_genesis_window_times(ds, lat0, lon0, times, radius_deg=9.0):
    """Genesis-environment fields over MANY times at one location (one batched read): u/v at 850 & 200,
    specific humidity q and temperature t at 600 hPa, and SST. Returns (dict of (ntime, ny, nx) arrays with
    keys u850,v850,u200,v200,q600,t600,sst; WindowGrid; lon0 on the window branch). radius_deg defaults to
    9 deg so the 200-800 km environmental annulus is fully covered. SST is absent over land (NaN)."""
    la, lo = ds["latitude"].values, ds["longitude"].values
    g = Grid(la, lo)
    ry = int(np.ceil(radius_deg / abs(g.dlat)))
    rx = int(np.ceil(radius_deg / (g.dlon * max(np.cos(np.radians(lat0)), 0.2))))
    iy0, ix0 = int(g.iy(lat0)), int(g.ix(lon0))
    ys = np.arange(max(iy0 - ry, 0), min(iy0 + ry, g.nlat - 1) + 1)
    xs_cont = np.arange(ix0 - rx, ix0 + rx + 1)
    sub = ds.isel(latitude=ys, longitude=xs_cont % g.nlon).sel(time=list(times), method="nearest")
    out = {}
    for name, var, level in [("u850", "u", 850), ("v850", "v", 850), ("u200", "u", 200), ("v200", "v", 200),
                             ("q600", "q", 600), ("t600", "t", 600)]:
        out[name] = np.asarray(sub[VARS[var]].isel(level=_level_idx(ds, level)).values, np.float32)
    out["sst"] = (np.asarray(sub[VARS["sst"]].values, np.float32) if VARS["sst"] in sub.variables
                  else np.full(out["u850"].shape, np.nan, np.float32))
    wlon = lo[0] + g.dlon * xs_cont
    lon0_branch = lo[0] + ((lon0 - lo[0]) % 360.0)
    lon0_branch += 360.0 * np.round((wlon.mean() - lon0_branch) / 360.0)
    return out, WindowGrid(la[ys], wlon), float(lon0_branch)


def read_daily_z500_coarse(ds, year, hour=12, target_deg=2.5):
    """Daily Z500 at `hour` UTC for one year, block-averaged to ~target_deg. -> (z[t,lat,lon], times, lat, lon)"""
    t_all = ds["time"].values
    sel = pd.DatetimeIndex(t_all)
    keep = np.nonzero((sel.year == year) & (sel.hour == hour))[0]
    da = ds[VARS["z"]].isel(level=_level_idx(ds, 500), time=keep)
    factor = max(int(round(target_deg / abs(float(ds["latitude"].values[1] - ds["latitude"].values[0])))), 1)
    if factor > 1:
        da = da.coarsen(latitude=factor, longitude=factor, boundary="trim").mean()
    da = da.sortby("latitude")                     # ascending lat for the block code
    return (np.asarray(da.values, np.float32), pd.DatetimeIndex(da["time"].values),
            da["latitude"].values.astype(float), da["longitude"].values.astype(float))
