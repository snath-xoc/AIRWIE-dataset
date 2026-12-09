"""
Identify ERA5-native Category-5 tropical cyclones that compound with long-lived atmospheric blocking,
over the ARCO-ERA5 archive (gs://gcp-public-data-arco-era5). Output feeds the "physically iconic
events" list for the AIRWIE protocol.

THIS MUST BE RUN WHERE GOOGLE CLOUD STORAGE IS REACHABLE (a cloud VM near the bucket -- us-central1 --
is strongly recommended; the sandbox this was written in blocks storage.googleapis.com). Everything
below the I/O layer was unit-tested on synthetic ERA5-like data (test_era5_blocking_pipeline.py); the
I/O layer (variable names, zarr opening) has NOT been exercised against the real bucket -- run
`python era5_cat5_block_pipeline.py inspect` first and fix VARS / ARCO_PATH if the printout differs.

Stages (each resumable -- finished years/files are skipped on restart):
  inspect   print the dataset's dims / variables / time range / pressure levels
  tracks    per-year ERA5 TC candidate detection (6-hourly)          -> era5_out/cands_YYYY.csv
  storms    link candidates globally, lifetime-filter, ERA5 categories -> era5_tc_tracks.csv,
                                                                          era5_tc_storm_summary.csv,
                                                                          category_diagnostic.txt
  blocks    daily Z500 -> climatology -> blocking events               -> blocking_events.csv,
                                                                          block_ids.npz
  compound  steering at each Cat-5 TC point + block/stall intersect    -> cat5_block_compound_events.csv

  python overall_pipeline.py all --start-year 1980 --end-year 2025 --workers 8

COST WARNING: the full 1940-2025 record at 6-hourly global resolution is on the order of a terabyte of
reads. Use --start-year/--end-year to subset, --step-hours 12 to halve the tracker cost, and run in a
cloud region next to the bucket. Requires: xarray, zarr>=3 (the ARCO "zarr-v3" store), gcsfs, dask,
scipy, pandas.
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from blocking_tracker import (DEFAULT_BLOCK_CFG, assess_compound,
                              build_climatology, detect_blocks,
                              standardised_anomaly, steering_from_fields)
from TC_tracker import (DEFAULT_CFG, Grid, category_diagnostic,
                        detect_candidates, link_tracks, summarize_tracks)

ARCO_PATH = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
VARS = dict(mslp="mean_sea_level_pressure", u10="10m_u_component_of_wind", v10="10m_v_component_of_wind",
            u="u_component_of_wind", v="v_component_of_wind", z="geopotential")
OUT = "era5_out"
CLIM_YEARS = (1991, 2020)   # Z500 climatology period
PAD_DEG = 8.0               # extra latitude read beyond lat_band so ring tests are not truncated


# ----------------------------------------------------------------------------- I/O layer
def open_era5(path=ARCO_PATH):
    import xarray as xr
    return xr.open_zarr(path, chunks=None, storage_options={"token": "anon"})


def inspect(ds):
    print(ds)
    t = ds["time"].values
    print("\ntime:", t[0], "->", t[-1], f"({len(t)} steps)")
    print("levels:", ds["level"].values if "level" in ds.coords else "n/a")
    for k, v in VARS.items():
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
    t = sub.sel(time=time)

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
    t = ds.sel(time=time)
    out = {}
    for name, var, level in [("u850", "u", 850), ("v850", "v", 850), ("u200", "u", 200), ("v200", "v", 200)]:
        arr = t[VARS[var]].isel(level=_level_idx(ds, level), latitude=ys, longitude=xs_cont % g.nlon).values
        out[name] = np.asarray(arr, np.float32)
    wlon = lo[0] + g.dlon * xs_cont
    lon0_branch = lo[0] + ((lon0 - lo[0]) % 360.0)
    lon0_branch += 360.0 * np.round((wlon.mean() - lon0_branch) / 360.0)
    return out, WindowGrid(la[ys], wlon), float(lon0_branch)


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


# ----------------------------------------------------------------------------- stages
def stage_tracks(ds, y0, y1, cfg, workers):
    os.makedirs(OUT, exist_ok=True)
    t_all = pd.DatetimeIndex(ds["time"].values)
    for year in range(y0, y1 + 1):
        fn = f"{OUT}/cands_{year}.csv"
        if os.path.exists(fn):
            print(f"[tracks] {year}: done, skipping")
            continue
        times = t_all[(t_all.year == year) & (t_all.hour % cfg["step_hours"] == 0)]
        frames = []
        with ThreadPoolExecutor(workers) as ex:
            for b in range(0, len(times), 4 * workers):          # bounded prefetch
                batch = times[b:b + 4 * workers]
                for t, (fields, grid) in zip(batch, ex.map(lambda tt: read_step_fields(ds, tt, cfg), batch)):
                    frames.append(detect_candidates(fields, grid, t, cfg))
        pd.concat(frames, ignore_index=True).to_csv(fn, index=False)
        print(f"[tracks] {year}: {sum(len(f) for f in frames)} candidates over {len(times)} steps")


def stage_storms(cfg):
    files = sorted(f for f in os.listdir(OUT) if f.startswith("cands_") and f.endswith(".csv"))
    cands = pd.concat([pd.read_csv(f"{OUT}/{f}", parse_dates=["time"]) for f in files], ignore_index=True)
    tracks = link_tracks(cands, cfg)
    pts, storms = summarize_tracks(tracks, cfg)
    pts.to_csv(f"{OUT}/era5_tc_tracks.csv", index=False)
    storms.to_csv(f"{OUT}/era5_tc_storm_summary.csv", index=False)
    diag = category_diagnostic(storms)
    open(f"{OUT}/category_diagnostic.txt", "w").write(diag)
    print(f"[storms] {len(cands)} candidates -> {len(storms)} retained ERA5 TCs\n{diag}")


def stage_blocks(ds, y0, y1, bcfg):
    os.makedirs(OUT, exist_ok=True)
    zs, ts = [], []
    lat = lon = None
    for year in range(y0, y1 + 1):
        fn = f"{OUT}/z500_daily_{year}.npz"
        if not os.path.exists(fn):
            z, t, lat, lon = read_daily_z500_coarse(ds, year)
            np.savez_compressed(fn, z=z, t=t.values.astype("datetime64[ns]"), lat=lat, lon=lon)
            print(f"[blocks] cached daily Z500 {year}")
        d = np.load(fn)
        zs.append(d["z"]); ts.append(pd.DatetimeIndex(d["t"])); lat, lon = d["lat"], d["lon"]
    z, times = np.concatenate(zs), ts[0].append(ts[1:]) if len(ts) > 1 else ts[0]
    in_clim = (times.year >= CLIM_YEARS[0]) & (times.year <= CLIM_YEARS[1])
    if in_clim.sum() < 365 * 10:
        print(f"[blocks] WARNING: only {in_clim.sum()} climatology-period days cached "
              f"({CLIM_YEARS}); extend --start-year/--end-year to cover it for a stable climatology")
    clim = build_climatology(z[in_clim], times[in_clim], lat, bcfg)
    zscore = standardised_anomaly(z, times, lat, clim, bcfg)
    events, block_ids = detect_blocks(zscore, times, lat, lon, bcfg)
    events.to_csv(f"{OUT}/blocking_events.csv", index=False)
    np.savez_compressed(f"{OUT}/block_ids.npz", block_ids=block_ids, t=times.values.astype("datetime64[ns]"),
                        lat=lat, lon=lon)
    print(f"[blocks] {len(events)} persistent blocking events detected over {len(times)} days")


def stage_compound(ds, cfg, bcfg, min_cat=5):
    storms = pd.read_csv(f"{OUT}/era5_tc_storm_summary.csv", parse_dates=["genesis_time", "lysis_time", "peak_time"])
    pts = pd.read_csv(f"{OUT}/era5_tc_tracks.csv", parse_dates=["time"])
    bz = np.load(f"{OUT}/block_ids.npz")
    block_ids, day_times, lat, lon = bz["block_ids"], pd.DatetimeIndex(bz["t"]), bz["lat"], bz["lon"]
    events = pd.read_csv(f"{OUT}/blocking_events.csv")
    cat = storms[storms["era5_category"] >= min_cat]
    print(f"[compound] {len(cat)} ERA5 Category>={min_cat} storms to assess")
    rows = []
    for _, s in cat.iterrows():
        g = pts[pts["track_id"] == s["track_id"]].sort_values("time").copy()
        spd = []
        for _, p in g.iterrows():
            arrs, wg, lon_w = read_steering_inputs(ds, p["time"], p["lat"], p["lon"])
            u, v = steering_from_fields(arrs["u850"], arrs["v850"], arrs["u200"], arrs["v200"], wg, p["lat"], lon_w, bcfg)
            spd.append(float(np.hypot(u, v)))
        g["steer_speed_ms"] = spd
        res = assess_compound(g, block_ids, day_times, lat, lon, cfg["step_hours"], bcfg)
        res.update(track_id=s["track_id"], peak_time=s["peak_time"], peak_lat=s["peak_lat"], peak_lon=s["peak_lon"],
                   era5_vmax_kt=s["era5_vmax_kt"], era5_min_mslp_hpa=s["era5_min_mslp_hpa"],
                   era5_category=s["era5_category"], genesis_time=s["genesis_time"], lysis_time=s["lysis_time"])
        rows.append(res)
    out = pd.DataFrame(rows)
    if len(out):
        out = out.merge(events[["block_id", "duration_days", "peak_area_km2"]].rename(
            columns={"block_id": "nearest_block_id", "duration_days": "nearest_block_days",
                     "peak_area_km2": "nearest_block_peak_area_km2"}), on="nearest_block_id", how="left")
    out.to_csv(f"{OUT}/cat5_block_compound_events.csv", index=False)
    print(f"[compound] wrote {OUT}/cat5_block_compound_events.csv")
    if len(out):
        print(f"  Cat>={min_cat} storms: {len(out)} | block-only: {int(out.block_only.sum())} | "
              f"stall-only: {int(out.stall_only.sum())} | COMPOUND (block + stall): {int(out.compound.sum())}")
        print(out[out.compound][["peak_time", "peak_lat", "peak_lon", "era5_vmax_kt", "era5_min_mslp_hpa",
                                 "stall_hours", "compound_steps", "nearest_block_days"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["inspect", "tracks", "storms", "blocks", "compound", "all"])
    ap.add_argument("--start-year", type=int, default=1980)
    ap.add_argument("--end-year", type=int, default=2025)
    ap.add_argument("--step-hours", type=int, default=6)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--category-mode", default=DEFAULT_CFG["category_mode"], choices=["wind", "pressure", "either", "both"])
    ap.add_argument("--wind-scale", type=float, default=DEFAULT_CFG["wind_scale"])
    ap.add_argument("--min-category", type=int, default=5)
    a = ap.parse_args()
    cfg = dict(DEFAULT_CFG, step_hours=a.step_hours, category_mode=a.category_mode, wind_scale=a.wind_scale)
    ds = open_era5()
    if a.stage == "inspect":
        return inspect(ds)
    if a.stage in ("tracks", "all"):
        stage_tracks(ds, a.start_year, a.end_year, cfg, a.workers)
    if a.stage in ("storms", "all"):
        stage_storms(cfg)
    if a.stage in ("blocks", "all"):
        stage_blocks(ds, min(a.start_year, CLIM_YEARS[0]) if a.stage == "all" else a.start_year, a.end_year, DEFAULT_BLOCK_CFG)
    if a.stage in ("compound", "all"):
        stage_compound(ds, cfg, DEFAULT_BLOCK_CFG, a.min_category)


if __name__ == "__main__":
    main()
