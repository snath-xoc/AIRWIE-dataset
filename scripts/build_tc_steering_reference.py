# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Build the TC reference steering table: the environmental steering vector (0.8 V850 + 0.2 V200, same
5-degree disc as the target storms) at every historical IBTrACS tropical-cyclone position in the chosen
basin(s) and year range. This is the one-time ERA5-heavy pass that the TC-conditioned climatology
(airwie.tc_conditioned) reads; it does NOT compute any climatology itself.

Output: a CSV with sid, season, basin, time, lat, lon, wind_kt, steer_u, steer_v. Resumable per season
(finished seasons are skipped on restart). Cost scales with the number of TC positions; use --min-wind
and/or --every-nth to subsample for an initial experiment.

  python scripts/build_tc_steering_reference.py --ibtracs IBTrACS.since1980.v04r01.nc \
      --basins NA --start-year 1980 --end-year 2022 --out results/tc_steering_reference_NA.csv

RUN WHERE ERA5 (GCS) IS REACHABLE. Heavy: ~hundreds-to-thousands of small ERA5 reads per season.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from airwie import config as cfgmod  # noqa: E402
from airwie.era5_io import open_era5, read_steering_inputs  # noqa: E402
from airwie.steering import steering_from_fields  # noqa: E402


def load_reference_positions(nc_path, basins, start_year, end_year, min_wind_kt, step_hours, every_nth):
    import xarray as xr
    ds = xr.open_dataset(nc_path)
    tt = np.char.strip(ds["track_type"].values.astype(str))
    keep = np.isin(tt, ["main", "PROVISIONAL", "US-PROVISIONAL"])
    sid = np.char.strip(ds["sid"].values.astype(str))[keep]
    season = ds["season"].values[keep]
    basin = np.char.strip(ds["basin"].values.astype(str))[keep]        # (storm, date_time)
    time = ds["time"].values[keep]
    lat = ds["lat"].values[keep]
    lon = ds["lon"].values[keep]

    def merged(a, b):
        p = ds[a].values[keep].astype(float); f = ds[b].values[keep].astype(float)
        p[np.isnan(p)] = f[np.isnan(p)]
        return p

    wind = merged("wmo_wind", "usa_wind")
    n_storm, n_dt = time.shape
    df = pd.DataFrame(dict(
        sid=np.repeat(sid, n_dt), season=np.repeat(season, n_dt), basin=basin.ravel(),
        time=time.ravel(), lat=lat.ravel(), lon=lon.ravel(), wind_kt=wind.ravel()))
    df = df.dropna(subset=["time", "lat", "lon"])
    df["lon"] = (df["lon"] + 180) % 360 - 180
    df = df[df["basin"].isin(basins) & (df["season"] >= start_year) & (df["season"] <= end_year)]
    df = df[pd.DatetimeIndex(df["time"]).hour % step_hours == 0]
    if min_wind_kt > 0:
        df = df[df["wind_kt"].fillna(0) >= min_wind_kt]
    df = df.sort_values(["sid", "time"]).reset_index(drop=True)
    if every_nth > 1:                                                  # subsample within each storm
        df = df.groupby("sid", group_keys=False).apply(lambda g: g.iloc[::every_nth]).reset_index(drop=True)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the TC reference steering table (ERA5-heavy)")
    ap.add_argument("--ibtracs", required=True)
    ap.add_argument("--out", default="results/tc_steering_reference.csv")
    ap.add_argument("--basins", nargs="+", default=["NA"])
    ap.add_argument("--start-year", type=int, default=1980)
    ap.add_argument("--end-year", type=int, default=2022)
    ap.add_argument("--min-wind", type=float, default=0.0, help="skip positions below this wind (kt)")
    ap.add_argument("--every-nth", type=int, default=1, help="keep every n-th position per storm (subsample)")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    conf = cfgmod.load_config(a.config)
    bcfg = cfgmod.block_cfg_from(conf)
    step_hours = cfgmod.tc_cfg_from(conf)["step_hours"]

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done_seasons = set()
    if out.exists():
        done_seasons = set(pd.read_csv(out, usecols=["season"])["season"].unique().tolist())
        print(f"[ref] resuming; {len(done_seasons)} seasons already done")

    pos = load_reference_positions(a.ibtracs, a.basins, a.start_year, a.end_year, a.min_wind, step_hours, a.every_nth)
    print(f"[ref] {len(pos)} reference positions over {pos['sid'].nunique()} storms, "
          f"{pos['season'].nunique()} seasons, basins {a.basins}")
    ds = open_era5()
    header_written = out.exists()
    for season, g in pos.groupby("season"):
        if season in done_seasons:
            continue
        recs = []
        for _, p in g.iterrows():
            arrs, wg, lon_w = read_steering_inputs(ds, p["time"], p["lat"], p["lon"])
            u, v = steering_from_fields(arrs["u850"], arrs["v850"], arrs["u200"], arrs["v200"], wg, p["lat"], lon_w, bcfg)
            recs.append(dict(sid=p["sid"], season=int(season), basin=p["basin"], time=p["time"],
                             lat=round(float(p["lat"]), 3), lon=round(float(p["lon"]), 3),
                             wind_kt=round(float(p["wind_kt"]), 1) if pd.notna(p["wind_kt"]) else np.nan,
                             steer_u=round(u, 3), steer_v=round(v, 3)))
        pd.DataFrame(recs).to_csv(out, mode="a", header=not header_written, index=False)
        header_written = True
        print(f"[ref] season {int(season)}: wrote {len(recs)} positions")
    print(f"[ref] done -> {out}")


if __name__ == "__main__":
    main()
