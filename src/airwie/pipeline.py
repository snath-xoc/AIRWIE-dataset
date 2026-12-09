# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
ERA5-native Category-5 TC x atmospheric-blocking pipeline (the original `overall_pipeline`).

Stages (each resumable -- finished years/files are skipped on restart):
  inspect   print the dataset's dims / variables / time range / pressure levels
  tracks    per-year ERA5 TC candidate detection (6-hourly)          -> OUT/cands_YYYY.csv
  storms    link candidates globally, lifetime-filter, ERA5 categories -> OUT/era5_tc_tracks.csv,
                                                                          OUT/era5_tc_storm_summary.csv,
                                                                          OUT/category_diagnostic.txt
  blocks    daily Z500 -> climatology -> blocking events               -> OUT/blocking_events.csv,
                                                                          OUT/block_ids.npz
  compound  steering at each Cat-5 TC point + block/stall intersect    -> OUT/cat5_block_compound_events.csv

  python -m airwie.pipeline all --start-year 1980 --end-year 2025 --workers 8

COST WARNING: the full 1940-2025 record at 6-hourly global resolution is on the order of a terabyte of
reads. Use --start-year/--end-year to subset, --step-hours 12 to halve the tracker cost, and run in a
cloud region next to the bucket. Requires: xarray, zarr>=3 (the ARCO zarr-v3 store), gcsfs, scipy,
pandas (and pyyaml for configs). See docs/methodology.md and configs/default.yaml.
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from airwie import config as cfgmod
from airwie.blocking_tracker import (build_climatology, detect_blocks,
                                     standardised_anomaly)
from airwie.compound_events import assess_compound
from airwie.era5_io import (inspect, open_era5, read_daily_z500_coarse,
                            read_steering_inputs, read_step_fields)
from airwie.steering import steering_from_fields
from airwie.tc_tracker import (category_diagnostic, detect_candidates,
                               link_tracks, summarize_tracks)

OUT = "era5_out"
CLIM_YEARS = (1991, 2020)   # Z500 climatology period (overridable from config)


def stage_tracks(ds, y0, y1, cfg, workers):
    os.makedirs(OUT, exist_ok=True)
    t_all = pd.DatetimeIndex(ds["time"].values)
    for year in range(y0, y1 + 1):
        fn = f"{OUT}/cands_{year}.csv"
        tmp = fn + ".tmp"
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
        pd.concat(frames, ignore_index=True).to_csv(tmp, index=False)
        os.replace(tmp, fn)                                      # atomic: a preempted write never looks "done"
        print(f"[tracks] {year}: {sum(len(f) for f in frames)} candidates over {len(times)} steps")


def stage_storms(cfg):
    files = sorted(f for f in os.listdir(OUT) if f.startswith("cands_") and f.endswith(".csv"))
    cands = pd.concat([pd.read_csv(f"{OUT}/{f}", parse_dates=["time"]) for f in files], ignore_index=True)
    tracks = link_tracks(cands, cfg)
    pts, storms = summarize_tracks(tracks, cfg)
    pts.to_csv(f"{OUT}/era5_tc_tracks.csv", index=False)
    storms.to_csv(f"{OUT}/era5_tc_storm_summary.csv", index=False)
    diag = category_diagnostic(storms)
    with open(f"{OUT}/category_diagnostic.txt", "w") as fh:
        fh.write(diag)
    print(f"[storms] {len(cands)} candidates -> {len(storms)} retained ERA5 TCs\n{diag}")


def stage_blocks(ds, y0, y1, bcfg, clim_years=CLIM_YEARS):
    os.makedirs(OUT, exist_ok=True)
    zs, ts = [], []
    lat = lon = None
    for year in range(y0, y1 + 1):
        fn = f"{OUT}/z500_daily_{year}.npz"
        if not os.path.exists(fn):
            z, t, lat, lon = read_daily_z500_coarse(ds, year)
            np.savez_compressed(fn + ".tmp.npz", z=z, t=t.values.astype("datetime64[ns]"), lat=lat, lon=lon)
            os.replace(fn + ".tmp.npz", fn)
            print(f"[blocks] cached daily Z500 {year}")
        d = np.load(fn)
        zs.append(d["z"]); ts.append(pd.DatetimeIndex(d["t"])); lat, lon = d["lat"], d["lon"]
    z, times = np.concatenate(zs), ts[0].append(ts[1:]) if len(ts) > 1 else ts[0]
    in_clim = (times.year >= clim_years[0]) & (times.year <= clim_years[1])
    if in_clim.sum() < 365 * 10:
        print(f"[blocks] WARNING: only {in_clim.sum()} climatology-period days cached "
              f"({clim_years}); extend --start-year/--end-year to cover it for a stable climatology")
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


def main(argv=None):
    global OUT
    ap = argparse.ArgumentParser(description="ERA5-native Cat-5 TC x blocking pipeline")
    ap.add_argument("stage", choices=["inspect", "tracks", "storms", "blocks", "compound", "all"])
    ap.add_argument("--config", default=None, help="YAML config (default: packaged configs/default.yaml)")
    ap.add_argument("--out", default=OUT, help="output directory for intermediate/results files")
    ap.add_argument("--start-year", type=int, default=1980)
    ap.add_argument("--end-year", type=int, default=2025)
    ap.add_argument("--step-hours", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--category-mode", default=None, choices=["wind", "pressure", "either", "both"])
    ap.add_argument("--wind-scale", type=float, default=None)
    ap.add_argument("--min-category", type=int, default=5)
    a = ap.parse_args(argv)

    conf = cfgmod.load_config(a.config)
    cfg = cfgmod.tc_cfg_from(conf)
    bcfg = cfgmod.block_cfg_from(conf)
    clim_years = tuple(conf.get("blocking", {}).get("clim_years", CLIM_YEARS))
    if a.step_hours is not None:
        cfg["step_hours"] = a.step_hours
    if a.category_mode is not None:
        cfg["category_mode"] = a.category_mode
    if a.wind_scale is not None:
        cfg["wind_scale"] = a.wind_scale
    OUT = a.out

    ds = open_era5()
    if a.stage == "inspect":
        return inspect(ds)
    os.makedirs(OUT, exist_ok=True)
    cfgmod.record_provenance(conf, OUT, extra=dict(stage=a.stage, start_year=a.start_year,
                                                   end_year=a.end_year, era5=open_era5.__module__))
    if a.stage in ("tracks", "all"):
        stage_tracks(ds, a.start_year, a.end_year, cfg, a.workers)
    if a.stage in ("storms", "all"):
        stage_storms(cfg)
    if a.stage in ("blocks", "all"):
        y0 = min(a.start_year, clim_years[0]) if a.stage == "all" else a.start_year
        stage_blocks(ds, y0, a.end_year, bcfg, clim_years)
    if a.stage in ("compound", "all"):
        stage_compound(ds, cfg, bcfg, a.min_category)


if __name__ == "__main__":
    main()
