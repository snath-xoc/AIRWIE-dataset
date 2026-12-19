# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
AIRWIE blocking-interaction enrichment (correction item 3) -- the ERA5 stage.

Takes the stage-1 candidate catalogue (scripts/airwie_pipeline.py output, where motion + steering have
been established and qualifying storms are `pending_blocking`) and applies the explicit Z500 blocking
criterion: for every pending storm it detects persistent blocking objects from ERA5 Z500, associates the
DAILY block footprint with the storm's track, and requires the block, the steering anomaly and the
unusual motion to OVERLAP IN TIME. Only then is the storm `accepted`.

  python scripts/airwie_blocking_enrichment.py --candidates results/airwie/airwie_candidates.csv \
      --reference results/airwie/reference_snapshot.csv --out results/airwie

THIS STAGE READS gs://gcp-public-data-arco-era5 and MUST run where GCS is reachable (the VM). It is
per-year resumable: the Z500 climatology and each year's block field are cached, and only pending storms
are (re)assessed. Original blocking thresholds (1.5 sigma, 1.5e6 km^2, 5-day persistence, 2000 km) are
used unchanged, from configs/default.yaml; nothing is tuned to any storm. The live reference generator
is never touched.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from airwie import airwie_pipeline as ap
from airwie import blocking_enrichment as be
from airwie import blocking_tracker as bt
from airwie import config as cfgmod
from airwie import era5_io

STATUS_FROM_BLOCK = {"block_interaction": ap.ST_CANDIDATE,
                     "block_near_no_interaction": ap.ST_NO_INTERACTION,
                     "no_persistent_block": ap.ST_NO_BLOCK}


def _log(msg):
    print(f"[airwie-block] {msg}", flush=True)


def load_candidates(path):
    """Read the stage-1 candidate table, preserving the North-Atlantic 'NA' basin code (see
    airwie.airwie_pipeline.load_reference for why keep_default_na=False is required)."""
    df = pd.read_csv(path, keep_default_na=False, na_values=["", "NaN", "nan", "NULL", "null", "#N/A"],
                     parse_dates=["genesis", "lysis"])
    return df


def build_or_load_climatology(ds, clim_years, bcfg, coarse_deg, cache):
    if cache.exists():
        _log(f"loading cached Z500 climatology {cache.name}")
        d = np.load(cache)
        return dict(mean=d["mean"], std=d["std"]), d["lat"], d["lon"]
    _log(f"building Z500 climatology over {clim_years[0]}-{clim_years[1]} (daily, ~{coarse_deg} deg)")
    zs, ts, lat, lon = [], [], None, None
    for y in range(int(clim_years[0]), int(clim_years[1]) + 1):
        z, t, la, lo = era5_io.read_daily_z500_coarse(ds, y, target_deg=coarse_deg)
        zs.append(z); ts.append(t); lat, lon = la, lo
        _log(f"  clim {y}: {z.shape[0]} days")
    z = np.concatenate(zs); t = pd.DatetimeIndex(np.concatenate([x.values for x in ts]))
    clim = bt.build_climatology(z, t, lat, bcfg)
    np.savez(cache, mean=clim["mean"], std=clim["std"], lat=lat, lon=lon)
    return clim, lat, lon


def detect_year_blocks(ds, year, clim, bcfg, coarse_deg):
    z, t, lat, lon = era5_io.read_daily_z500_coarse(ds, year, target_deg=coarse_deg)
    zscore = bt.standardised_anomaly(z, t, lat, clim, bcfg)
    events, block_ids = bt.detect_blocks(zscore, t, lat, lon, bcfg)
    return events, block_ids, t, lat, lon


def enrich_year(ref, pend_year, ds, year, clim, bcfg, icfg, coarse_deg):
    events, block_ids, btimes, blat, blon = detect_year_blocks(ds, year, clim, bcfg, coarse_deg)
    _log(f"{year}: {len(events)} blocking objects; enriching {len(pend_year)} pending storms")
    rows = []
    for sid in pend_year["sid"]:
        g = ref[ref["sid"] == sid]
        if len(g) < 3:
            rows.append(dict(sid=sid, status=ap.ST_NO_BLOCK, **be._dominant_block(np.array([]), np.array([], bool), None)[1]))
            continue
        basin = g["basin"].iloc[0]; season = int(g["season"].iloc[0])
        g6, _ = ap.storm_motion(g, icfg)
        anomaly_present, _ = ap.storm_steering_anomaly(g6, ref, icfg, sid, season, basin, n_boot=0)
        enr = be.enrich_storm(g6[["time", "lat", "lon"]], anomaly_present, g6["unusual_motion"].to_numpy(),
                              block_ids, btimes, blat, blon, events,
                              radius_km=icfg["block_radius_km"], min_interaction_hours=icfg["min_interaction_hours"])
        enr["sid"] = sid
        enr["status"] = STATUS_FROM_BLOCK[enr["block_status"]]
        rows.append(enr)
    return pd.DataFrame(rows)


BLOCK_FIELDS = ["block_id", "block_strength_sigma", "block_duration_days", "min_tc_block_km",
                "interaction_hours", "interaction_start", "interaction_end", "block_start", "block_end",
                "blocking_pass", "interaction_pass", "block_status"]


def main(argv=None):
    pa = argparse.ArgumentParser(description="AIRWIE blocking-interaction enrichment (ERA5 stage)")
    pa.add_argument("--candidates", required=True, help="stage-1 airwie_candidates.csv")
    pa.add_argument("--reference", required=True, help="the reference snapshot used for stage 1")
    pa.add_argument("--out", default="results/airwie")
    pa.add_argument("--config", default=None)
    pa.add_argument("--buffer-days", type=int, default=None)
    pa.add_argument("--period-start", default=None)
    pa.add_argument("--period-end", default=None)
    pa.add_argument("--aifs-index", default=None)
    pa.add_argument("--coarse-deg", type=float, default=2.5, help="Z500 block-detection grid spacing")
    a = pa.parse_args(argv)

    conf = cfgmod.load_config(a.config)
    bcfg = cfgmod.block_cfg_from(conf)
    icfg = cfgmod.interaction_cfg_from(conf)
    clim_years = conf.get("blocking", {}).get("clim_years", [1991, 2020])
    buffer_days = a.buffer_days if a.buffer_days is not None else int(conf.get("exclusion", {}).get("buffer_days", 5))
    limit = float(conf.get("exclusion", {}).get("max_fraction_removed", 0.05))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / "by_year_blocking"; cache_dir.mkdir(exist_ok=True)

    cand = load_candidates(a.candidates)
    ref = ap.load_reference(a.reference)
    pending = cand[cand["status"] == ap.ST_PENDING].copy()
    years = sorted(int(y) for y in pending["season"].unique())
    _log(f"{len(pending)} pending_blocking storms across {len(years)} years: {years[:3]}... ")

    ds = era5_io.open_era5()
    clim, _, _ = build_or_load_climatology(ds, clim_years, bcfg, a.coarse_deg, cache_dir / "z500_clim.npz")

    manifest = json.loads((cache_dir / "manifest.json").read_text()) if (cache_dir / "manifest.json").exists() else {"years": {}}
    enriched = []
    for y in years:
        pend_year = pending[pending["season"] == y]
        cache = cache_dir / f"{y}.csv"
        if manifest["years"].get(str(y), {}).get("n_pending") == len(pend_year) and cache.exists():
            enriched.append(pd.read_csv(cache))
            continue
        t0 = time.time()
        df = enrich_year(ref, pend_year, ds, y, clim, bcfg, icfg, a.coarse_deg)
        tmp = str(cache) + ".tmp"; df.to_csv(tmp, index=False); Path(tmp).replace(cache)
        n_cand = int((df["status"] == ap.ST_CANDIDATE).sum())
        manifest["years"][str(y)] = dict(n_pending=len(pend_year), n_candidates=n_cand)
        (cache_dir / "manifest.json.tmp").write_text(json.dumps(manifest, indent=2))
        (cache_dir / "manifest.json.tmp").replace(cache_dir / "manifest.json")
        _log(f"{y}: {n_cand}/{len(pend_year)} candidate interactions ({time.time() - t0:.0f}s)")
        enriched.append(df)

    enr = pd.concat(enriched, ignore_index=True) if enriched else pd.DataFrame(columns=["sid"] + BLOCK_FIELDS + ["status"])

    # merge the blocking fields + final status back into the full candidate table. The stage-1 blocking
    # columns are all-NaN float64; cast to object first so bool/int blocking values can be written into
    # them without a pandas dtype-cast error.
    cand = cand.set_index("sid")
    enr = enr.set_index("sid")
    for col in BLOCK_FIELDS + ["status"]:
        if col in enr.columns:
            cand[col] = cand[col].astype(object)
            cand.loc[enr.index, col] = enr[col].reindex(enr.index)
    cand = cand.reset_index()

    ps = pd.Timestamp(a.period_start) if a.period_start else pd.Timestamp(f"{years[0]}-01-01")
    pe = pd.Timestamp(a.period_end) if a.period_end else pd.Timestamp(f"{years[-1]}-12-31")
    aifs_index = pd.read_csv(a.aifs_index)["timestamp"] if a.aifs_index else None
    res = ap.finalize_outputs(cand, out, buffer_days, ps, pe, limit=limit, aifs_index=aifs_index,
                              years=sorted(int(y) for y in cand["season"].unique()))
    f = res["funnel"]
    _log(f"DONE. funnel: {f['n_storms']} -> motion {f['unusual_motion']} -> steering {f['anomalous_steering']} "
         f"-> block {f['persistent_block']} -> interaction {f['contemporaneous_interaction']} "
         f"(candidates {f['candidates']}). {len(res['selected'])} provisionally selected under {limit:.0%}. "
         f"Wrote {out}/")


if __name__ == "__main__":
    main()
