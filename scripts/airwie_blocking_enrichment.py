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
BLK_SCHEMA = "v0.3"            # bump invalidates the by_year_blocking cache when the record schema changes
# v0.2: added the parallel episode-based classifier columns (episode_*).
# v0.3: broadened to all motion-pass storms + added the three-pathway classifier columns (pw_*).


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
    return events, block_ids, zscore, t, lat, lon


EPISODE_FIELDS = ["episode_pass", "episode_status", "episode_circulation_type", "episode_interaction_hours",
                  "n_motion_episodes", "episode_block_id", "episode_block_sigma", "episode_ridge_max_sigma",
                  "motion_episode_start", "motion_episode_end", "circulation_start", "circulation_end",
                  "anomaly_start", "anomaly_end", "episode_interaction_start", "episode_interaction_end"]


def enrich_year(ref, motion_year, ds, year, clim, bcfg, icfg, pcfg, coarse_deg):
    """Enrich every MOTION-pass storm of the year. The strict and episode classifiers run only for
    storms that also passed strict steering (`is_pending`), unchanged. The PATHWAY classifier runs for
    all motion-pass storms, so pathways A/C can admit storms the strict steering gate rejected
    (criteria are evaluated independently, not sequentially)."""
    events, block_ids, zscore, btimes, blat, blon = detect_year_blocks(ds, year, clim, bcfg, coarse_deg)
    _log(f"{year}: {len(events)} blocking objects; enriching {len(motion_year)} motion-pass storms "
         "(strict/episode for pending + pathways for all)")
    sigma = bcfg["sigma"]
    rows = []
    for _, mrow in motion_year.iterrows():
        sid = mrow["sid"]; is_pending = (mrow["status"] == ap.ST_PENDING)
        g = ref[ref["sid"] == sid]
        if len(g) < 3:
            rows.append(dict(sid=sid))
            continue
        basin = g["basin"].iloc[0]; season = int(g["season"].iloc[0])
        g6, _ = ap.storm_motion(g, icfg)
        anomaly_present, _ = ap.storm_steering_anomaly(g6, ref, icfg, sid, season, basin, n_boot=0)
        steer_df = ap.steering_series(g6, ref, icfg, sid, season, basin, n_boot=0)
        track = g6[["time", "lat", "lon"]]
        row = dict(sid=sid)
        if is_pending:
            # STRICT classifier (unchanged) -> drives `status`; POINTWISE unusual-motion flag
            enr = be.enrich_storm(track, anomaly_present, g6["unusual_motion"].to_numpy(),
                                  block_ids, btimes, blat, blon, events,
                                  radius_km=icfg["block_radius_km"], min_interaction_hours=icfg["min_interaction_hours"])
            enr["status"] = STATUS_FROM_BLOCK[enr["block_status"]]
            # EPISODE classifier (parallel); SUSTAINED-episode motion mask
            epi = be.enrich_storm_episode(track, anomaly_present, g6["unusual_episode"].to_numpy(),
                                          zscore, block_ids, btimes, blat, blon, events,
                                          radius_km=icfg["block_radius_km"], sigma=sigma,
                                          min_interaction_hours=icfg["min_interaction_hours"])
            row.update(enr); row.update(epi)
        # PATHWAY classifier (all motion-pass storms)
        pw = be.classify_pathways(track, g6["stall_episode"].to_numpy(), g6["deflection_episode"].to_numpy(),
                                  steer_df, zscore, block_ids, btimes, blat, blon, events,
                                  radius_km=icfg["block_radius_km"], pcfg=pcfg)
        row.update(pw)
        rows.append(row)
    return pd.DataFrame(rows)


BLOCK_FIELDS = ["block_id", "block_strength_sigma", "block_duration_days", "min_tc_block_km",
                "interaction_hours", "interaction_start", "interaction_end", "block_start", "block_end",
                "blocking_pass", "interaction_pass", "block_status"] + EPISODE_FIELDS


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
    pcfg = cfgmod.pathways_cfg_from(conf)
    weights = cfgmod.iconicity_weights_from(conf)
    clim_years = conf.get("blocking", {}).get("clim_years", [1991, 2020])
    buffer_days = a.buffer_days if a.buffer_days is not None else int(conf.get("exclusion", {}).get("buffer_days", 5))
    limit = float(conf.get("exclusion", {}).get("max_fraction_removed", 0.05))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / "by_year_blocking"; cache_dir.mkdir(exist_ok=True)

    cand = load_candidates(a.candidates)
    ref = ap.load_reference(a.reference)
    # pathways are evaluated for every MOTION-pass storm (not only the strict-steering 'pending' set), so
    # pathways A/C can admit storms the strict steering gate rejected.
    motion = cand[cand["motion_pass"].map(lambda v: v is True or str(v).strip().lower() == "true")].copy()
    years = sorted(int(y) for y in motion["season"].unique())
    _log(f"{len(motion)} motion-pass storms across {len(years)} years: {years[:3]}... ")

    ds = era5_io.open_era5()
    clim, _, _ = build_or_load_climatology(ds, clim_years, bcfg, a.coarse_deg, cache_dir / "z500_clim.npz")

    manifest = json.loads((cache_dir / "manifest.json").read_text()) if (cache_dir / "manifest.json").exists() else {"years": {}}
    enriched = []
    for y in years:
        motion_year = motion[motion["season"] == y]
        cache = cache_dir / f"{y}.csv"
        cached = manifest["years"].get(str(y), {})
        if cached.get("n_motion") == len(motion_year) and cached.get("schema") == BLK_SCHEMA and cache.exists():
            enriched.append(pd.read_csv(cache))
            continue
        t0 = time.time()
        df = enrich_year(ref, motion_year, ds, y, clim, bcfg, icfg, pcfg, a.coarse_deg)
        tmp = str(cache) + ".tmp"; df.to_csv(tmp, index=False); Path(tmp).replace(cache)
        n_pw = int(df["pw_candidate"].map(lambda v: v is True or str(v).strip().lower() == "true").sum()) if "pw_candidate" in df else 0
        manifest["years"][str(y)] = dict(n_motion=len(motion_year), schema=BLK_SCHEMA, n_pathway_candidates=n_pw)
        (cache_dir / "manifest.json.tmp").write_text(json.dumps(manifest, indent=2))
        (cache_dir / "manifest.json.tmp").replace(cache_dir / "manifest.json")
        _log(f"{y}: {n_pw}/{len(motion_year)} pathway candidates ({time.time() - t0:.0f}s)")
        enriched.append(df)

    enr = pd.concat(enriched, ignore_index=True) if enriched else pd.DataFrame(columns=["sid"])

    # merge the strict/episode (pending only) + pathway (all motion) fields back into the full candidate
    # table. Stage-1 columns are all-NaN; cast to object so bool/int/str values can be written. `status`
    # is updated ONLY where the strict classifier recomputed it (pending storms), so a steering-rejected
    # storm keeps its stage-1 status.
    cand = cand.set_index("sid"); enr = enr.set_index("sid")
    update_cols = [c for c in (BLOCK_FIELDS + ap.PATHWAY_RAW_FIELDS) if c in enr.columns]
    for col in update_cols:
        if col not in cand.columns:
            cand[col] = np.nan
        cand[col] = cand[col].astype(object)
        src = enr[col].reindex(enr.index)
        cand.loc[enr.index, col] = src
    if "status" in enr.columns:
        smask = enr["status"].notna()
        cand["status"] = cand["status"].astype(object)
        cand.loc[enr.index[smask], "status"] = enr.loc[smask, "status"]
    cand = cand.reset_index()

    ps = pd.Timestamp(a.period_start) if a.period_start else pd.Timestamp(f"{years[0]}-01-01")
    pe = pd.Timestamp(a.period_end) if a.period_end else pd.Timestamp(f"{years[-1]}-12-31")
    aifs_index = pd.read_csv(a.aifs_index)["timestamp"] if a.aifs_index else None

    # PATHWAY post-processing (iconicity, ranks, global + stratified selection, pw_status) BEFORE the
    # candidate CSV is written, so airwie_candidates.csv carries all of it.
    cand = ap.prepare_pathways(cand, buffer_days, ps, pe, limit, weights)

    # STRICT outputs (unchanged: the original airwie_catalogue.json / the ~20-event set)
    res = ap.finalize_outputs(cand, out, buffer_days, ps, pe, limit=limit, aifs_index=aifs_index,
                              years=sorted(int(y) for y in cand["season"].unique()))
    f = res["funnel"]
    # EPISODE-based outputs + strict-vs-episode comparison
    epi = ap.finalize_episode_outputs(cand, out, buffer_days, ps, pe, limit=limit)
    comp = ap.write_classifier_comparison(cand, res["selected"], epi["selected"], out)
    # PATHWAY (revised) outputs + validation
    pwr = ap.finalize_pathways_outputs(cand, out, buffer_days, ps, pe, limit=limit, aifs_index=aifs_index)
    _log(f"STRICT: {f['candidates']} candidates / {len(res['selected'])} selected. "
         f"EPISODE: {epi['n_candidates']} candidates / {len(epi['selected'])} selected "
         f"(newly {len(comp['selected_episode_only'])}). "
         f"PATHWAYS: {pwr['n_candidates']} candidates / {pwr['n_selected']} selected "
         f"(global); stratified {pwr['budget']['n_selected_stratified']}.")
    _log(f"DONE. Wrote {out}/ (strict + *_episode.* + *_pathways.* + comparison + validation)")


if __name__ == "__main__":
    main()
