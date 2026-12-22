# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
AIRWIE physical-impact layer (rainfall + wind; coastal water level stubbed for a later increment).

For each episode-qualified candidate it extracts, from the EXISTING ARCO-ERA5 store, regional hourly
precipitation and 10 m winds around the storm track and computes physically measurable extreme-weather
descriptors (airwie.precip / airwie.wind), then attaches empirical percentile ranks and continuous
labels (airwie.impact_labels). It changes NO physical eligibility criterion, recomputes NO steering, and
does NOT select a new final AIRWIE list -- the event catalogue and budget selection are left untouched.

Safeguards: per-year incremental with a resumable by_year_impacts/ cache + manifest; regional reads only
(never a global field); reuse of era5_io.open_era5; coverage/missing-data recorded per storm.

  python scripts/airwie_physical_impacts.py \
      --candidates results/airwie/airwie_candidates.csv \
      --reference  results/airwie/reference_snapshot.csv \
      --out results/airwie [--radius-km 500] [--sensitivity-radius-km 800] [--years 2017,2012]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from airwie import airwie_pipeline as ap
from airwie import coastal_water as cw
from airwie import impact_labels as il
from airwie import precip as pr
from airwie import wind as wd
from airwie.coastline import CoastlineIndex

SCHEMA = "v0.1"
TARGET = {"2017228N14314": "Harvey", "2012296N14283": "Sandy",
          "2001157N28265": "Allison", "2008245N17323": "Ike"}
NA = dict(keep_default_na=False, na_values=["", "NaN", "nan", "NULL", "null", "#N/A"])


def _log(m):
    print(f"[airwie-impact] {m}", flush=True)


def _b(v):
    return v is True or str(v).strip().lower() in ("true", "1", "1.0")


def _land_grid(coast, lat, lon):
    # global_land_mask wants longitudes in [-180, 180]; the ERA5 box is on a 0-360 (or continuous) branch.
    lon180 = ((np.asarray(lon, float) + 180.0) % 360.0) - 180.0
    LAT, LON = np.meshgrid(np.asarray(lat, float), lon180, indexing="ij")
    return CoastlineIndex.is_land(LAT, LON) if coast is not None else np.zeros(LAT.shape, bool)


def storm_impacts(reader, track, es, ee, coast, radius_km, sens_km):
    """Rainfall + wind descriptors for ONE storm: lifetime (unprefixed) and episode (epi_), plus a
    sensitivity-radius rainfall set (r{sens}_). Returns a flat dict incl. coverage counters."""
    from airwie.era5_impacts import box_contains_footprint, swath_box
    t0 = pd.Timestamp(pd.to_datetime(track["time"]).min())
    t1 = pd.Timestamp(pd.to_datetime(track["time"]).max())
    big_r = max(radius_km, sens_km)
    box = swath_box(track, big_r)                              # padding derived from the swath radius

    precip_mm, ptimes, lat, lon = reader.precip_box(t0, t1, box)
    u10, v10, wtimes, wlat, wlon = reader.wind_box(t0, t1, box)
    out = {"n_hours_read": len(ptimes), "box_ny": len(lat), "box_nx": len(lon)}
    if len(ptimes) == 0:
        out["data_coverage"] = "no_data"
        return out
    ok_box, _ = box_contains_footprint(box, track, big_r)
    out["box_contains_footprint"] = bool(ok_box)

    land = _land_grid(coast, lat, lon)
    # episode END-mask (rainfall includes preceding hours via the full series; wind slices these hours)
    epi = ((ptimes >= pd.Timestamp(es)) & (ptimes <= pd.Timestamp(ee))
           if pd.notna(es) and pd.notna(ee) else np.ones(len(ptimes), bool))

    # --- rainfall at the primary radius: footprint (primary) + moving swath (diagnostic) ---
    swath = pr.swath_mask(ptimes, lat, lon, track, radius_km)
    fp = pr.footprint_mask(ptimes, lat, lon, track, radius_km, swath=swath)
    rain_life = pr.rainfall_metrics(precip_mm, ptimes, lat, lon, track, land=land, radius_km=radius_km,
                                    end_mask=None, footprint=fp, swath=swath)
    rain_epi = pr.rainfall_metrics(precip_mm, ptimes, lat, lon, track, land=land, radius_km=radius_km,
                                   end_mask=epi, footprint=fp, swath=swath)
    out.update(rain_life)
    out.update({f"epi_{k}": v for k, v in rain_epi.items()})

    # --- rainfall sensitivity at the larger radius (headline accumulations only) ---
    if sens_km and sens_km != radius_km:
        swath_s = pr.swath_mask(ptimes, lat, lon, track, sens_km)
        fp_s = pr.footprint_mask(ptimes, lat, lon, track, sens_km, swath=swath_s)
        rain_s = pr.rainfall_metrics(precip_mm, ptimes, lat, lon, track, land=land, radius_km=sens_km,
                                     end_mask=None, footprint=fp_s, swath=swath_s)
        for k in ("max_24h_rain_mm", "max_72h_rain_mm", "max_120h_rain_mm", "max_72h_rain_land_mm",
                  "max_area_ge200mm_72h_km2"):
            out[f"r{int(sens_km)}_{k}"] = rain_s.get(k)

    # --- wind: lifetime + episode (instantaneous; episode just slices its hours) ---
    wind_life = wd.wind_metrics(u10, v10, wtimes, wlat, wlon, track, land=land,
                                radius_km=radius_km, precomputed_mask=swath)
    wind_epi = wd.wind_metrics(u10[epi], v10[epi], wtimes[epi], wlat, wlon, track, land=land,
                               radius_km=radius_km, precomputed_mask=swath[epi])
    out.update({k: v for k, v in wind_life.items() if k not in ("wind_n_hours", "any_swath")})
    out.update({f"epi_{k}": v for k, v in wind_epi.items() if k not in ("wind_n_hours", "any_swath")})

    out["data_coverage"] = "ok" if rain_life.get("any_footprint") else "no_footprint"
    out["radius_km"] = float(radius_km)
    out["sensitivity_radius_km"] = float(sens_km) if sens_km else np.nan
    return out


def _open_reader():
    from airwie.era5_impacts import Era5BoxReader
    from airwie.era5_io import open_era5
    _log("opening ARCO-ERA5 (regional reads only)")
    return Era5BoxReader(open_era5())


def process_year(reader, cand_year, ref, coast, radius_km, sens_km):
    rows = []
    for _, c in cand_year.iterrows():
        sid = c["sid"]
        g = ref[ref["sid"] == sid].sort_values("time")
        base = dict(sid=sid, season=c.get("season"), basin=c.get("basin"),
                    storm_name=c.get("storm_name", sid), motion_type=c.get("motion_type"))
        if len(g) < 2:
            rows.append({**base, "data_coverage": "no_track"})
            continue
        es, ee = c.get("episode_interaction_start"), c.get("episode_interaction_end")
        try:
            imp = storm_impacts(reader, g, es, ee, coast, radius_km, sens_km)
        except Exception as exc:
            rows.append({**base, "data_coverage": f"error: {type(exc).__name__}: {exc}"})
            continue
        rows.append({**base, **imp})
    return pd.DataFrame(rows)


def main(argv=None, reader=None, coast=None):
    pa = argparse.ArgumentParser(description="AIRWIE physical-impact (rainfall+wind) extraction")
    pa.add_argument("--candidates", required=True)
    pa.add_argument("--reference", required=True)
    pa.add_argument("--out", default="results/airwie")
    pa.add_argument("--radius-km", type=float, default=None)
    pa.add_argument("--sensitivity-radius-km", type=float, default=None)
    pa.add_argument("--config", default=None)
    pa.add_argument("--years", default=None, help="comma-separated subset of seasons to (re)process")
    pa.add_argument("--coast-resolution", type=float, default=0.25)
    pa.add_argument("--fetch-coastal", action="store_true",
                    help="ingest NOAA CO-OPS gauge observations (needs internet; off by default)")
    pa.add_argument("--coast-datum", default="MSL")
    a = pa.parse_args(argv)
    from airwie import config as cfgmod
    conf = cfgmod.load_config(a.config)
    icfg = cfgmod.impacts_cfg_from(conf)
    a.radius_km = a.radius_km if a.radius_km is not None else float(icfg["radius_km"])
    a.sensitivity_radius_km = (a.sensitivity_radius_km if a.sensitivity_radius_km is not None
                               else float(icfg["sensitivity_radius_km"]))
    excl = conf.get("exclusion", {}) if isinstance(conf, dict) else {}
    buffer_days = int(excl.get("buffer_days", 5)); limit = float(excl.get("max_fraction_removed", 0.05))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / "by_year_impacts"; cache_dir.mkdir(exist_ok=True)

    cand = pd.read_csv(a.candidates, parse_dates=["genesis", "lysis"], **NA)
    ep = cand[cand["episode_pass"].map(_b)].copy() if "episode_pass" in cand else cand.copy()
    _log(f"{len(ep)} episode-qualified candidates")
    ref = ap.load_reference(a.reference)

    if coast is None and CoastlineIndex.available():
        coast = CoastlineIndex.build(resolution_deg=a.coast_resolution, cache=out / "coastline_points.npz")
    elif coast is None:
        _log("WARNING: global_land_mask not installed -> land-restricted metrics will be NaN")

    years = sorted(int(y) for y in ep["season"].dropna().unique())
    only = {int(x) for x in a.years.split(",")} if a.years else None
    manifest = json.loads((cache_dir / "manifest.json").read_text()) if (cache_dir / "manifest.json").exists() else {"years": {}}

    parts = []
    for y in years:
        cand_y = ep[ep["season"] == y]
        cache = cache_dir / f"{y}.csv"
        done = manifest["years"].get(str(y), {})
        force = only is not None and y in only           # --years forces reprocessing of those seasons
        cached_ok = done.get("schema") == SCHEMA and done.get("n") == len(cand_y) and cache.exists()
        if cached_ok and not force:
            _log(f"year {y}: cached ({len(cand_y)} storms)")
            parts.append(pd.read_csv(cache, **NA)); continue
        if reader is None:
            reader = _open_reader()
        _log(f"year {y}: {len(cand_y)} storms")
        dfy = process_year(reader, cand_y, ref, coast, a.radius_km, a.sensitivity_radius_km)
        tmp = str(cache) + ".tmp"; dfy.to_csv(tmp, index=False); Path(tmp).replace(cache)
        manifest["years"][str(y)] = dict(n=len(cand_y), schema=SCHEMA)
        (cache_dir / "manifest.json.tmp").write_text(json.dumps(manifest, indent=2))
        (cache_dir / "manifest.json.tmp").replace(cache_dir / "manifest.json")
        parts.append(dfy)

    impacts = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    # Task 6: validate coverage BEFORE ranking. Metrics on incomplete windows are already NaN (never low),
    # and percentile ranks ignore NaN, so an under-covered storm does not rank spuriously.
    cov = impacts["data_coverage"].value_counts().to_dict() if "data_coverage" in impacts else {}
    _log(f"coverage before ranking: {cov}")
    impacts = il.add_percentile_ranks(impacts)
    impacts = il.add_impact_labels(impacts)
    _atomic(impacts, out / "airwie_physical_impacts.csv")

    _rankings(impacts, out)

    # Task 5: coastal water levels (offline stub by default; NOAA CO-OPS ingestion with --fetch-coastal)
    ep_named = ep.assign(storm_name=ep.get("storm_name", ep["sid"]))
    if a.fetch_coastal:
        _log("ingesting NOAA CO-OPS gauge observations (US Atlantic/E-Pacific storms)")
        tl = _track_lookup(ref); ll = _landfall_lookup(ref, coast)
        cws = cw.gauge_observations(ep_named, do_fetch=True, cache_dir=str(out / "coops_cache"),
                                    track_lookup=tl, landfall_lookup=ll, datum=a.coast_datum)
    else:
        cws = cw.gauge_observations(ep_named, do_fetch=False)
    cws.to_csv(out / "coastal_water_level_observations.csv", index=False)
    # merge the observed residual/total back so the labels/comparison can use them
    impacts = _merge_coastal(impacts, cws)
    _atomic(impacts, out / "airwie_physical_impacts.csv")

    _comparison(impacts, out, a.radius_km, a.sensitivity_radius_km)
    _impact_selection(impacts, ep, out, buffer_days, limit)

    _log(f"DONE. {len(impacts)} candidates described. coverage={cov}. Wrote {out}/")


def _track_lookup(ref):
    def lk(sid):
        g = ref[ref["sid"] == sid].sort_values("time")
        return g[["time", "lat", "lon"]] if len(g) else None
    return lk


def _landfall_lookup(ref, coast):
    def lk(sid):
        if coast is None:
            return None
        g = ref[ref["sid"] == sid].sort_values("time")
        if len(g) == 0:
            return None
        land = np.asarray(coast.is_land(g["lat"].to_numpy(float), g["lon"].to_numpy(float)), bool)
        t = pd.DatetimeIndex(g["time"])
        return t[land][0] if land.any() else None
    return lk


def _merge_coastal(impacts, cws):
    if "sid" not in impacts or len(cws) == 0:
        return impacts
    keep = cws[["sid", "max_total_water_level_m", "max_coastal_residual_m", "water_level_datum",
                "n_gauges_valid", "station_id"]].copy()
    merged = impacts.merge(keep, on="sid", how="left")
    # refresh the coastal percentile + label now that residuals may exist
    merged = il.add_percentile_ranks(merged)
    merged = il.add_impact_labels(merged)
    return merged


def _rankings(impacts, out):
    if "max_72h_rain_mm" in impacts:
        r = impacts.sort_values("max_72h_rain_mm", ascending=False)
        cols = [c for c in ["sid", "storm_name", "season", "basin", "max_24h_rain_mm", "max_72h_rain_mm",
                            "max_120h_rain_mm", "max_72h_rain_land_mm", "max_area_ge200mm_72h_km2",
                            "max_72h_rain_mm_pct", "extreme_rainfall", "persistent_rainfall"] if c in r]
        r = r[cols].copy(); r.insert(len(cols), "rank", np.arange(1, len(r) + 1))
        _atomic(r, out / "rainfall_ranking.csv")
    if "max_10m_wind_ms" in impacts:
        wcol = "max_land_area_gt33_ms_km2" if "max_land_area_gt33_ms_km2" in impacts else "max_area_gt33_ms_km2"
        w = impacts.sort_values(wcol, ascending=False)
        cols = [c for c in ["sid", "storm_name", "season", "basin", "max_10m_wind_ms", "max_10m_wind_land_ms",
                            "max_area_gt17_ms_km2", "max_area_gt25_ms_km2", "max_area_gt33_ms_km2",
                            "max_land_area_gt33_ms_km2", "extreme_wind_footprint"] if c in w]
        w = w[cols].copy(); w.insert(len(cols), "rank", np.arange(1, len(w) + 1))
        _atomic(w, out / "wind_ranking.csv")


def _popcov(impacts, metric):
    """Population size (non-null) and coverage-complete fraction for a metric, for honest reporting."""
    if metric not in impacts:
        return 0, np.nan
    n = int(pd.to_numeric(impacts[metric], errors="coerce").notna().sum())
    cc = impacts.get("coverage_complete")
    frac = float(cc.map(_b).mean()) if cc is not None and len(impacts) else np.nan
    return n, frac


def _metric_line(by, impacts, sid, label, col, pct_col=None):
    if sid not in by.index:
        return f"  - {label}: not in candidate set"
    r = by.loc[sid]
    n, cov = _popcov(impacts, col)
    pct = _fmt(r.get(pct_col)) if pct_col else "n/a"
    return (f"  - {label}: {_fmt(r.get(col))} | percentile {pct} | "
            f"N={n} with data, coverage-complete {('%.0f%%' % (100*cov)) if np.isfinite(cov) else 'n/a'}")


def _comparison(impacts, out, radius_km, sens_km):
    by = impacts.set_index("sid") if "sid" in impacts else impacts
    N = len(impacts)
    L = ["# AIRWIE physical-impact comparison (reported, never forced into selection)\n",
         (f"Rainfall/wind within {radius_km:.0f} km of track (sensitivity {sens_km:.0f} km) over the "
          f"{N}-storm episode-qualified population. Each metric below gives the storm's value, its empirical "
          "percentile, the reference-population size with data (N), and the fraction of the population with "
          "complete temporal coverage. ERA5 0.25 deg UNDERESTIMATES TC peak winds (metrics are lower "
          "bounds, relative ranking only). Missing data is reported as missing, never as zero.\n")]

    L.append("## Harvey (2017228N14314) -- rainfall accumulation & land footprint")
    L += [_metric_line(by, impacts, "2017228N14314", "max 72 h rainfall (mm)", "max_72h_rain_mm", "max_72h_rain_mm_pct"),
          _metric_line(by, impacts, "2017228N14314", "max 120 h rainfall (mm)", "max_120h_rain_mm", "max_120h_rain_mm_pct"),
          _metric_line(by, impacts, "2017228N14314", "max 72 h rainfall over land (mm)", "max_72h_rain_land_mm", "max_72h_rain_land_mm_pct"),
          _metric_line(by, impacts, "2017228N14314", ">=200 mm/72 h footprint (km^2)", "max_area_ge200mm_72h_km2", "max_area_ge200mm_72h_km2_pct"),
          _metric_line(by, impacts, "2017228N14314", "moving-swath max 72 h (mm, diagnostic)", "max_72h_rain_swath_mm")]

    L.append("\n## Sandy (2012296N14283) -- wind footprint & coastal water level")
    L += [_metric_line(by, impacts, "2012296N14283", "max 10 m wind (m/s)", "max_10m_wind_ms", "max_10m_wind_ms_pct"),
          _metric_line(by, impacts, "2012296N14283", "land area >=33 m/s (km^2)", "max_land_area_gt33_ms_km2", "max_land_area_gt33_ms_km2_pct"),
          _metric_line(by, impacts, "2012296N14283", "area >=25 m/s (km^2)", "max_area_gt25_ms_km2"),
          _metric_line(by, impacts, "2012296N14283", "max coastal non-tidal residual (m)", "max_coastal_residual_m", "max_coastal_residual_m_pct"),
          _metric_line(by, impacts, "2012296N14283", "max total water level (m, w/ datum)", "max_total_water_level_m")]
    L.append("\n_Sandy's coastal water level/residual are populated by NOAA CO-OPS ingestion "
             "(scripts/airwie_physical_impacts.py --fetch-coastal); without it they are missing (not zero). "
             "Landward-deflection and landfall timing come from the diversity layer (airwie.landfall)._")

    # Task 7: other physically eligible storms with similarly extreme characteristics
    L.append("\n## Other storms with similarly extreme characteristics")
    for title, col in [("Top rainfall (max 72 h)", "max_72h_rain_mm"),
                       ("Top wind footprint (land >=33 m/s)", "max_land_area_gt33_ms_km2")]:
        L.append(f"\n**{title}**")
        if col in impacts:
            top = impacts.dropna(subset=[col]).sort_values(col, ascending=False).head(6)
            for _, r in top.iterrows():
                pc = r.get(col + "_pct")
                L.append(f"  - {r.get('storm_name', r['sid'])} ({r['sid']}, {r.get('basin')}): "
                         f"{_fmt(r.get(col))}  (pct {_fmt(pc)})")
        else:
            L.append("  - metric not available")
    (out / "physical_impact_comparison.md").write_text("\n".join(L) + "\n")


def _impact_selection(impacts, ep, out, buffer_days, limit):
    """Task 8: a consequence-prioritising selection (rank by physical-impact score under the SAME 5%
    budget), compared against the UNCHANGED diversity and global-iconicity catalogues. Harvey/Sandy are
    not hard-coded; they enter only if their impact score earns it. Impact metrics are kept separate from
    meteorological eligibility -- only episode-qualified candidates are eligible; impact only re-orders."""
    from airwie import diversity as dv
    base = ep[["sid", "season", "basin", "genesis", "lysis"]].drop_duplicates("sid")
    score_cols = [c for c in ["compound_physical_extremes", "extreme_rainfall", "extreme_wind_footprint",
                              "extreme_coastal_water_level"] if c in impacts]
    m = impacts[["sid", *score_cols]].merge(base, on="sid", how="inner")
    if not len(m) or "compound_physical_extremes" not in m:
        _atomic(pd.DataFrame(columns=["sid", "impact_score"]), out / "impact_selection_comparison.csv")
        return
    m["impact_score"] = pd.to_numeric(m["compound_physical_extremes"], errors="coerce").fillna(
        m[score_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)).fillna(0.0)
    ps = pd.Timestamp(f"{int(m['season'].min())}-01-01"); pe = pd.Timestamp(f"{int(m['season'].max())}-12-31")
    sel = dv.select_global_baseline(m, buffer_days, ps, pe, limit=limit, score_col="impact_score")
    out_df = sel.rename(columns={"selected_global": "selected_impact_priority"})

    # membership in the UNCHANGED catalogues (read-only; never modified here)
    div_sids = _catalogue_sids(out / "airwie_catalogue_diversity.json")
    glob_sids = _catalogue_sids(out / "airwie_catalogue_global_baseline.json")
    if div_sids is None or glob_sids is None:
        dpath = out / "airwie_candidates_diversity.csv"
        if dpath.exists():
            dd = pd.read_csv(dpath, **NA)
            div_sids = set(dd.loc[dd.get("selected_diversity").map(_b), "sid"]) if "selected_diversity" in dd else set()
            glob_sids = set(dd.loc[dd.get("selected_global").map(_b), "sid"]) if "selected_global" in dd else set()
    in_div = out_df["sid"].isin(div_sids) if div_sids is not None else pd.Series(False, index=out_df.index)
    in_glob = out_df["sid"].isin(glob_sids) if glob_sids is not None else pd.Series(False, index=out_df.index)
    out_df["in_diversity_selection"] = in_div if div_sids is not None else np.nan
    out_df["in_global_selection"] = in_glob if glob_sids is not None else np.nan
    out_df["impact_priority_only"] = out_df["selected_impact_priority"] & (~in_div) & (~in_glob)
    cols = ["sid", "season", "basin", "impact_score", *score_cols,
            "selected_impact_priority", "in_diversity_selection", "in_global_selection", "impact_priority_only"]
    _atomic(out_df[[c for c in cols if c in out_df]].sort_values("impact_score", ascending=False),
            out / "impact_selection_comparison.csv")


def _catalogue_sids(path):
    if not Path(path).exists():
        return None
    try:
        c = json.loads(Path(path).read_text())
        recs = c if isinstance(c, list) else c.get("events", c.get("records", []))
        return {str(r.get("event_id") or r.get("sid")) for r in recs}
    except Exception:
        return None


def _fmt(x):
    if x is None or (np.isscalar(x) and pd.isna(x)):
        return "n/a (missing)"
    return f"{float(x):.3f}" if isinstance(x, (int, float, np.floating)) else str(x)


def _atomic(df, path):
    tmp = str(path) + ".tmp"; df.to_csv(tmp, index=False); Path(tmp).replace(path)


if __name__ == "__main__":
    main()
