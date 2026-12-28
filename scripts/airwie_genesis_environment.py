# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
"""
AIRWIE exceptional-genesis-environment pathway -- ERA5 driver (runs where ARCO-ERA5/GCS is reachable).

For every IBTrACS genesis event (1980-2022) it extracts the large-scale environment over the preceding
48 h at the genesis location (200-800 km annulus, inner core excluded): deep-layer 200-850 hPa shear,
600 hPa relative humidity, SST, 850 hPa (background) vorticity and 200 hPa divergence / vorticity. It
builds a SEPARATE local-seasonal ERA5 shear climatology (never the TC-conditioned steering reference),
scores each genesis shear as an empirical percentile of that climatology AND of the other genesis
environments, computes spatially-smoothed genesis-location rarity per basin (South Atlantic -> insufficient
_reference, never an extreme percentile from 3 storms), and flags provisional candidates from an unusual
COMBINATION of continuous diagnostics -- never a single rare-basin flag, no ML model.

It writes genesis_environment_features.csv, genesis_environment_candidates.csv, genesis_rarity_by_basin.csv,
catarina_genesis_diagnostics.md and genesis_pathway_comparison.md. It tags selection_pathway
(blocking_interaction / exceptional_genesis_environment; a storm may be both) but NEVER merges the genesis
candidates into the exclusion catalogue and NEVER changes the existing blocking selection.

Example (VM):
  python scripts/airwie_genesis_environment.py --ibtracs ibtracs.ALL.list.v04r01.csv \
      --out results/airwie --blocking-candidates results/airwie/airwie_candidates.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from airwie import config as cfgmod
from airwie import era5_io as io
from airwie import genesis_environment as ge

NA = dict(keep_default_na=False, na_values=["", "NaN", "nan", "NULL", "null", "#N/A"])
SYNOPTIC = (0, 6, 12, 18)
CATARINA = "2004086S29318"
# IBTrACS v04 .list columns (0-indexed) used here
COL = dict(SID=0, SEASON=1, BASIN=3, ISO_TIME=6, LAT=8, LON=9)


def _log(m):
    print(f"[airwie-genesis] {m}", flush=True)


# --------------------------------------------------------------------------- IBTrACS genesis
def load_genesis(path, period):
    """First recorded point of every storm in the period -> genesis table (sid, basin, season, time,
    lat, lon). Longitudes normalised to 0..360 for ERA5."""
    df = pd.read_csv(path, skiprows=[1], usecols=["SID", "SEASON", "BASIN", "ISO_TIME", "LAT", "LON"],
                     dtype=str, **NA)
    df["season"] = pd.to_numeric(df["SEASON"], errors="coerce")
    df["time"] = pd.to_datetime(df["ISO_TIME"], errors="coerce")
    df["lat"] = pd.to_numeric(df["LAT"], errors="coerce")
    df["lon"] = pd.to_numeric(df["LON"], errors="coerce") % 360.0
    df = df.dropna(subset=["time", "lat", "lon", "season"])
    df = df[(df["season"] >= period[0]) & (df["season"] <= period[1])]
    df = df.rename(columns={"SID": "sid", "BASIN": "basin"})
    gen = df.sort_values(["sid", "time"]).groupby("sid", as_index=False).first()
    return gen[["sid", "basin", "season", "time", "lat", "lon"]]


def window_times(genesis_time, lead_hours, step_h=6):
    g = pd.Timestamp(genesis_time).round("h")
    start = (g - pd.Timedelta(hours=lead_hours))
    return pd.date_range(start, g, freq=f"{step_h}h")


# --------------------------------------------------------------------------- per-genesis ERA5 features
def genesis_features_one(ds, row, gcfg):
    gt = pd.Timestamp(row["time"])
    times = window_times(gt, gcfg["lead_hours"])
    W, grid, lon0b = io.read_genesis_window_times(ds, float(row["lat"]), float(row["lon"]), times,
                                                  radius_deg=gcfg["annulus_outer_km"] / 111.0 + 2.0)
    rh = ge.relative_humidity_from_qt(W["q600"], W["t600"], 600.0)
    inner, outer = gcfg["annulus_inner_km"], gcfg["annulus_outer_km"]
    recs = []
    for k in range(len(times)):
        f = dict(u850=W["u850"][k], v850=W["v850"][k], u200=W["u200"][k], v200=W["v200"][k],
                 rh600=rh[k], sst=W["sst"][k])
        d = ge.environmental_descriptors(f, grid, float(row["lat"]), lon0b, inner, outer)
        d["time"] = times[k]
        recs.append(d)
    ser = pd.DataFrame(recs)
    sw = ge.shear_window_stats(ser["shear_ms"].to_numpy(float), ser["time"], gt,
                               lead_hours=gcfg["lead_hours"], low_threshold_ms=gcfg["low_shear_ms"])
    out = dict(sid=row["sid"], basin=row["basin"], season=int(row["season"]),
               genesis_time=str(gt), lat=float(row["lat"]), lon=float(row["lon"]), **sw)
    for c in ["rh600_env", "sst_env", "vort850_env", "vort850_core", "div200_env", "vort200_env"]:
        out[c] = float(np.nanmean(ser[c])) if c in ser else np.nan
    return out


# --------------------------------------------------------------------------- shear climatology (separate)
def _cell(lat, lon, deg):
    return (float(np.floor(lat / deg) * deg), float(np.floor((lon % 360.0) / deg) * deg))


def build_shear_climatology(ds, genesis_df, gcfg, cell_deg=5.0, sample_days=(5, 15, 25),
                            sample_hours=(0, 12)):
    """Local-seasonal ERA5 shear climatology: for each (cell, month) that hosts a genesis, sample the
    200-850 hPa environmental shear at the cell centre across the reference years. Returns a tidy frame
    (clat, clon, month, shear) -- the empirical distribution each genesis is scored against. This is an
    INDEPENDENT climatology; it does not read or reuse the TC-conditioned steering reference."""
    y0, y1 = gcfg["shear_climo_years"]
    years = list(range(int(y0), int(y1) + 1))
    inner, outer = gcfg["annulus_inner_km"], gcfg["annulus_outer_km"]
    cells = set()
    for _, r in genesis_df.iterrows():
        cl, co = _cell(r["lat"], r["lon"], cell_deg)
        cells.add((cl, co, int(pd.Timestamp(r["time"]).month)))
    _log(f"shear climatology: {len(cells)} (cell,month) pairs x {len(years)} years")
    rows = []
    for n, (clat, clon, month) in enumerate(sorted(cells)):
        clat_c, clon_c = clat + cell_deg / 2.0, clon + cell_deg / 2.0
        times = []
        for yr in years:
            for day in sample_days:
                for hr in sample_hours:
                    try:
                        times.append(pd.Timestamp(yr, month, day, hr))
                    except ValueError:
                        pass
        times = times[: gcfg["shear_climo_max_samples"]]
        try:
            W, grid, lon0b = io.read_genesis_window_times(ds, clat_c, clon_c, times,
                                                          radius_deg=outer / 111.0 + 2.0)
        except Exception as e:                       # noqa: BLE001 - climatology cell is skippable
            _log(f"  climo cell {clat},{clon} m{month} failed: {e}")
            continue
        for k in range(len(times)):
            sh, _ = ge.environmental_shear(W["u850"][k], W["v850"][k], W["u200"][k], W["v200"][k],
                                           grid, clat_c, lon0b, inner, outer)
            if np.isfinite(sh):
                rows.append((clat, clon, month, round(float(sh), 3)))
        if (n + 1) % 50 == 0:
            _log(f"  climo {n + 1}/{len(cells)} cells sampled")
    return pd.DataFrame(rows, columns=["clat", "clon", "month", "shear"])


def shear_climo_percentile(climo, lat, lon, month, shear_value, cell_deg=5.0):
    cl, co = _cell(lat, lon, cell_deg)
    s = climo[(climo["clat"] == cl) & (climo["clon"] == co) & (climo["month"] == month)]["shear"]
    return ge.empirical_percentile(shear_value, s.to_numpy(float), side="low")   # (pct, n, se)


# --------------------------------------------------------------------------- descriptor percentiles
def _rank_descriptors(df):
    """Percentile-rank the raw environmental descriptors across the genesis population (for the
    combination). Higher percentile = more extreme in the exceptional direction already handled by
    combine_exceptional's per-axis 'side'."""
    e = df.copy()
    for raw, pct in [("rh600_env", "rh600_pct"), ("sst_env", "sst_pct"),
                     ("vort850_env", "vort850_env_pct"), ("div200_env", "div200_env_pct")]:
        if raw in e:
            e[pct] = pd.to_numeric(e[raw], errors="coerce").rank(pct=True).round(4)
    # shear vs the other genesis environments (low shear = rare); complements the climatology percentile
    if "shear_mean_ms" in e:
        e["shear_vs_genesis_pct"] = pd.to_numeric(e["shear_mean_ms"], errors="coerce").rank(pct=True).round(4)
    return e


# --------------------------------------------------------------------------- selection pathway
def _blocking_pathway(ref_path):
    if not ref_path or not Path(ref_path).exists():
        return None
    c = pd.read_csv(ref_path, **NA)
    def b(col):
        return c[col].astype(str).str.lower().isin(["true", "1", "1.0"]) if col in c else pd.Series(False, index=c.index)
    blk = b("blocking_detected") | b("episode_pass") | (c.get("status", "") == "candidate")
    if "pw_candidate" in c:
        blk = blk | b("pw_candidate")
    return pd.DataFrame({"sid": c["sid"], "blocking_pathway": blk.values}).drop_duplicates("sid")


# --------------------------------------------------------------------------- diagnostics writers
def _storm_block(feat, sid):
    r = feat[feat["sid"] == sid]
    if not len(r):
        return f"- `{sid}`: not found in genesis features.\n"
    r = r.iloc[0]
    keys = ["basin", "season", "genesis_time", "lat", "lon", "shear_mean_ms", "shear_min_ms",
            "low_shear_hours", "shear_climo_pct", "shear_climo_n", "shear_vs_genesis_pct",
            "rh600_env", "sst_env", "vort850_env", "div200_env", "genesis_rarity_pct", "genesis_status",
            "n_exceptional_axes", "exceptional_families", "exceptional_combo_score",
            "exceptional_genesis_candidate", "selection_pathway"]
    lines = [f"  - **{k}**: {r[k]}" for k in keys if k in r.index]
    return "\n".join(lines) + "\n"


def write_catarina_md(feat, out):
    L = ["# Catarina (2004086S29318) -- genesis-environment diagnostics\n",
         "South Atlantic genesis. Reported here for diagnostic comparison ONLY; Catarina is never "
         "hard-coded into the selection criteria, and the South Atlantic basin is `insufficient_reference` "
         "for genesis-location rarity (n=3), so no extreme location percentile is assigned to it.\n",
         "## Catarina\n", _storm_block(feat, CATARINA),
         "## Sample genesis events from other basins (for comparison)\n"]
    other = feat[feat["sid"] != CATARINA].dropna(subset=["shear_climo_pct"])
    sample = (other.sort_values("exceptional_combo_score", ascending=False)
              .groupby("basin").head(1).sort_values("basin"))
    for sid in sample["sid"].head(6):
        L.append(f"### {sample[sample['sid'] == sid]['basin'].iloc[0]} -- `{sid}`\n")
        L.append(_storm_block(feat, sid))
    (out / "catarina_genesis_diagnostics.md").write_text("\n".join(L) + "\n")


def write_pathway_md(feat, out):
    has = "selection_pathway" in feat
    nb = int(feat.get("blocking_interaction", pd.Series(False, index=feat.index)).sum()) if has else 0
    ng = int(feat.get("exceptional_genesis_environment", pd.Series(False, index=feat.index)).sum()) if has else 0
    both = int(((feat.get("blocking_interaction", False)) & (feat.get("exceptional_genesis_environment", False))).sum()) if has else 0
    L = ["# Genesis-environment vs blocking-interaction pathways\n",
         "Two INDEPENDENT selection pathways; a storm may qualify through both. The blocking pathway is "
         "unchanged. Neither set is merged into the exclusion catalogue at this stage.\n",
         f"- storms with genesis features: {len(feat)}",
         f"- exceptional_genesis_environment candidates: {ng}",
         f"- blocking_interaction storms (existing pathway): {nb}",
         f"- qualify through BOTH pathways: {both}",
         f"- genesis-only (not blocking): {ng - both}\n",
         "## Exceptional-genesis candidates by basin\n"]
    cand = (feat[feat["exceptional_genesis_candidate"].astype(bool)]
            if "exceptional_genesis_candidate" in feat else feat.iloc[:0])
    L.append(cand["basin"].value_counts().to_string() if len(cand) else "(none)")
    (out / "genesis_pathway_comparison.md").write_text("\n".join(L) + "\n")


# --------------------------------------------------------------------------- main
def main(argv=None):
    pa = argparse.ArgumentParser()
    pa.add_argument("--ibtracs", required=True)
    pa.add_argument("--out", default="results/airwie")
    pa.add_argument("--blocking-candidates", default=None,
                    help="airwie_candidates.csv to tag the existing blocking pathway (selection_pathway)")
    pa.add_argument("--config", default=None)
    pa.add_argument("--period", nargs=2, type=int, default=None)
    pa.add_argument("--years", default=None, help="comma-separated subset of seasons to (re)process")
    pa.add_argument("--climo-cell-deg", type=float, default=5.0)
    a = pa.parse_args(argv)

    conf = cfgmod.load_config(a.config)
    gcfg = cfgmod.genesis_environment_cfg_from(conf)
    period = a.period or gcfg["reference_period"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / "by_season_genesis"; cache_dir.mkdir(exist_ok=True)

    gen = load_genesis(a.ibtracs, period)
    _log(f"{len(gen)} genesis events {period[0]}-{period[1]} across basins {sorted(gen['basin'].unique())}")

    # genesis-location rarity (offline, pure IBTrACS)
    rar = ge.genesis_rarity(gen.assign(time=gen["time"]), min_storms=gcfg["min_storms"],
                            bandwidth_km=gcfg["genesis_bandwidth_km"])
    ge.genesis_rarity_by_basin(rar).to_csv(out / "genesis_rarity_by_basin.csv", index=False)

    ds = io.open_era5()

    # shear climatology (cached)
    climo_path = out / "shear_climatology_samples.csv"
    if climo_path.exists():
        climo = pd.read_csv(climo_path, **NA)
        _log(f"loaded cached shear climatology ({len(climo)} samples)")
    else:
        climo = build_shear_climatology(ds, gen, gcfg, cell_deg=a.climo_cell_deg)
        climo.to_csv(climo_path, index=False)
    only = {int(x) for x in a.years.split(",")} if a.years else None

    # per-season genesis features (resumable)
    parts = []
    for yr in sorted(gen["season"].unique()):
        yr = int(yr)
        cache = cache_dir / f"{yr}.csv"
        g_y = gen[gen["season"] == yr]
        if cache.exists() and not (only and yr in only):
            parts.append(pd.read_csv(cache, **NA)); continue
        _log(f"season {yr}: {len(g_y)} genesis events")
        recs = []
        for _, row in g_y.iterrows():
            try:
                recs.append(genesis_features_one(ds, row, gcfg))
            except Exception as e:                   # noqa: BLE001 - one storm must not kill the run
                _log(f"  {row['sid']} failed: {e}")
                recs.append(dict(sid=row["sid"], basin=row["basin"], season=yr,
                                 genesis_time=str(row["time"]), lat=float(row["lat"]),
                                 lon=float(row["lon"]), shear_mean_ms=np.nan))
        dfy = pd.DataFrame(recs)
        tmp = str(cache) + ".tmp"; dfy.to_csv(tmp, index=False); Path(tmp).replace(cache)
        parts.append(dfy)
    feat = pd.concat(parts, ignore_index=True)

    # shear climatology percentile per genesis
    pcts = feat.apply(lambda r: shear_climo_percentile(climo, r["lat"], r["lon"],
                      pd.Timestamp(r["genesis_time"]).month, r["shear_mean_ms"], a.climo_cell_deg), axis=1)
    feat["shear_climo_pct"] = [p[0] for p in pcts]
    feat["shear_climo_n"] = [p[1] for p in pcts]
    feat["shear_climo_se"] = [p[2] for p in pcts]

    feat = _rank_descriptors(feat)
    feat = feat.merge(rar[["sid", "genesis_rarity_pct", "genesis_density", "status"]]
                      .rename(columns={"status": "genesis_status"}), on="sid", how="left")
    feat = ge.combine_exceptional(feat, tail=gcfg["combo_tail"], min_axes=gcfg["combo_min_axes"])

    # selection pathways (blocking pathway unchanged; a storm may be both)
    blk = _blocking_pathway(a.blocking_candidates)
    if blk is not None:
        feat = feat.merge(blk, on="sid", how="left")
    feat["blocking_pathway"] = feat.get("blocking_pathway", pd.Series(False, index=feat.index)).fillna(False)
    feat = ge.assign_selection_pathway(feat)

    feat.to_csv(out / "genesis_environment_features.csv", index=False)
    cand = feat[feat["exceptional_genesis_candidate"].astype(bool)].copy()
    keep = [c for c in ["sid", "storm_name", "basin", "season", "genesis_time", "lat", "lon",
                        "shear_mean_ms", "shear_min_ms", "low_shear_hours", "shear_climo_pct",
                        "shear_climo_n", "shear_vs_genesis_pct", "rh600_env", "sst_env", "vort850_env",
                        "div200_env", "genesis_rarity_pct", "genesis_status", "n_exceptional_axes",
                        "exceptional_families", "exceptional_combo_score", "selection_pathway"]
            if c in cand.columns]
    cand[keep].to_csv(out / "genesis_environment_candidates.csv", index=False)

    write_catarina_md(feat, out)
    write_pathway_md(feat, out)
    _log(f"DONE. {len(feat)} genesis events, {len(cand)} exceptional-genesis candidates. Wrote {out}/")


if __name__ == "__main__":
    main()
