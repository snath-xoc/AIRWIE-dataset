# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
AIRWIE diversity layer: describe the episode-qualified candidates with landfall / coastal, landward-
deflection and intensity-evolution diagnostics, assign physical categories, and make a DIVERSITY-aware
selection under the unchanged 5% exclusion budget -- retaining the original global top-iconicity
selection as a baseline for comparison.

This changes NO physical eligibility criterion and reads NO ERA5: it works from the episode classifier's
output (airwie_candidates.csv, episode_pass == True), the IBTrACS track in the reference snapshot, and an
actual coastline (airwie.coastline / global_land_mask). Harvey and Sandy are reported, never forced.

  python scripts/airwie_diversity_select.py --candidates results/airwie/airwie_candidates.csv \
      --reference results/airwie/reference_snapshot.csv --out results/airwie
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
from airwie import config as cfgmod
from airwie import diversity as dv
from airwie import landfall as lf
from airwie.catalogue import EventRecord, save_catalogue
from airwie.coastline import CoastlineIndex
from airwie.tc_motion import translation_velocity

TARGET = {"2017228N14314": "Harvey", "2012296N14283": "Sandy",
          "2001157N28265": "Allison", "2008245N17323": "Ike"}


def _log(m):
    print(f"[airwie-div] {m}", flush=True)


def _b(v):
    return v is True or str(v).strip().lower() in ("true", "1", "1.0")


def describe(cand_ep, ref, coast, icfg):
    """Add the landfall/coastal/landward/intensity descriptors + categories to the episode candidates."""
    recs = []
    for _, c in cand_ep.iterrows():
        sid = c["sid"]
        g = ref[ref["sid"] == sid]
        if len(g) < 3:
            recs.append(dict(sid=sid)); continue
        g6, _ = ap.storm_motion(g, icfg)
        mv = translation_velocity(g6)
        g6 = g6.assign(trans_speed_kmh=mv["trans_speed_kmh"].to_numpy(),
                       trans_bearing=mv["trans_bearing"].to_numpy())
        es, ee = c.get("episode_interaction_start"), c.get("episode_interaction_end")
        cl = lf.coastal_landfall(g6, coast, es, ee, g6["stall_episode"].to_numpy(),
                                 icfg["stall_speed_kmh"], icfg["stall_min_hours"])
        lw = lf.landward_deflection(g6, coast, es, ee, icfg["stall_speed_kmh"])
        it = lf.intensity_descriptors(g6, es, ee, cl["first_landfall_time"])
        labels, setting, has_stall, has_defl = lf.physical_categories(
            g6, es, ee, g6["stall_episode"].to_numpy(), g6["deflection_episode"].to_numpy(),
            cl["coastal_setting"], it)
        cl.pop("_dist", None)
        recs.append(dict(sid=sid, setting=setting, categories=";".join(labels),
                         has_stall_in_episode=has_stall, has_deflection_in_episode=has_defl, **cl, **lw, **it))
    return pd.DataFrame(recs)


def write_catalogue(selected, path, which):
    recs = []
    for _, e in selected.iterrows():
        recs.append(EventRecord(
            event_id=str(e["sid"]), storm_name=str(e["sid"]), year=int(e["season"]), event_type="",
            storm_start=str(e["genesis"]), storm_end=str(e["lysis"]),
            interaction_start=(str(e.get("episode_interaction_start")) if pd.notna(e.get("episode_interaction_start")) else str(e["genesis"])),
            interaction_end=(str(e.get("episode_interaction_end")) if pd.notna(e.get("episode_interaction_end")) else str(e["lysis"])),
            selection_reason=f"{which}; categories:{e.get('categories')}",
            physical_features=dict(
                basin=e["basin"], setting=e.get("setting"), categories=e.get("categories"),
                iconicity=_f(e.get("iconicity")), made_landfall=bool(_b(e.get("made_landfall"))),
                episode_vs_landfall=e.get("episode_vs_landfall"),
                min_dist_coast_km=_f(e.get("min_dist_coast_km")),
                slow_within_200km_hours=_f(e.get("slow_within_200km_hours")),
                sustained_stall_after_landfall=bool(_b(e.get("sustained_stall_after_landfall"))),
                landward_deflection=bool(_b(e.get("landward_deflection"))),
                peak_wind_kt=_f(e.get("peak_wind_kt")),
                intensity_change_during_episode_kt=_f(e.get("intensity_change_during_episode_kt")),
                maintained_ts_after_landfall=bool(_b(e.get("maintained_ts_after_landfall")))),
            reference_sources=["IBTrACS", "ERA5 (steering)", "ERA5 (Z500 blocking/ridge)", "coastline (global_land_mask)"],
            curation_status="provisionally_selected").validate())
    save_catalogue(recs, path)
    return recs


def _f(x):
    return None if x is None or (isinstance(x, float) and pd.isna(x)) or (pd.isna(x) if np.isscalar(x) else False) else float(x)


def main(argv=None):
    pa = argparse.ArgumentParser(description="AIRWIE diversity-aware selection over episode candidates")
    pa.add_argument("--candidates", required=True)
    pa.add_argument("--reference", required=True)
    pa.add_argument("--out", default="results/airwie")
    pa.add_argument("--config", default=None)
    pa.add_argument("--buffer-days", type=int, default=None)
    pa.add_argument("--period-start", default=None)
    pa.add_argument("--period-end", default=None)
    pa.add_argument("--aifs-index", default=None)
    pa.add_argument("--coast-resolution", type=float, default=0.1)
    a = pa.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    if not CoastlineIndex.available():
        _log("MISSING DEPENDENCY: global_land_mask is not installed, so an actual coastline cannot be "
             "built. Install it with `pip install global-land-mask` and re-run. Nothing was written.")
        raise SystemExit(2)

    conf = cfgmod.load_config(a.config)
    icfg = cfgmod.interaction_cfg_from(conf)
    buffer_days = a.buffer_days if a.buffer_days is not None else int(conf.get("exclusion", {}).get("buffer_days", 5))
    limit = float(conf.get("exclusion", {}).get("max_fraction_removed", 0.05))

    cand = pd.read_csv(a.candidates, keep_default_na=False, na_values=["", "NaN", "nan", "NULL", "null", "#N/A"],
                       parse_dates=["genesis", "lysis"])
    ref = ap.load_reference(a.reference)
    ep = cand[cand["episode_pass"].map(_b)].copy()
    _log(f"{len(ep)} episode-qualified candidates (the eligible population)")

    _log(f"building actual coastline at {a.coast_resolution} deg")
    coast = CoastlineIndex.build(resolution_deg=a.coast_resolution, cache=out / "coastline_points.npz")

    desc = describe(ep, ref, coast, icfg)
    ep = ep.merge(desc, on="sid", how="left")
    ep = ap.add_iconicity(ep)                                 # the existing iconicity, for ranking
    _atomic(ep, out / "airwie_candidates_diversity.csv")

    ps = pd.Timestamp(a.period_start) if a.period_start else pd.Timestamp(f"{int(ep['season'].min())}-01-01")
    pe = pd.Timestamp(a.period_end) if a.period_end else pd.Timestamp(f"{int(ep['season'].max())}-12-31")

    g = dv.select_global_baseline(ep, buffer_days, ps, pe, limit=limit)
    d = dv.select_diversity_stratified(ep, buffer_days, ps, pe, limit=limit)
    ep = ep.merge(g[["sid", "selected_global"]], on="sid").merge(
        d[["sid", "selected_diversity", "div_group", "div_type"]], on="sid")
    _atomic(ep, out / "airwie_candidates_diversity.csv")

    sel_div = ep[ep["selected_diversity"]].copy()
    sel_glob = ep[ep["selected_global"]].copy()
    write_catalogue(sel_div, out / "airwie_catalogue_diversity.json", "diversity-stratified")
    write_catalogue(sel_glob, out / "airwie_catalogue_global_baseline.json", "global-top-iconicity")

    # exclusion + budget for the diversity selection (same methodology / budget)
    merged, excl_ts = ap.exclusion_from_events(sel_div, buffer_days, ps, pe)
    _atomic(merged.rename(columns={"win_start": "exclusion_start", "win_end": "exclusion_end"}),
            out / "exclusion_dates_diversity.csv")
    _atomic(pd.DataFrame({"timestamp": excl_ts}), out / "excluded_timestamps_diversity.csv")
    aifs_index = pd.read_csv(a.aifs_index)["timestamp"] if a.aifs_index else None
    bud = ap.budget(excl_ts, ps, pe, aifs_sample_index=aifs_index, limit=limit)
    bud.update(selection="diversity_stratified", n_episode_candidates=len(ep),
               n_selected_diversity=len(sel_div), n_selected_global=len(sel_glob),
               aifs_constraint_verified=(bud.get("aifs_within_limit") is True),
               aifs_note=("AIFS fraction computed and within limit." if bud.get("aifs_within_limit") is True
                          else "AIFS 5% constraint NOT verified: provisional 6-hourly fraction only."))
    (out / "budget_summary_diversity.json").write_text(json.dumps(bud, indent=2, default=str))

    _reports(ep, sel_div, sel_glob, out, limit)
    _log(f"DONE. {len(ep)} candidates -> diversity {len(sel_div)} / global {len(sel_glob)} selected. Wrote {out}/")


def _reports(ep, sel_div, sel_glob, out, limit):
    dist = dv.group_distribution(ep, selected_col="selected_diversity")
    cat_counts = {}
    for cats in ep["categories"].fillna(""):
        for c in str(cats).split(";"):
            if c:
                cat_counts[c] = cat_counts.get(c, 0) + 1
    (out / "category_distribution.json").write_text(json.dumps(
        dict(by_category=cat_counts, by_group=dist, n_candidates=len(ep)), indent=2, default=str))

    div_sids, glob_sids = set(sel_div["sid"]), set(sel_glob["sid"])
    targets = []
    for sid, name in TARGET.items():
        r = ep[ep["sid"] == sid]
        if len(r):
            r = r.iloc[0]
            targets.append(dict(storm=name, sid=sid, basin=r["basin"], categories=r.get("categories"),
                                setting=r.get("setting"), made_landfall=bool(_b(r.get("made_landfall"))),
                                episode_vs_landfall=r.get("episode_vs_landfall"),
                                landward_deflection=bool(_b(r.get("landward_deflection"))),
                                selected_diversity=sid in div_sids, selected_global=sid in glob_sids))
    comp = dict(n_candidates=len(ep), n_selected_diversity=len(div_sids), n_selected_global=len(glob_sids),
                in_both=len(div_sids & glob_sids), diversity_only=sorted(div_sids - glob_sids),
                global_only=sorted(glob_sids - div_sids),
                diversity_by_basin=sel_div.groupby("basin").size().to_dict() if len(sel_div) else {},
                global_by_basin=sel_glob.groupby("basin").size().to_dict() if len(sel_glob) else {},
                diversity_by_category=_catcount(sel_div), global_by_category=_catcount(sel_glob),
                target_storms=targets)
    (out / "diversity_comparison.json").write_text(json.dumps(comp, indent=2, default=str))
    L = [f"# Diversity-aware vs global-top-iconicity selection ({limit:.0%} budget, unchanged)\n",
         ("Same episode-qualified candidates and same exclusion budget; only the SELECTION rule differs. "
          "Stratified = round-robin across (motion type x coastal/oceanic setting x basin) groups.\n"),
         (f"- candidates: {comp['n_candidates']}; selected — diversity {comp['n_selected_diversity']}, "
          f"global {comp['n_selected_global']}; in both {comp['in_both']}"),
         f"- diversity selected by basin: {comp['diversity_by_basin']}",
         f"- global selected by basin: {comp['global_by_basin']}",
         f"- diversity selected by category: {comp['diversity_by_category']}",
         f"- global selected by category: {comp['global_by_category']}\n",
         "## Harvey / Sandy / Allison / Ike (reported, never forced)",
         "| storm | basin | categories | setting | landfall | episode vs landfall | landward | sel. diversity | sel. global |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s in targets:
        L.append(f"| {s['storm']} | {s['basin']} | {s['categories']} | {s['setting']} | {s['made_landfall']} | "
                 f"{s['episode_vs_landfall']} | {s['landward_deflection']} | {s['selected_diversity']} | {s['selected_global']} |")
    (out / "diversity_comparison.md").write_text("\n".join(L) + "\n")


def _catcount(df):
    c = {}
    for cats in df.get("categories", pd.Series([], dtype=str)).fillna(""):
        for x in str(cats).split(";"):
            if x:
                c[x] = c.get(x, 0) + 1
    return c


def _atomic(df, path):
    tmp = str(path) + ".tmp"; df.to_csv(tmp, index=False); Path(tmp).replace(path)


if __name__ == "__main__":
    main()
