# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
"""Assemble the dynamics diversity pool for scientific review (offline, no ERA5).

The revised run evaluates blocking for ALL storms and runs the episode classifier for all storms. This
script gathers the storms that carry an atmospheric-dynamics signal -- a detected block and/or a passing
episode -- and annotates each with category (from IBTrACS pressure), its dynamics type (block / ridge /
both), whether the strict motion gate flagged it, and the physical-impact profile WHERE that storm was
physically processed. It is a REVIEW artifact only: it does not modify the diversity-aware selection,
iconicity ranking or the 5% exclusion budget (left untouched per the milestone). It simply exposes the
block/episode population as a candidate diversity-bonus pool so the team can decide how to use it.

Impact metrics exist only for storms that were run through physical_impacts (airwie_physical_impacts.csv);
pool storms outside that set get has_impact_data=False and blank impact columns (they'd need an ERA5
impacts pass to fill). Never read a blank impact field as "no impact".

Usage:
  python scripts/airwie_dynamics_pool.py --results results/final/strict/airwie \
      --ibtracs ibtracs.ALL.list.v04r01.csv
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

RNA = dict(keep_default_na=False, na_values=["", "NaN", "nan", "NULL", "null", "#N/A"])
SS_PRES_HPA = [990, 980, 965, 945, 920]           # Cat1..5 upper bounds (repo convention)
IMPACT_FLAGS = ["extreme_rainfall", "persistent_rainfall", "extreme_wind_footprint",
                "extreme_coastal_water_level", "compound_physical_extremes"]


def _b(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"])


def cat_from_pressure(p):
    if pd.isna(p):
        return np.nan
    return int(sum(p < t for t in SS_PRES_HPA))


def ibtracs_pressure_names(path):
    ib = pd.read_csv(path, skiprows=[1], usecols=["SID", "NAME", "WMO_PRES", "USA_PRES"], dtype=str, **RNA)
    for c in ("WMO_PRES", "USA_PRES"):
        ib[c] = pd.to_numeric(ib[c], errors="coerce")
    ib["pres"] = ib[["WMO_PRES", "USA_PRES"]].min(axis=1)
    minp = ib.groupby("SID")["pres"].min().rename("min_pressure_hpa")
    nm = ib["NAME"].str.strip()
    nm = ib.assign(NAME=nm)[~nm.isin(["", "UNNAMED", "NOT_NAMED", "NONAME"])]
    names = nm.drop_duplicates("SID").set_index("SID")["NAME"].rename("storm_name")
    return pd.concat([minp, names], axis=1).reset_index().rename(columns={"SID": "sid"})


def dynamics_type(block, epi, ctype):
    if block and epi:
        return "block+episode"
    if block:
        return "block_only"
    if epi:
        return f"episode_{ctype}" if ctype in ("block", "ridge") else "episode_only"
    return "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="dir with airwie_candidates_blocking.csv + by_year_blocking/")
    ap.add_argument("--ibtracs", required=True, help="IBTrACS v04 list CSV (for pressure/category + names)")
    ap.add_argument("--impacts", default=None, help="physical-impacts CSV (default <results>/airwie_physical_impacts.csv)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = Path(a.results)
    out = Path(a.out) if a.out else res

    aug = pd.read_csv(res / "airwie_candidates_blocking.csv", **RNA)
    cache = pd.concat([pd.read_csv(f, **RNA) for f in glob.glob(str(res / "by_year_blocking" / "*.csv"))],
                      ignore_index=True).drop_duplicates(subset="sid", keep="last")
    cc = [c for c in ["sid", "episode_status", "episode_circulation_type",
                      "episode_block_sigma", "episode_ridge_max_sigma"] if c in cache.columns]
    df = aug.merge(cache[cc], on="sid", how="left", suffixes=("", "_cache"))

    bd = _b(df["blocking_detected"]); ep = _b(df["episode_pass"]); mp = _b(df["motion_pass"])
    pool = df[bd | ep].copy()
    pbd, pep = _b(pool["blocking_detected"]), _b(pool["episode_pass"])
    ctype = pool.get("episode_circulation_type", pd.Series("", index=pool.index)).fillna("")
    pool["dynamics_type"] = [dynamics_type(b, e, c) for b, e, c in zip(pbd, pep, ctype)]

    pn = ibtracs_pressure_names(a.ibtracs)
    pool = pool.merge(pn, on="sid", how="left")
    pool["ss_cat_pressure"] = pool["min_pressure_hpa"].map(cat_from_pressure)

    impath = Path(a.impacts) if a.impacts else res / "airwie_physical_impacts.csv"
    if impath.exists():
        pi = pd.read_csv(impath, **RNA)
        ikeep = ["sid"] + [c for c in (IMPACT_FLAGS + ["land_in_footprint", "max_72h_rain_land_mm",
                 "max_10m_wind_land_ms", "max_coastal_residual_m"]) if c in pi.columns]
        pool = pool.merge(pi[ikeep].drop_duplicates("sid"), on="sid", how="left")
        pool["has_impact_data"] = pool["sid"].isin(set(pi["sid"]))
    else:
        pool["has_impact_data"] = False

    # selection status under the existing (unchanged) selectors
    pool["selected_strict"] = (pool.get("status", "") == "candidate")
    pool["selected_pathways"] = _b(pool.get("pw_selected_global", pd.Series("False", index=pool.index))) | \
                                _b(pool.get("pw_selected_stratified", pd.Series("False", index=pool.index)))

    front = ["sid", "storm_name", "season", "basin", "min_pressure_hpa", "ss_cat_pressure",
             "dynamics_type", "blocking_detected", "episode_pass", "episode_status",
             "episode_circulation_type", "episode_block_sigma", "episode_ridge_max_sigma",
             "motion_pass", "has_impact_data"] + IMPACT_FLAGS + \
            ["land_in_footprint", "max_72h_rain_land_mm", "selected_strict", "selected_pathways"]
    front = [c for c in front if c in pool.columns]
    pool = pool[front + [c for c in pool.columns if c not in front]]
    pool = pool.sort_values(["ss_cat_pressure", "dynamics_type", "season"], ascending=[False, True, True])
    pool.to_csv(out / "dynamics_diversity_pool.csv", index=False)

    poolbd, poolep = _b(pool["blocking_detected"]), _b(pool["episode_pass"])
    cat3 = pool["ss_cat_pressure"] >= 3
    compound = _b(pool["compound_physical_extremes"]) if "compound_physical_extremes" in pool else pd.Series(False, index=pool.index)
    summary = {
        "pool_size": int(len(pool)),
        "with_block": int(poolbd.sum()),
        "with_episode": int(poolep.sum()),
        "block_and_episode": int((poolbd & poolep).sum()),
        "by_dynamics_type": pool["dynamics_type"].value_counts().to_dict(),
        "cat_ge3": int(cat3.sum()),
        "by_category_pressure": {str(k): int(v) for k, v in pool["ss_cat_pressure"].value_counts(dropna=False).sort_index().items()},
        "has_impact_data": int(pool["has_impact_data"].sum()),
        "need_era5_impacts": int((~pool["has_impact_data"]).sum()),
        "compound_physical_extremes_true": int(compound.sum()),
        "already_selected_strict": int(pool["selected_strict"].sum()),
        "already_selected_pathways": int(pool["selected_pathways"].sum()),
        "not_yet_selected_anywhere": int((~pool["selected_strict"] & ~pool["selected_pathways"]).sum()),
    }
    (out / "dynamics_diversity_pool_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("\nwrote:", out / "dynamics_diversity_pool.csv", "and _summary.json")


if __name__ == "__main__":
    main()
