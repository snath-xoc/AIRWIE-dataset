# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
"""Assemble the dynamics-pool 'complete case' set (offline, after the VM rainfall pass).

Applies the SAME physical-impact criterion as the original 32-storm selection -- Cat >= 3 (by pressure)
AND made_landfall AND >= 200 mm 72h land rainfall -- to the block/episode dynamics pool, and annotates
each qualifying storm with its dynamics signal. Category comes from the pool table (IBTrACS pressure),
landfall from the offline coastline test (dynpool_landfall.csv), and land rainfall from one or more
physical-impacts CSVs (the existing airwie_physical_impacts.csv for the already-processed storms, plus the
new VM output for the rest). A storm with no rainfall source yet is reported has_rain_data=False and is
NOT silently treated as < 200 mm.

This is a review artifact: it does not touch the diversity selector, iconicity ranking, or 5% budget.

Usage (after the VM rainfall job writes airwie_dynpool/airwie_physical_impacts.csv):
  python scripts/airwie_pool_complete_case.py \
      --results results/final/strict/airwie \
      --impacts results/final/strict/airwie/airwie_physical_impacts.csv,results/final/strict/airwie_dynpool/airwie_physical_impacts.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

RNA = dict(keep_default_na=False, na_values=["", "NaN", "nan", "NULL", "null", "#N/A"])


def _b(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"])


def _land_rain(impacts_csvs):
    """sid -> max 72h land rainfall (mm), taking the max across the supplied impact CSVs."""
    frames = []
    for p in impacts_csvs:
        p = p.strip()
        if not p or not Path(p).exists():
            continue
        d = pd.read_csv(p, **RNA)
        if {"sid", "max_72h_rain_land_mm"}.issubset(d.columns):
            frames.append(d[["sid", "max_72h_rain_land_mm"]])
    if not frames:
        return pd.DataFrame(columns=["sid", "land_rain_mm"])
    allr = pd.concat(frames, ignore_index=True)
    allr["land_rain_mm"] = pd.to_numeric(allr["max_72h_rain_land_mm"], errors="coerce")
    return allr.groupby("sid", as_index=False)["land_rain_mm"].max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--impacts", required=True, help="comma-separated physical-impacts CSV(s) to read land rain from")
    ap.add_argument("--pool", default=None, help="default <results>/dynamics_diversity_pool.csv")
    ap.add_argument("--landfall", default=None, help="default <results>/dynpool_landfall.csv")
    ap.add_argument("--rain-mm", type=float, default=200.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = Path(a.results)
    out = Path(a.out) if a.out else res

    pool = pd.read_csv(a.pool or res / "dynamics_diversity_pool.csv", **RNA)
    pool = pool[pd.to_numeric(pool["ss_cat_pressure"], errors="coerce") >= 3].copy()
    lf = pd.read_csv(a.landfall or res / "dynpool_landfall.csv", **RNA)[["sid", "made_landfall", "first_landfall_time"]]
    rain = _land_rain(a.impacts.split(","))

    keep = ["sid", "storm_name", "season", "basin", "ss_cat_pressure", "min_pressure_hpa",
            "dynamics_type", "blocking_detected", "episode_pass", "episode_status",
            "selected_strict", "selected_pathways"]
    m = pool[[c for c in keep if c in pool.columns]].merge(lf, on="sid", how="left").merge(rain, on="sid", how="left")
    m["has_rain_data"] = m["land_rain_mm"].notna()
    m["made_landfall_b"] = _b(m["made_landfall"])
    m["already_selected"] = _b(m.get("selected_strict", pd.Series("False", index=m.index))) | \
                            _b(m.get("selected_pathways", pd.Series("False", index=m.index)))

    qualifies = m["made_landfall_b"] & (m["land_rain_mm"].fillna(-1) >= a.rain_mm)   # Cat>=3 already guaranteed
    cc = m[qualifies].drop(columns=["made_landfall_b"]).sort_values(
        ["ss_cat_pressure", "dynamics_type", "land_rain_mm"], ascending=[False, True, False])
    cc.to_csv(out / "dynamics_complete_case.csv", index=False)

    pending = int((~m["has_rain_data"] & m["made_landfall_b"]).sum())
    summary = {
        "cat3_pool": int(len(m)),
        "with_rain_data": int(m["has_rain_data"].sum()),
        "pending_rain_data_landfalling": pending,
        "complete_case_qualifiers": int(len(cc)),
        "complete_case_new_not_selected": int((~cc["already_selected"]).sum()),
        "by_dynamics_type": cc["dynamics_type"].value_counts().to_dict(),
        "by_category_pressure": {str(k): int(v) for k, v in cc["ss_cat_pressure"].value_counts().sort_index().items()},
        "note": ("PARTIAL until rainfall exists for all landfalling Cat>=3 pool storms"
                 if pending else "complete"),
    }
    (out / "dynamics_complete_case_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("\nwrote:", out / "dynamics_complete_case.csv")


if __name__ == "__main__":
    main()
