# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
"""Budget-capped impact selection over the dynamics-pool complete case, consistent with the original
`impact_major_landfall` method, with GATED surge.

Method (matches the original axis-seed + compound-score greedy fill):
  1. Candidates = the complete-case gate already applied upstream (Cat >= 3 by pressure AND made_landfall
     AND >= 200 mm 72h land rain) -- i.e. dynamics_complete_case.csv.
  2. Compound impact score = coverage-aware mean of the continuous percentile labels
     (extreme_rainfall, persistent_rainfall, extreme_wind_footprint, coastal surge). Surge is GATED:
     it contributes to the compound ONLY when its percentile >= --surge-gate; below that it is excluded
     (NaN, coverage-aware) -- never zeroed, so an ungauged/mild-surge storm is not penalised.
  3. Axis-seed: for each impact axis (landrain, rain_72h, rain_120h, wind_max, wind_foot, coastal) seed
     the top --seed-n storms so every impact type is represented. The coastal axis is likewise gated:
     only storms with an EXTREME observed surge (percentile >= --surge-gate) can seed it. This is what
     admits the surge-driven storms (Sandy, Harvey, Ivan, Florence ...) ahead of the compound fill.
  4. Greedy fill: order = seeds first (by compound desc) then the rest (by compound desc); add each storm
     whose exclusion window (full lifetime +/- buffer_days, 6-hourly) keeps the union <= 5% of the period
     timestamps. Budget accounting validated against the original set (3066 timestamps).

Surge missing (no gauge) is never treated as zero (milestone rule). Pure pandas; offline.

Usage:
  python scripts/airwie_pool_select.py --results results/final/strict/airwie \
      --impacts results/final/strict/airwie/airwie_physical_impacts.csv[,.../airwie_dynpool/airwie_physical_impacts.csv]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RNA = dict(keep_default_na=False, na_values=["", "NaN", "nan", "NULL", "null", "#N/A"])
LABELS = ["extreme_rainfall", "persistent_rainfall", "extreme_wind_footprint", "extreme_coastal_water_level"]
AXES = {"landrain": "max_72h_rain_land_mm", "rain_72h": "max_72h_rain_mm", "rain_120h": "max_120h_rain_mm",
        "wind_max": "max_10m_wind_ms", "wind_foot": "max_land_area_gt33_ms_km2", "coastal": "max_coastal_residual_m"}


def _impacts(paths):
    frames = [pd.read_csv(p.strip(), **RNA) for p in paths if Path(p.strip()).exists()]
    allc = pd.concat(frames, ignore_index=True)
    num = LABELS + list(AXES.values())
    for c in num:
        if c in allc.columns:
            allc[c] = pd.to_numeric(allc[c], errors="coerce")
    # one row per storm: take the max over sources (a storm reprocessed with coastal keeps the richer row)
    return allc.sort_values(num, na_position="first").drop_duplicates("sid", keep="last")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--impacts", required=True, help="comma-separated physical-impacts CSV(s)")
    ap.add_argument("--candidates", default=None, help="complete-case CSV (default <results>/dynamics_complete_case.csv)")
    ap.add_argument("--reference-candidates", default=None,
                    help="CSV with genesis/lysis per sid (default <results>/airwie_candidates.csv)")
    ap.add_argument("--surge-gate", type=float, default=0.75, help="surge percentile gate (default 0.75)")
    ap.add_argument("--seed-n", type=int, default=5, help="top-N seeds per axis (default 5)")
    ap.add_argument("--limit", type=float, default=0.05)
    ap.add_argument("--buffer-days", type=int, default=5)
    ap.add_argument("--period", nargs=2, default=["1980-01-01", "2021-12-31"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = Path(a.results)
    out = Path(a.out) if a.out else res

    grid = pd.date_range(a.period[0], a.period[1] + " 18:00", freq="6h")
    total = len(grid)
    cap = int(np.floor(a.limit * total))

    cc = pd.read_csv(a.candidates or res / "dynamics_complete_case.csv", **RNA)
    cand = pd.read_csv(a.reference_candidates or res / "airwie_candidates.csv",
                       parse_dates=["genesis", "lysis"], **RNA)
    gl = cand.drop_duplicates("sid").set_index("sid")[["genesis", "lysis"]]
    imp = _impacts(a.impacts.split(","))

    cols = [c for c in (LABELS + list(AXES.values())) if c in imp.columns]
    d = cc.merge(imp[["sid"] + cols], on="sid", how="left")

    # gated compound
    gated = d["extreme_coastal_water_level"].where(d["extreme_coastal_water_level"] >= a.surge_gate, np.nan) \
        if "extreme_coastal_water_level" in d else pd.Series(np.nan, index=d.index)
    stack = np.vstack([d.get(c, pd.Series(np.nan, index=d.index)) for c in LABELS[:3]] + [gated])
    with np.errstate(invalid="ignore"):
        d["compound"] = np.nanmean(np.where(np.isfinite(stack), stack, np.nan), axis=0)

    seeds = {s: [] for s in d["sid"]}
    for name, col in AXES.items():
        if col not in d:
            continue
        sub = d.dropna(subset=[col])
        if name == "coastal" and "extreme_coastal_water_level" in d:
            sub = sub[sub["extreme_coastal_water_level"] >= a.surge_gate]
        for s in sub.sort_values(col, ascending=False).head(a.seed_n)["sid"]:
            seeds[s].append(name)
    d["entered_on_axes"] = d["sid"].map(lambda s: ";".join(seeds[s]))
    d["is_seed"] = d["entered_on_axes"] != ""

    def ts(sid):
        if sid not in gl.index:
            return set()
        g = gl.loc[sid]
        return set(grid[(grid >= g["genesis"] - pd.Timedelta(days=a.buffer_days)) &
                        (grid <= g["lysis"] + pd.Timedelta(days=a.buffer_days))])

    d = d.sort_values(["is_seed", "compound"], ascending=[False, False]).reset_index(drop=True)
    u, picked = set(), []
    for _, r in d.iterrows():
        add = ts(r["sid"])
        if len(u | add) <= cap:
            u |= add
            picked.append(r["sid"])
    d["selected"] = d["sid"].isin(picked)
    keep = [c for c in ["sid", "storm_name", "season", "basin", "ss_cat_pressure", "dynamics_type",
                        "blocking_detected", "episode_pass", "compound", "entered_on_axes", "is_seed",
                        "selected", "already_selected"] if c in d.columns]
    d[keep + [c for c in d.columns if c not in keep]].to_csv(out / "dynamics_pool_selection.csv", index=False)

    sel = d[d["selected"]]
    summary = {
        "n_candidates": int(len(d)), "n_selected": int(len(sel)),
        "timestamp_fraction": round(len(u) / total, 5), "cap_timestamps": cap, "used_timestamps": len(u),
        "surge_gate": a.surge_gate, "seed_n": a.seed_n,
        "coastal_seeded": d.loc[d["entered_on_axes"].str.contains("coastal"), "storm_name"].tolist()
        if "storm_name" in d else [],
        "selected_by_dynamics_type": sel["dynamics_type"].value_counts().to_dict() if "dynamics_type" in sel else {},
        "selected_new_not_prev": int((~sel.get("already_selected", pd.Series(False, index=sel.index))
                                      .astype(str).str.lower().isin(["true", "1", "1.0"])).sum()),
    }
    (out / "dynamics_pool_selection_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("\nwrote:", out / "dynamics_pool_selection.csv")


if __name__ == "__main__":
    main()
