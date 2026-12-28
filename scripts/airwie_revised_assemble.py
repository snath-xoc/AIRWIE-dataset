# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
"""Offline assembler for the revised historical-event-selection review (no ERA5).

Reads the blocking-enrichment outputs already on disk and rolls them up for scientific review:

  * recovers the per-storm blocking-for-all fields (blocking_evaluated / blocking_detected /
    basin_episode_*) from the by_year_blocking/ cache and joins them back onto airwie_candidates.csv,
    which may have dropped them if written by a pipeline predating the CANDIDATE_COLUMNS fix;
  * writes blocking_without_motion.csv -- storms with an ERA5 block detected whose motion the STRICT
    classifier did NOT flag as unusual (blocking_detected & not motion_pass). These are exactly the
    cases the revision is meant to surface;
  * writes revised_selection_funnel.json -- population counts for the revised funnel.

Pure pandas; safe to run anywhere the result files live (e.g. on the device, over the downloaded
results/final/strict/airwie folder). Never treats a missing blocking field as "no blocking": a storm
is only counted as "no block" when blocking_evaluated is True and blocking_detected is False.

Usage:
  python scripts/airwie_revised_assemble.py --results results/final/strict/airwie
"""
import argparse
import glob
import json
from pathlib import Path

import pandas as pd

RNA = dict(keep_default_na=False, na_values=["", "NaN", "nan", "NULL", "null", "#N/A"])
RECOVER = ["blocking_evaluated", "blocking_detected",
           "basin_episode_stall_min_hours", "basin_episode_deflection_deg"]


def _b(s):
    """Robust truthy coercion for CSV-roundtripped booleans."""
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"])


def load_cache(cache_dir):
    files = sorted(glob.glob(str(Path(cache_dir) / "*.csv")))
    if not files:
        raise SystemExit(f"no per-year cache CSVs found in {cache_dir}")
    df = pd.concat([pd.read_csv(f, **RNA) for f in files], ignore_index=True)
    if "sid" not in df.columns:
        raise SystemExit(f"cache in {cache_dir} has no 'sid' column")
    return df.drop_duplicates("sid", keep="last")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="dir holding airwie_candidates.csv + by_year_blocking/")
    ap.add_argument("--cache", default=None, help="per-year blocking cache dir (default <results>/by_year_blocking)")
    ap.add_argument("--out", default=None, help="output dir (default = --results)")
    a = ap.parse_args()

    res = Path(a.results)
    out = Path(a.out) if a.out else res
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(a.cache) if a.cache else res / "by_year_blocking"

    cand = pd.read_csv(res / "airwie_candidates.csv", **RNA)
    cache = load_cache(cache_dir)

    present = [c for c in RECOVER if c in cache.columns]
    merged = cand.drop(columns=[c for c in present if c in cand.columns]).merge(
        cache[["sid"] + present], on="sid", how="left")
    merged.to_csv(out / "airwie_candidates_blocking.csv", index=False)

    be = _b(merged["blocking_evaluated"]) if "blocking_evaluated" in merged else pd.Series(False, index=merged.index)
    bd = _b(merged["blocking_detected"]) if "blocking_detected" in merged else pd.Series(False, index=merged.index)
    mp = _b(merged["motion_pass"]) if "motion_pass" in merged else pd.Series(False, index=merged.index)
    ep = _b(merged["episode_pass"]) if "episode_pass" in merged else pd.Series(False, index=merged.index)

    # the revision's target population: a block was detected, but strict motion did NOT flag it unusual
    mask = bd & (~mp)
    keep = [c for c in ["sid", "season", "basin", "motion_pass", "motion_type", "stall_hours",
                        "sustained_deflection_deg", "basin_episode_stall_min_hours",
                        "basin_episode_deflection_deg", "episode_pass", "episode_status",
                        "blocking_evaluated", "blocking_detected", "peak_wind_kt",
                        "status", "selection_reason"] if c in merged.columns]
    bwm = merged.loc[mask, keep].copy()

    pit = res / "airwie_physical_impacts.csv"
    if pit.exists():
        pi = pd.read_csv(pit, **RNA)
        if {"sid", "storm_name"}.issubset(pi.columns):
            bwm = bwm.merge(pi[["sid", "storm_name"]].drop_duplicates("sid"), on="sid", how="left")
    sort_cols = [c for c in ["basin", "season", "sid"] if c in bwm.columns]
    bwm = bwm.sort_values(sort_cols) if sort_cols else bwm
    bwm.to_csv(out / "blocking_without_motion.csv", index=False)

    funnel = {
        "n_storms": int(len(merged)),
        "blocking_evaluated_true": int(be.sum()),
        "blocking_evaluated_false": int((~be).sum()),
        "blocking_detected_true": int(bd.sum()),
        "blocking_detected_none": int((be & ~bd).sum()),
        "strict_unusual_motion": int(mp.sum()),
        "strict_candidates": int((merged["status"] == "candidate").sum()) if "status" in merged else None,
        "episode_pass": int(ep.sum()),
        "blocking_detected_without_strict_motion": int(mask.sum()),
        "blocking_detected_without_strict_motion_and_episode_pass": int((mask & ep).sum()),
        "by_basin_blocking_without_motion": {
            str(b): int(((mask) & (merged["basin"] == b)).sum())
            for b in sorted(merged["basin"].dropna().unique())
        } if "basin" in merged else {},
    }
    (out / "revised_selection_funnel.json").write_text(json.dumps(funnel, indent=2))

    print(json.dumps(funnel, indent=2))
    print("\nwrote:")
    for f in ("airwie_candidates_blocking.csv", "blocking_without_motion.csv", "revised_selection_funnel.json"):
        print("  ", out / f)


if __name__ == "__main__":
    main()
