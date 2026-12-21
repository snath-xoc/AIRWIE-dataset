# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
AIRWIE v0.1 dataset generation. From the TC steering-reference snapshot, produce candidate events,
accepted events, exclusion windows and the budget summary. Per-year resumable: finished years are
cached and only new/changed years are recomputed when the reference snapshot grows.

  python scripts/airwie_pipeline.py --reference results/airwie/reference_snapshot.csv --out results/airwie

Outputs in <out>/: airwie_candidates.csv, airwie_events.csv, exclusion_dates.csv,
excluded_timestamps.csv, budget_summary.json, README.md  (+ by_year/ cache, airwie_catalogue.json).

Does NOT touch the live reference generator. Blocking confirmation (ERA5) is a later enrichment; v0.1
events rest on unusual motion + a persistent anomalous steering environment. Thresholds come from the
config and are not tuned to any storm.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from airwie import airwie_pipeline as ap
from airwie import config as cfgmod

SCHEMA = "v0.4"            # bump invalidates the by_year cache when the record schema changes
# v0.3: North-Atlantic basin fix (recomputes NA storms' steering) + interaction/block interval columns.
# v0.4: added the episode-based classifier placeholder columns (episode_*).


def _atomic(df_or_text, path):
    tmp = str(path) + ".tmp"
    if isinstance(df_or_text, str):
        Path(tmp).write_text(df_or_text)
    else:
        df_or_text.to_csv(tmp, index=False)
    Path(tmp).replace(path)


def _load_manifest(parts):
    p = parts / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {"years": {}}


def _save_manifest(parts, m):
    tmp = parts / "manifest.json.tmp"
    tmp.write_text(json.dumps(m, indent=2))
    tmp.replace(parts / "manifest.json")


def process_years(ref_df, years, icfg, parts, n_boot):
    manifest = _load_manifest(parts)
    per_year_counts = ref_df.groupby("season").size().to_dict()
    for y in years:
        key = str(y); n_ref = int(per_year_counts.get(y, 0))
        cached = manifest["years"].get(key)
        if (cached and cached.get("n_ref_rows") == n_ref and cached.get("schema") == SCHEMA
                and (parts / f"{y}.csv").exists()):
            continue                                          # unchanged year -> reuse cache
        df = ap.assess_year(ref_df, y, icfg, n_boot=n_boot)
        _atomic(df, parts / f"{y}.csv")
        n_motion = int((df["motion_pass"] == True).sum())
        n_pending = int((df["status"] == ap.ST_PENDING).sum())
        manifest["years"][key] = dict(n_ref_rows=n_ref, schema=SCHEMA, n_motion=n_motion, n_steering=n_pending)
        _save_manifest(parts, manifest)
        print(f"[airwie] {y}: {n_motion} unusual-motion / {n_pending} +anomalous-steering "
              f"(of {ref_df[ref_df.season == y]['sid'].nunique()} storms)", flush=True)
    # keep_default_na=False so the North-Atlantic basin code "NA" is not re-coerced to NaN on readback
    frames = [pd.read_csv(parts / f"{y}.csv", parse_dates=["genesis", "lysis"],
                          keep_default_na=False, na_values=["", "NaN", "nan", "NULL", "null", "#N/A"])
              for y in years if (parts / f"{y}.csv").exists()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main(argv=None):
    pa = argparse.ArgumentParser(description="AIRWIE v0.1 dataset generation")
    pa.add_argument("--reference", required=True, help="completed-years reference snapshot CSV")
    pa.add_argument("--out", default="results/airwie")
    pa.add_argument("--config", default=None)
    pa.add_argument("--buffer-days", type=int, default=None)
    pa.add_argument("--period-start", default=None, help="budget period start (default: first snapshot year)")
    pa.add_argument("--period-end", default=None, help="budget period end (default: last snapshot year)")
    pa.add_argument("--aifs-index", default=None, help="CSV of AIFS training-sample timestamps (optional)")
    pa.add_argument("--drop-last-year", action="store_true", help="treat the max snapshot year as partial")
    pa.add_argument("--n-boot", type=int, default=0)
    a = pa.parse_args(argv)

    conf = cfgmod.load_config(a.config)
    icfg = cfgmod.interaction_cfg_from(conf)
    buffer_days = a.buffer_days if a.buffer_days is not None else int(conf.get("exclusion", {}).get("buffer_days", 5))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    parts = out / "by_year"; parts.mkdir(exist_ok=True)

    ref = ap.load_reference(a.reference)
    years = ap.completed_years(ref, drop_last=a.drop_last_year)
    print(f"[airwie] reference snapshot: {len(ref)} rows, years {years[0]}-{years[-1]} "
          f"({len(years)} years), {ref['sid'].nunique()} storms", flush=True)

    assessed = process_years(ref, years, icfg, parts, a.n_boot)

    ps = pd.Timestamp(a.period_start) if a.period_start else pd.Timestamp(f"{years[0]}-01-01")
    pe = pd.Timestamp(a.period_end) if a.period_end else pd.Timestamp(f"{years[-1]}-12-31")
    limit = float(conf.get("exclusion", {}).get("max_fraction_removed", 0.05))
    aifs_index = pd.read_csv(a.aifs_index)["timestamp"] if a.aifs_index else None

    res = ap.finalize_outputs(assessed, out, buffer_days, ps, pe, limit=limit,
                              aifs_index=aifs_index, years=years)
    funnel, bud, selected, stage = res["funnel"], res["budget"], res["selected"], res["stage"]
    _write_readme(out, years, assessed, funnel, selected, bud, buffer_days, stage)
    print(f"[airwie] funnel: {funnel['n_storms']} storms -> {funnel['unusual_motion']} unusual-motion "
          f"-> {funnel['anomalous_steering']} +anomalous-steering "
          f"-> block: {funnel['persistent_block']} -> interaction: {funnel['contemporaneous_interaction']}. "
          f"{len(selected)} selected under {limit:.0%} ({stage}). Wrote {out}/", flush=True)


def _write_readme(out, years, assessed, funnel, selected, bud, buffer_days, stage):
    applied = stage == "blocking_applied"
    blk = "applied" if applied else "**pending** (run `scripts/airwie_blocking_enrichment.py` on a GCS-reachable VM)"
    block_line = (f"{funnel['persistent_block']}" if funnel["persistent_block"] is not None else "pending")
    inter_line = (f"{funnel['contemporaneous_interaction']}" if funnel["contemporaneous_interaction"] is not None else "pending")
    md = f"""# AIRWIE candidate dataset ({'blocking applied — provisionally selected' if applied else 'STAGE 1 — pre-blocking'})

**Years {years[0]}–{years[-1]} ({len(years)} complete years), partial reference.** The steering reference
is still being generated; this updates incrementally as more years finish. Blocking confirmation: {blk}.

## Selection funnel (instruction 5)
Storms surviving each physical criterion, in sequence:

| stage | criterion | storms |
|---|---|---|
| 0 | all storms assessed | {funnel['n_storms']} |
| 1 | **unusual motion** (sustained stall or sustained deflection, `tc_motion`) | {funnel['unusual_motion']} |
| 2 | **+ anomalous steering** vs other TCs here/now (`tc_conditioned`) | {funnel['anomalous_steering']} |
| 3 | **+ persistent block/ridge** near the storm (`blocking_tracker`, ERA5) | {block_line} |
| 4 | **+ contemporaneous interaction** (block, anomaly, motion overlap in time) | {inter_line} |
| — | selected under {bud['limit']:.0%} budget (iconicity-ranked cut) | {len(selected)} |

`insufficient_data` (steering could not be computed from the reference): {funnel['steering_insufficient_data']}
storms — kept visible, never silently rejected.

## Why the dataset is far smaller than the candidate pool
Unusual motion alone is common. Each criterion removes storms that cannot be a blocking-driven iconic
event; the final budget cut ranks what remains by physical iconicity (rank-percentile sum of stall hours,
sustained deflection, steering-anomaly magnitude) and keeps only enough that the union of
±{buffer_days}-day exclusion windows stays within the {bud['limit']:.0%} ceiling. Selected set excludes
**{bud['provisional_timestamp_fraction']:.2%}** of 6-hourly timestamps (all-selectable would be
**{bud['all_selectable_timestamp_fraction']}**).

## Corrections applied in this build
- **Basin fix**: the reference loader no longer lets pandas read the North-Atlantic code `NA` as missing,
  so Atlantic storms keep their basin, match reference storms, and get a steering anomaly.
- **Deflection fix**: acceptance uses a *sustained* deflection (displacement-weighted heading change over
  the before/after window, near-stationary points masked), not the instantaneous bearing swing that
  flagged nearly every storm. The raw bearing change is retained as the `max_bearing_change_deg` diagnostic.
- **Blocking applied**: the final status requires a persistent Z500 block + the steering anomaly + the
  unusual motion to overlap IN TIME (ERA5 stage). Until that stage runs, such storms are `pending_blocking`.

## Outputs
| file | contents |
|---|---|
| `airwie_candidates.csv` | **every** assessed storm + all diagnostics + per-criterion flags + `status` (rejected and insufficient-data kept visible) |
| `airwie_events.csv` | selectable events (candidates, or pending-blocking as a provisional stand-in), ranked, with `iconicity` and `selected_under_budget` |
| `airwie_catalogue.json` | the budget-selected events as `catalogue.EventRecord`s, `provisionally_selected` |
| `exclusion_dates.csv` | merged ±{buffer_days}-day windows of the SELECTED events (full storm lifetime) |
| `excluded_timestamps.csv` | 6-hourly ERA5 timestamps inside the union |
| `selection_funnel.json` | the counts above |
| `budget_summary.json` | stage, funnel, timestamp fractions + AIFS status |

Each catalogue record keeps the full storm **lifetime** (`storm_start/end`) separate from the exact
**interaction episode** (`interaction_start/end`) and the **blocking object** (`block_id`,
`blocking_start/end`). Exclusion windows use the full lifetime ±{buffer_days} days.

## Status taxonomy (`status` column)
`no_unusual_motion` · `insufficient_data` · `steering_not_anomalous` · `pending_blocking`
(stage 2 →) `candidate` (passed all automated criteria — **awaiting physical review**, not scientifically
accepted) · `no_persistent_block` · `no_temporal_interaction`. Budget-selected candidates are catalogued
as `provisionally_selected`.

## Budget
- provisional excluded-timestamp fraction (selected): **{bud['provisional_timestamp_fraction']}** over
  {bud['period'][0]}–{bud['period'][1]}, from full-lifetime ±{buffer_days}-day windows. This is **not** the
  AIFS training-example fraction and the {bud['limit']:.0%} AIFS constraint is **not** verified until that
  is computed — pass `--aifs-index <csv>` to compute the true removed fraction. AIFS constraint verified:
  **{bud.get('aifs_constraint_verified')}**.

## Resuming / incremental update
Re-run as more reference years finish: completed years are cached under `by_year/` (keyed by reference
row-count + schema) and only new/changed years are recomputed. Nothing here reads or modifies the live
reference file. After the reference completes, run the blocking enrichment to finalise `status`.
"""
    (out / "README.md").write_text(md)


if __name__ == "__main__":
    main()
