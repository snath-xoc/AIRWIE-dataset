# Baseline historical-event comparison (Checkpoint 2)

> **DRY RUN.** This table lists the real, documented storm identifiers only. Every detector column is `pending_era5_run`: the baseline detector has not been executed because ERA5 was not available in this environment. Run the full command (see `scripts/run_baseline.py`) on a GCS-reachable machine with an IBTrACS netCDF to fill them.

Config: `/home/claude/build/AIRWIE-dataset/configs/default.yaml`. Detector thresholds are the **unchanged** defaults (`configs/default.yaml`) — nothing is tuned to make Harvey/Sandy pass (AIRWIE principle 1).

**Method note.** `tc_detected` is whether the ERA5 tracker found a storm matching the IBTrACS track (>=50% of points within 300 km). Blocking, weak-steering and compound are evaluated on the **observed IBTrACS track**, so they are reported even when the tracker misses the storm. The weak-steering criterion equates low steering speed with stalling and the 2000 km radius is a search criterion, not proof of coupling — both are revisited at Checkpoints 3–4.

## Comparison table

| storm   |   year | sid           | expected_signature             | tc_detected      | tc_match_frac    | era5_vmax_kt     | era5_min_mslp_hpa   | era5_category    | blocking_detected   | nearest_block_days   | min_block_dist_km   | max_block_zscore   | weak_steering_met   | stall_hours      | min_steering_ms   | compound_met     | compound_steps   | buffered_block_days   | notes             |
|:--------|-------:|:--------------|:-------------------------------|:-----------------|:-----------------|:-----------------|:--------------------|:-----------------|:--------------------|:---------------------|:--------------------|:-------------------|:--------------------|:-----------------|:------------------|:-----------------|:-----------------|:----------------------|:------------------|
| HARVEY  |   2017 | 2017228N14314 | blocking_associated_stall      | pending_era5_run | pending_era5_run | pending_era5_run | pending_era5_run    | pending_era5_run | pending_era5_run    | pending_era5_run     | pending_era5_run    | pending_era5_run   | pending_era5_run    | pending_era5_run | pending_era5_run  | pending_era5_run | pending_era5_run | pending_era5_run      | dry run — no ERA5 |
| SANDY   |   2012 | 2012296N14283 | blocking_associated_deflection | pending_era5_run | pending_era5_run | pending_era5_run | pending_era5_run    | pending_era5_run | pending_era5_run    | pending_era5_run     | pending_era5_run    | pending_era5_run   | pending_era5_run    | pending_era5_run | pending_era5_run  | pending_era5_run | pending_era5_run | pending_era5_run      | dry run — no ERA5 |
| ALLISON |   2001 | 2001157N27269 | blocking_associated_stall      | pending_era5_run | pending_era5_run | pending_era5_run | pending_era5_run    | pending_era5_run | pending_era5_run    | pending_era5_run     | pending_era5_run    | pending_era5_run   | pending_era5_run    | pending_era5_run | pending_era5_run  | pending_era5_run | pending_era5_run | pending_era5_run      | dry run — no ERA5 |
| IKE     |   2008 | 2008245N17323 | contrast_fast_mover            | pending_era5_run | pending_era5_run | pending_era5_run | pending_era5_run    | pending_era5_run | pending_era5_run    | pending_era5_run     | pending_era5_run    | pending_era5_run   | pending_era5_run    | pending_era5_run | pending_era5_run  | pending_era5_run | pending_era5_run | pending_era5_run      | dry run — no ERA5 |

## Per-storm detail

### HARVEY (2017) — expected: blocking_associated_stall

- All detector columns: **pending the ERA5 run** (dry run).

### SANDY (2012) — expected: blocking_associated_deflection

- All detector columns: **pending the ERA5 run** (dry run).

### ALLISON (2001) — expected: blocking_associated_stall

- All detector columns: **pending the ERA5 run** (dry run).

### IKE (2008) — expected: contrast_fast_mover

- All detector columns: **pending the ERA5 run** (dry run).

## Interpretation checklist (to complete once the ERA5 run is in)

- Does Harvey show the stall-associated western-US high pattern?
- Does Sandy show the N Atlantic/Greenland block and the westward deflection?
- Does Allison resemble Harvey's mechanism?
- Does Ike give a useful contrasting (fast-mover) regime?
- Which conclusions are robust vs threshold-sensitive?
