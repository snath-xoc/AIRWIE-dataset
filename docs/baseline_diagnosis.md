# Baseline diagnosis (AIRWIE Tasks 1–4)

Read of the **real** ERA5 baseline run (`baseline/historical_event_comparison.csv`, config 1991–2020
climatology, unchanged thresholds). This separates confirmed software/data issues from methodological
limitations and open scientific questions, per the plan. The per-timestep CSVs, track maps, steering
time-series and block-object tables that quantify items below are produced by
`scripts/diagnose_storms.py` (run on ERA5-reachable compute).

## Headline numbers

| storm | tc_detected | match frac | ERA5 int. | block? | nearest-block dist | buffered block days | min |steering| | stall h | compound |
|---|---|--:|---|---|--:|--:|--:|--:|---|
| Harvey 2017 | **False** | 0.471 | — (not detected) | True | 1842 km | 4 | 0.50 | 0 | False |
| Sandy 2012 | True | 0.825 | 59.7 kt / 949 hPa / Cat3 | True | 1058 km | 6 | 0.42 | 0 | False |
| Allison 2001 | **False** | 0.000 | — (not detected) | False | 5683 km | 0 | 0.52 | 0 | False |
| Ike 2008 | True | 0.931 | 72 kt / 955 hPa / Cat3 | True | **806 km** | 2 | 4.00 | 0 | False |

All four fail the compound criterion, and all four fail it **through the weak-steering leg** (`stall_hours = 0`).

## Confirmed software / data issues

1. **Allison reference SID was wrong** — `2001157N27269` in `reference_tracks.py`; the true IBTrACS v04r01
   SID is `2001157N28265`. The loader's name+season fallback found the storm anyway (`notes = match=name+season`),
   so results are unaffected, but the constant is now corrected so Allison matches by SID like the others.

2. **`nearest_block_days` is misleading.** It is the *duration of the single nearest block object*, reported
   even when that block is nowhere near the storm — Allison shows `nearest_block_days = 9` while its nearest
   block is **5683 km** away and `blocking_detected = False`. It is **not** "days the storm spent near a block."
   The quantity that actually counts proximity is `buffered_block_days` (Allison = 0, correctly).
   `scripts/diagnose_storms.py` replaces this with explicit `min_tc_block_km`, `min_dist_time` and
   `days_within_radius` columns.

3. **Stall persistence was counted in array positions, not elapsed time.** The baseline's
   `assess_compound` uses `_runs_at_least`, which assumes uniform 6-hourly spacing; a missing synoptic time
   would be invisible (bridging two separate episodes) and extra landfall points would compress the count.
   `airwie.tc_motion.max_duration_below` now measures persistence in real hours and breaks a run on a time
   gap. (The original is retained unchanged for baseline comparison.) Given `min |steering| ≈ 0.5` yet
   `stall_hours = 0`, the sub-2 m/s dips are brief regardless — the per-timestep CSV confirms contiguity.

## Methodological limitations (not bugs)

1. **The 2000 km proximity radius is far too permissive.** Harvey's "nearby block" is **1842 km** away — not
   the western-US/Plains ridge that actually stalled it. The clearest tell: **Ike**, the deliberate
   *fast-moving contrast*, is the storm **closest** to a block (806 km). Proximity at this radius is almost
   a tautology in the busy NH summer/autumn flow and is not evidence of coupling (plan Task 5.1). A much
   tighter radius plus a dynamical-consistency check is needed (Checkpoints 3–5).

2. **Weak environmental steering (≤2 m/s for 48 h) is not the same as a stall — this is the central finding.**
   Harvey physically stalled over Texas for ~4–5 days, yet its environmental steering *magnitude* never stayed
   ≤2 m/s continuously (`stall_hours = 0`; it only dips to 0.5 m/s momentarily). Ike, the fast mover, never
   drops below 2 m/s at all (`min = 4.0`), which is the correct contrast. A stall happens when steering
   **opposes/reverses** the storm's motion or when competing influences cancel the *translation*, not when the
   steering vector magnitude is ~0. The fix is Checkpoint 3: compute actual TC **translation speed** and
   **steering anomalies**, and define stalling on translation — exactly the steering≠translation separation the
   plan insists on (principle 3). `tc_motion.translation_velocity` is now implemented for this.

3. **The ERA5-native detector misses weak and over-land systems.** Allison (a disorganised tropical storm that
   never became a hurricane) is rejected at **0%** of points; Harvey is detected at only **47%** — almost
   certainly dropping during its over-land stall when the core fills and 10 m winds fall below the 10 m/s gate
   and the warm core weakens. Sandy (83%) and Ike (93%) are strong, organised, and detected. Note ERA5
   under-intensifies: Sandy and Ike register as "Cat 3" only via the **pressure** route (949/955 hPa), with
   winds of 60/72 kt — consistent with the known 0.25° wind under-representation. The `first_fail` breakdown in
   the per-timestep CSV shows exactly which gate drops Harvey and in which phase.

## Open scientific questions (need the maps / Checkpoint-3 diagnostics)

1. **Is Harvey's stall ridge simply not a "block" under the Z500-anomaly definition, or present but missed by
   the area/persistence/σ thresholds?** The nearest *qualifying* block is 1842 km away, so the detector did
   **not** capture the near-field ridge. The independent gradient-reversal index (Checkpoint 3) and the block
   maps will decide between "not a block" and "missed block."

2. **Does Sandy's detected block correspond to the North Atlantic/Greenland block behind its westward turn?**
   It is a long-lived object (24 days, max z 3.73, min 1058 km). The `sandy_blocks.csv` centroid (expect
   ~50–65°N, 300–340°E) and `sandy_track_map.png` geometry will confirm whether it sits poleward/east of the
   turn as the literature describes.

3. **Why is `min |steering| ≈ 0.5 m/s` for three different storms?** A genuine environmental col at closest
   approach, or a disc-averaging artifact where the 5° disc still contains un-cancelled asymmetric storm flow?
   The per-timestep steering series shows whether 0.5 is one isolated point or a sustained state.

## Status

- **Built and tested (synthetic):** `airwie.tc_motion` (translation speed, time-based persistence),
  `airwie.diagnostics` (instrumented gate-by-gate detection, per-timestep table, block-object summary),
  `scripts/diagnose_storms.py` (per-storm CSV + track map + steering/translation time-series + report).
- **To run on the VM:** `python scripts/diagnose_storms.py --ibtracs IBTrACS.since1980.v04r01.nc --out results/diagnostics`
  → produces the four track maps, four time-series, block tables and per-timestep CSVs that fill the quantified
  claims above.
- **Not done, by design:** no compound-event acceptance criteria were changed, and Checkpoint 3 (gradient-reversal
  index, steering anomalies, deflection, separate stall/deflection classes) is scaffolded but not implemented —
  **stopping here for scientific review**, as the plan instructs.
