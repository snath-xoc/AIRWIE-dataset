# Checkpoint 3: interaction classification

Builds on the validated steering diagnostics (steer−translation residual ~2 m/s for all four storms, so
the steering fields are trusted). Implements the reviewer's directives: proximity is screening only;
coupling is judged by dynamical consistency; motion is classified from observed translation/deflection,
not steering magnitude. The baseline detector and `compound_events` are unchanged — this is a separate,
interpretable classifier reported alongside (plan Phase 5.3–5.4).

## Dynamical consistency (`airwie.interaction`)
A block centred at some bearing from the TC implies, through its anticyclonic circulation, a specific
flow direction **at the TC** (NH: clockwise; a block due north ⇒ westward flow, matching Sandy).
`dynamical_consistency` returns the cosine similarity between that expected flow and the observed
steering **anomaly** `dVs`. Near +1 ⇒ the block's circulation can account for the anomaly the TC actually
felt; ~0 ⇒ unrelated; <0 ⇒ opposed. This replaces distance as the evidence of coupling: a block 1800 km
away that produces a consistent anomaly is more meaningful than a closer one that does not.

## Classification (`classify_storm`) — non-binary
Reports, per storm, the continuous diagnostics **and** provisional flags:
- `block_nearby` — any track point within `block_radius_km` (2000 km) of an active block (screening).
- `steering_anomaly_present` — max |dVs| ≥ `anomaly_min_ms`.
- `opposing_steering` — min S∥ ≤ `opposing_s_parallel_ms` (anomaly opposes expected motion).
- `stall` — translation ≤ `stall_speed_kmh` sustained ≥ `stall_min_hours` (observed motion, time-based).
- `deflection` — |heading change| over `deflection_window_hours` ≥ `deflection_deg`.
- `dynamically_consistent` — median consistency cosine over the unusual-motion phase ≥ `consistency_cos`.

`label` ∈ { `block_associated_stall`, `block_associated_deflection`, both, `unusual_motion_not_block_consistent`,
`no_unusual_motion` }. A stall needs block_nearby + consistent + sustained low translation; a deflection
additionally needs opposing anomaly.

## Thresholds are PROVISIONAL
All thresholds live in `configs/default.yaml` → `interaction` and are deliberately **not** tuned to force
Harvey/Sandy to pass (principle 1). The per-timestep CSV and the summary carry the continuous values
(S∥, consistency cosine, stall hours, deflection degrees), so thresholds can be revised from the data
during scientific review before any of this feeds the compound-event acceptance criteria.

## Expected reading of the real run (to confirm)
From the validated diagnostics: Harvey → `block_associated_stall` (66 h ≤8 km/h, modest opposing anomaly;
consistency depends on whether the 1842 km block's flow aligns — watch `harvey_interaction.png`); Sandy →
`block_associated_deflection` (S∥ min −15.75, sharp heading change; block to the north ⇒ expected westward
flow ⇒ should be consistent); Ike → `no_unusual_motion` (fast, anomaly reinforces motion); Allison →
`unusual_motion_not_block_consistent` (stalls but nearest block 5683 km away, so not block-associated).

## New outputs
`<storm>_per_timestep.csv` gains `block_centroid_lat/lon`, `tc_block_bearing_deg`, `dyn_consistency_cos`;
`<storm>_interaction.png` shows S∥, the consistency cosine, and translation; `report.md` gains the
interaction-classification table.
