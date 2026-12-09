# Methodology

These concepts are **not interchangeable** and are kept as separate diagnostics (AIRWIE scientific
principles). This document grows with each checkpoint; the Checkpoint-3+ sections are stubs until
their modules are implemented.

## 1. Blocking detection
Two independent diagnostics, kept side by side (not required to agree):
- **Z500 persistent-anomaly objects** (`airwie.blocking_tracker`, implemented): standardised Z500
  anomaly ≥ 1.5σ vs a 31-day-smoothed day-of-year climatology with the per-hemisphere band-mean
  anomaly removed (strips the warming trend); 3-D (time, lat, lon) connected components with the
  longitude seam merged; an event needs area ≥ 1.5×10⁶ km² for ≥ 5 consecutive days. A positive Z500
  anomaly is a ridge proxy, **not** proof of blocking.
- **Gradient-reversal index** (`airwie.blocking_index`, Checkpoint 3): an independent
  Tibaldi–Molteni-type meridional-gradient-reversal diagnostic, for validation/comparison.

## 2. TC–blocking association
A block within `block_radius_km` (2000 km) of the TC is a **search criterion** (`airwie.compound_events`),
not evidence of coupling. Reported alongside: min distance, overlap duration, and a ±5-day buffered
overlap.

## 3. Dynamical consistency (Checkpoint 4)
Whether the block's circulation anomaly is geometrically consistent with the observed steering
anomaly and the observed TC motion. Only this supports (tentative) causal language. Classifications:
`block_nearby`, `steering_anomaly_present`, `unusual_tc_motion`, `dynamically_consistent_interaction`,
`interaction_uncertain`.

## 4. Exceptional TC motion (Checkpoint 3)
Two distinct responses, either or both of which a storm may show:
- **Blocking-associated stall** — exceptionally low *translation* speed sustained while interacting
  with a block. Note: environmental **steering speed** (`airwie.steering`) is not TC **translation
  speed** (`airwie.tc_motion`); both are computed and reported. The baseline weak-steering criterion
  is retained as a diagnostic, not required for every event.
- **Blocking-associated deflection** — exceptional change of trajectory relative to the background
  steering, via circular-angle diagnostics (not a fixed westward-turn rule).

## 5. Joint physical rarity (Checkpoint 5)
Unusual *combinations* of block, steering anomaly and TC response (`airwie.rarity`,
`airwie.event_features`): robust Mahalanobis + nearest-neighbour distances against a reference
distribution that includes both block-interacting and non-interacting TC environments. Not assumed
Gaussian; distances are not converted to tail probabilities without calibration. Rarity is **not**
the same as OOD.

## 6. Historical iconicity
Documented real-world significance (impact, literature) — context, not a detector output.

## 7. Distributional novelty vs AIFS training data
OOD relative to the **retained** AIFS training distribution (training period minus accepted event
windows), computed without leakage from held-out event data. `airwie.exclusion` builds the ±5-day
windows but deliberately does **not** equate excluded calendar days with removed training examples;
the ≤5% budget is over AIFS *training examples* and needs the real sample manifest. OOD does **not**
imply the model will forecast the event poorly — that must be measured separately.

## Baseline (Checkpoint 2)
`scripts/run_baseline.py` runs the unchanged detector on the four storms and records, per storm:
TC detected? block nearby? weak-steering met? compound met? — with supporting metrics. `tc_detected`
comes from the ERA5 tracker (match to the IBTrACS track, ≥50% of points within 300 km); blocking,
steering and compound are evaluated on the **observed** track so they exist even if the tracker misses
the storm. Sandy's full post-tropical track is retained. No thresholds are tuned to the four storms.
