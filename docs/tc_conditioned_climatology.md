# TC-conditioned steering climatology

Answers "is this storm's steering unusual **for a tropical cyclone** here and now?" — comparing the
target storm's steering to the steering other historical TCs actually experienced at a similar
basin/location/season, rather than to the all-days seasonal climatology. Implemented alongside (not
replacing) the unconditional climatology; both are reported.

## Pipeline (two stages, both run where ERA5 is reachable)
1. `scripts/build_tc_steering_reference.py` — the one-time, ERA5-heavy pass: computes the environmental
   steering vector (0.8 V850 + 0.2 V200, same 5° disc as the targets) at **every** IBTrACS TC position
   in the chosen basin(s)/years, caching `sid, season, basin, time, lat, lon, wind_kt, steer_u, steer_v`
   to CSV. Resumable per season; `--min-wind` / `--every-nth` subsample to control cost.
2. `scripts/tc_conditioned_diagnostics.py` — reads that table (no further big reads for the climatology)
   and, per target point, produces the unconditional and TC-conditioned climatologies, both anomalies,
   both projections, reference sample sizes, and a bootstrap spread; writes a per-storm CSV + comparison
   plot; `--sensitivity` sweeps the matching windows.

## Reference matching (`airwie.tc_conditioned.match_reference`)
Same basin; great-circle distance ≤ `radius_deg` (10° default); day-of-year within ±`doy_window` (30
default, circular); **target storm and target year excluded** (leave-one-year-out). Intensity banding is
available as a sensitivity option, not a default.

## Statistical safeguards (all implemented)
- **Per-storm weighting:** each reference storm contributes the mean of its own matched positions, then
  storms are averaged equally — a long-lived TC with many 6-hourly points cannot dominate. Components
  (u, v) are averaged separately; never magnitudes or directions.
- **Honest sample reporting:** `n_storms`, `n_years` and `n_samples` are all reported; `insufficient` is
  flagged when fewer than `MIN_REFERENCE_STORMS` (5) independent storms match.
- **No silent widening:** an under-populated match returns empty / `insufficient`; the radius is never
  auto-expanded.
- **Uncertainty:** storm-level bootstrap (resample reference storms with replacement) gives the spread of
  the climatological vector and of the projected anomaly.
- **Weak-vector guard:** if the climatological steering vector is below `WEAK_VECTOR_MS` (1 m/s), the
  directional projection is flagged unreliable rather than dividing by a near-zero magnitude.
- **No target leakage:** the target storm's own observations are excluded by SID and by year.

## Outputs (`<storm>_tc_conditioned.csv`, `<storm>_tc_conditioned.png`)
Per 6-hourly point: actual steering (u,v); unconditional climatology/anomaly/projection; TC-conditioned
climatology/anomaly/projection with bootstrap σ and reliability flag; `ref_n_storms/n_years/n_samples`
and `ref_insufficient`. The plot overlays the unconditional and TC-conditioned anomaly magnitudes and
projections (consistent m/s units) with the bootstrap band and the reference-storm count.

## Interpretation (do before any threshold change)
Assess whether Harvey and Sandy remain unusual relative to **other TCs'** steering environments. Do
**not** assume the TC-conditioned anomaly must exceed the unconditional one — conditioning on "a TC is
here" can make an event look more typical (its steering resembles other storms') or more extreme. Do
**not** use these results to adjust event-selection thresholds until the reference population and the
radius/season sensitivity sweeps have been reviewed. Where `ref_insufficient` is set, the TC-conditioned
estimate is not trustworthy and should be reported as such, not patched by widening the match.
