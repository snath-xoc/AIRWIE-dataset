# Steering–translation diagnostics (review response)

Addresses the eight correction points. Baseline detector and `compound_events` are unchanged; all of
this is additive (point 8). No compound-event thresholds were modified.

## 1. Translation-speed implementation (documented)
`airwie.tc_motion.translation_velocity`:
- segment speed = great-circle (haversine) distance / **actual elapsed time from timestamps** (not an
  assumed 6 h);
- per-point speed = mean of the two adjacent segment speeds — a **centred difference** spanning the
  ~12 h bracketing the point at 6-hourly spacing; first/last points use the one-sided segment;
- bearing = initial great-circle bearing of the forward segment (toward which the storm moves);
- optional **centred rolling-median** smoothing (`smooth_points`, default 3 ≈ 18 h), applied to speed
  only, to suppress best-track jitter without shifting the series.
Unit-tested on eastward, northward, stationary and variable-Δt tracks (`tests/test_diagnostics.py`).

## 2. Translation-vector components
`<storm>_per_timestep.csv` now carries `trans_u_ms`, `trans_v_ms`, `trans_mag_ms`, `trans_bearing_deg`
(translation decomposed into east/north m/s), alongside the retained `trans_speed_kmh`.

## 3. Steering–translation residual (the prerequisite consistency check)
New columns `steer_minus_trans_u_ms`, `steer_minus_trans_v_ms`, `steer_trans_residual_ms`, and
`steer_trans_angle_deg` (angle between the steering and translation vectors). A TC moves approximately
with its steering plus a ~1–2 m/s beta drift, so a **residual of order 1–2 m/s validates the steering
fields**; a large residual flags a steering-calculation problem (disc radius, levels, land contamination)
rather than a real dynamical signal. The report prints the per-storm median residual.

## 4. Consistent-unit plots
`<storm>_timeseries.png` is now three panels, all in **m/s**: (1) |environmental steering| vs
|TC translation| with the 2/5/8 km/h stall lines converted to m/s; (2) zonal and meridional components,
steering vs translation; (3) the steering−translation residual magnitude.

## 5. Steering anomalies + projection
With `anomaly=True` (default in the script), each point also gets the **leave-one-year-out** seasonal
climatological steering (`clim_u_ms`, `clim_v_ms`; day-of-year ±2 days over the config `clim_years`,
event year excluded), the anomaly `anom_u_ms`/`anom_v_ms`, and the projection **S∥** of the anomaly onto
the expected direction of motion. "Expected direction of motion" is **not directly observable**, so it
is proxied two ways, both reported: `s_parallel_clim_ms` (onto the climatological-steering direction) and
`s_parallel_preint_ms` (onto the storm's pre-interaction mean heading). A strongly **negative** S∥ means
the steering anomaly opposes the expected progression — the precise form of the Harvey argument, and
more informative than the ≤2 m/s magnitude test.

## 6. Translation-based stall
Stalling is diagnosed from **sustained low translation speed** (`tc_motion.max_duration_below`, which
counts elapsed time and breaks on data gaps), not from steering magnitude. In the first real run Harvey
showed ≤8 km/h translation for 66 h (clear stall) while the ≤2 m/s steering criterion saw only 24 h —
which is why the baseline missed it.

## 7. Time-specific regional blocking maps
`<storm>_block_maps.png`: regional Z500 **standardised-anomaly** fields with the active block contour and
the TC position, drawn on the physically important days only (min translation = stall; max |bearing
change| = deflection; closest TC–block approach). Unrelated block objects are **not** aggregated across
the whole window.

## 8. Baseline preserved
`scripts/run_baseline.py`, `airwie.tc_tracker`, `airwie.compound_events` and `configs/default.yaml` are
untouched; the new diagnostics live in `airwie.diagnostics` / `airwie.steering` / `airwie.tc_motion` and
`scripts/diagnose_storms.py`, so each methodological change is separately traceable.

## Prerequisite finding (to confirm on the next run)
The reviewer's gate — *is the diagnosed steering consistent with the observed translation?* — is now
answered per storm by `median steer−trans resid`. If that median is ~1–2 m/s for Harvey/Sandy/Ike, the
steering fields are trustworthy and the anomaly/S∥ interpretation proceeds; if it is large, we fix the
steering sampling before drawing dynamical conclusions.
