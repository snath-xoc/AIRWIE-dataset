# ERA5-native Category-5 TCs compounding with atmospheric blocking

Candidate "physically iconic" axis for the AIRWIE curation (identified within the "ERA5 world").

## Pipeline (`overall_pipeline.py`, resumable per year)

| Stage | What it does | Output |
|---|---|---|
| `inspect` | Prints ARCO-ERA5 dims/variables/levels; **run first**, fix `VARS`/`ARCO_PATH` if names differ | – |
| `tracks` | 6-hourly TC candidate detection per year (`TC_tracker.detect_candidates`) | `era5_out/cands_YYYY.csv` |
| `storms` | Global linking, lifetime filter, ERA5 categories, per-definition diagnostic | `era5_tc_tracks.csv`, `era5_tc_storm_summary.csv`, `category_diagnostic.txt` |
| `blocks` | Daily 12 UTC Z500 → 2.5° → anomaly → 3-D connected blocking events | `blocking_events.csv`, `block_ids.npz` |
| `compound` | Steering at every Cat-5 TC point, intersect with blocks | `cat5_block_compound_events.csv` |

## ERA5-native TC identification and category
Detection per step: local MSLP minimum with a 2 hPa / 5.5° closed contour, cyclonic ζ850 ≥ 1.5e-4 s⁻¹, 10 m wind ≥ 10 m/s, and a warm core (Z300−Z500 centre exceeds 6.5° ring mean by ≥ 58.8 m² s⁻²). Tracks need ≥ 48 h life and ≥ 24 h at ≥ 15 m/s.

ERA5 under-represents TC peak intensity, so three ERA5-native category definitions are computed side by side: **wind** (Saffir-Simpson bins on ERA5 10 m wind), **pressure** (historical SS pressure bins on ERA5 MSLP: Cat5 < 920 hPa), and **either** (the higher of the two — default) / **both** (the lower). `category_diagnostic.txt` prints the storm counts under each, so the choice is visible. `wind_scale` (default 1.0) is an explicit, user-applied ERA5→best-track correction; `validate_era5_vs_ibtracs.py` reports the bias and a candidate value. IBTrACS never assigns a category.

## Blocking (requested: Z500 anomaly **combined with** steering stall)
* **Z500 block:** daily 12 UTC Z500, anomaly vs. 31-day-smoothed day-of-year climatology (1991–2020), then the 20–80° band-mean anomaly removed per hemisphere per day (removes the warming-driven Z500 rise — the attached Hassanzadeh et al. 2020 paper does the same), standardised by day-of-year σ; flagged where ≥ 1.5σ and 25° ≤ |lat| ≤ 80°; cells connected in (time, lat, lon) with the longitude seam merged; event = area ≥ 1.5×10⁶ km² for ≥ 5 consecutive days.
* **Steering stall:** 0.8·V850 + 0.2·V200 (Hassanzadeh et al. 2020, Eq. 1–2), 5°-radius disc mean at the TC centre; stall = ≤ 2 m/s for ≥ 48 h.
* **Compound:** a step counts when the stall is active **and** an active block lies within **2000 km** of the TC centre that day; flagged with ≥ 4 such steps (24 h). Block-only, stall-only and a ±5-day-buffer overlap (matching the AIRWIE removal buffer) are all reported so any criterion can be relaxed without re-reading ERA5.


## Known limitations
* Literal ERA5 wind rarely reaches 137 kt; "either" is a deliberate permissive default — inspect the per-mode table.
* ERA5 10 m wind is not a 1-minute sustained wind; the pressure route is the more trustworthy intensity proxy at 0.25°.
* Cat-5 gate excludes stall-prone Cat-4 events such as Harvey (2017); `--min-category 4` relaxes it.
* Cost: full 6-hourly global 1940–2025 is ~terabyte-scale reads. Run in a cloud region next to the bucket, subset years, or use `--step-hours 12`.
* Daily 12 UTC Z500 at 2.5° resolves large-scale blocks only; leap-year day-of-year misalignment (≤ 1 day) ignored.
