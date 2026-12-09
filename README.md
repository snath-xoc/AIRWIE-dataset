# AIRWIE-dataset

A reproducible framework for identifying and diagnosing physically iconic **tropical cyclone (TC) –
atmospheric blocking** interactions, for the AIRWIE protocol (Nath & Palmer 2026, *Can AI models
reliably forecast extreme weather events?*, Nature). The long-term aim is a curated catalogue of
iconic events that can be excluded from the ERA5 training data of ECMWF's AIFS model so the retrained
model can be evaluated on extremes absent from training. **Scope now: TC–blocking only; no AIFS
retraining; no other event classes.**

Development/diagnostic storms: **Harvey (2017)**, **Sandy (2012)**, **Allison (2001)**, **Ike (2008)**.

## Status

| Checkpoint | State |
|---|---|
| 1 — repository repair (installs, imports, tests) | **done** |
| 2 — baseline experiment on the four storms | **runnable** (needs ERA5 access to execute) |
| 3+ — blocking index, steering anomalies, TC motion, rarity, catalogue | scaffolded as documented stubs |

## Install & test

```bash
pip install -e ".[dev]"      # add ",validate" to read IBTrACS netCDF; ",viz" for Checkpoint-3 maps
pytest -q                    # 31 synthetic/unit tests, no network needed
```

## Data requirements

- **ERA5**: ARCO-ERA5 on GCS, `gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`
  (anonymous read via `gcsfs`). **Must run where GCS is reachable** (a GCP VM / Colab / Coiled near the
  bucket). Variable names / store path are assumptions — run the `inspect` stage first and edit
  `airwie.era5_io.VARS` / `ARCO_PATH` if the printout differs.
- **IBTrACS**: `IBTrACS.since1980.v04r01.nc` for reference tracks and ERA5-vs-best-track validation.

## Configuration

All scientific parameters live in `configs/default.yaml` (sections: `detection`, `blocking`,
`steering`, `compound`, `validation`, `exclusion`). These are the **original** defaults (Z500 anomaly
1.5σ; min block area 1.5×10⁶ km²; min duration 5 days; max TC–block separation 2000 km; steering
weights 0.8/0.2). `tests/test_config.py` asserts the YAML equals the in-code defaults so they cannot
silently diverge. Every run writes `run_config.yaml` (config + git commit + package versions +
timestamp) for provenance.

## Commands

```bash
# Inspect the ERA5 store (ALWAYS run first on a new environment)
python -m airwie.pipeline inspect

# Full ERA5-native Cat-5 TC x blocking pipeline (resumable per year)
python -m airwie.pipeline all --start-year 1980 --end-year 2025 --workers 8

# Checkpoint-2 baseline on the four storms (needs ERA5 + IBTrACS)
python scripts/run_baseline.py --ibtracs /path/IBTrACS.since1980.v04r01.nc --out results/baseline

# Baseline dry run (no ERA5): writes the real storm-identifier table with detector columns pending
python scripts/run_baseline.py --dry-run --out results/baseline
```

## Package layout (`src/airwie/`)

| Module | Role | State |
|---|---|---|
| `tc_tracker` | ERA5-native TC detection, tracking, Saffir–Simpson category | implemented |
| `blocking_tracker` | Z500 persistent-anomaly block objects | implemented |
| `steering` | Hassanzadeh-weighted environmental steering | implemented |
| `compound_events` | baseline block + weak-steering-stall compound criterion | implemented |
| `era5_io` | ARCO-ERA5 reading layer | implemented |
| `pipeline` | stage orchestration + CLI | implemented |
| `validation` | ERA5 vs IBTrACS recall / intensity bias | implemented |
| `config` | YAML loader, provenance | implemented |
| `reference_tracks` | four-storm documented identifiers + IBTrACS loader | implemented |
| `catalogue` | event-catalogue schema | implemented (schema) |
| `exclusion` | ±5-day exclusion-window buffers (NOT AIFS example counting) | implemented (preparatory) |
| `blocking_index` | independent Tibaldi–Molteni gradient-reversal index | **stub — CP3** |
| `tc_motion` | TC translation speed + track deflection | **stub — CP3** |
| `event_features` | joint physical feature vector | **stub — CP5** |
| `rarity`, `analogues` | multivariate rarity + analogue search | **stub — CP5** |

## Scientific principles (preserved; see `docs/methodology.md`)

1. Do **not** tune the detector to guarantee Harvey/Sandy are selected.
2. Proximity ≠ causation. 3. Steering speed ≠ TC translation speed. 4. A positive Z500 anomaly ≠
atmospheric blocking. 5. Rarity ≠ out-of-distribution. 6. OOD ≠ poor forecast. 7. Don't change
thresholds without documenting rationale + sensitivity.

## What has and has not been verified

The detection, blocking, steering, compound, I/O-reader and baseline logic are **unit-tested on
synthetic ERA5-like data** (`pytest`, all passing). **Nothing has been run against real ERA5** — the
development environment blocks GCS — so ERA5 variable names, thresholds on real 0.25° data, and
runtime/cost are unconfirmed. Treat the first real run as a calibration run.

Large datasets and generated figures are git-ignored; reproduce them with the scripts above.
