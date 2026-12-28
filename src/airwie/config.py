# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Centralised, version-controlled configuration.

All scientific parameters live in configs/default.yaml, split into sections:
  detection   -- ERA5 TC tracker (maps to airwie.tc_tracker.DEFAULT_CFG)
  blocking    -- Z500 anomaly block detector (+ clim_years for the pipeline)
  steering    -- steering-flow weighting / radius
  compound    -- block/stall compound criterion
  validation  -- ERA5-vs-IBTrACS matching
  exclusion   -- AIRWIE exclusion-window buffers (preparatory; see airwie.exclusion)

The in-code DEFAULT_CFG / DEFAULT_BLOCK_CFG dictionaries remain the functional fallback (so the
package imports and runs even without the YAML), and tests/test_config.py asserts that the YAML
defaults, once flattened, are byte-for-byte equal to them -- so the two can never silently diverge.

`block_cfg_from` reconstitutes the single flat DEFAULT_BLOCK_CFG dict that blocking_tracker/steering/
compound_events all share, by merging the blocking+steering+compound sections.
"""

import datetime as _dt
import subprocess
from pathlib import Path

from airwie.blocking_tracker import DEFAULT_BLOCK_CFG
from airwie.tc_tracker import DEFAULT_CFG

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(path=None):
    """Load a YAML config into a nested dict. Falls back to the packaged default; then to in-code defaults."""
    import yaml

    p = Path(path) if path else DEFAULT_CONFIG_PATH
    if p.exists():
        with open(p) as fh:
            conf = yaml.safe_load(fh) or {}
        conf["_source"] = str(p)
        return conf
    # fall back to the in-code defaults, mirrored into the section layout
    return dict(
        detection=dict(DEFAULT_CFG),
        blocking={k: DEFAULT_BLOCK_CFG[k] for k in
                  ("sigma", "lat_min", "lat_max", "band_lat", "min_days", "min_area_km2", "smooth_days")},
        steering={k: DEFAULT_BLOCK_CFG[k] for k in ("steer_radius_deg", "steer_w850", "steer_w200")},
        compound={k: DEFAULT_BLOCK_CFG[k] for k in
                  ("block_radius_km", "stall_steer_ms", "stall_min_hours", "min_compound_steps", "buffer_days")},
        validation=dict(match_km=300.0, min_match_frac=0.5),
        exclusion=dict(buffer_days=5, max_fraction_removed=0.05),
        interaction=_interaction_defaults(),
        _source="<in-code defaults>",
    )


def _interaction_defaults():
    from airwie.interaction import DEFAULTS
    return dict(DEFAULTS)


def interaction_cfg_from(conf):
    """Interaction thresholds (airwie.interaction.DEFAULTS merged with the config's `interaction`)."""
    from airwie.interaction import DEFAULTS
    merged = dict(DEFAULTS)
    for k, v in (conf.get("interaction") or {}).items():
        if k in DEFAULTS:
            merged[k] = v
    return merged


def pathways_cfg_from(conf):
    """Pathway thresholds (airwie.blocking_enrichment.PATHWAY_DEFAULTS merged with the config `pathways`)."""
    from airwie.blocking_enrichment import PATHWAY_DEFAULTS
    merged = dict(PATHWAY_DEFAULTS)
    for k, v in (conf.get("pathways") or {}).items():
        if k in PATHWAY_DEFAULTS:
            merged[k] = v
    return merged


def iconicity_weights_from(conf):
    """Per-pathway iconicity weights (equal by default), merged with the config `iconicity` section."""
    d = dict(weights_circulation_stall=[1.0, 1.0, 1.0, 1.0],
             weights_steering_motion=[1.0, 1.0, 1.0, 1.0],
             weights_weak_steering=[1.0, 1.0, 1.0, 1.0])
    for k in d:
        v = (conf.get("iconicity") or {}).get(k)
        if v:
            d[k] = [float(x) for x in v]
    return d


def basin_motion_cfg_from(conf):
    """Basin-relative motion-reference parameters (airwie.basin_motion), with in-code fallbacks."""
    d = dict(reference_period=[1980, 2022], percentile=95, min_storms=30,
             stall_speed_kmh=8.0, deflection_window_hours=24.0, deflection_min_speed_kmh=8.0,
             deflection_min_coherence=0.5, quantile_convention="nearest-rank")
    for k, v in (conf.get("basin_motion") or {}).items():
        if k in d:
            d[k] = v
    return d


def genesis_environment_cfg_from(conf):
    """Exceptional-genesis-environment pathway parameters (airwie.genesis_environment), with fallbacks.

    reference_period      -- IBTrACS seasons used for genesis-location rarity and the shear climatology
    annulus_inner/outer_km-- environmental ring (inner core excluded) for shear and descriptors
    lead_hours            -- window before genesis over which shear is evaluated
    low_shear_ms          -- low-shear threshold for the persistence diagnostic (reported, not a gate)
    shear_climo_*         -- how the local-seasonal shear climatology is sampled (month half-width,
                             spatial radius, years, max samples); it is a SEPARATE ERA5 climatology and
                             never the TC-conditioned steering reference
    genesis_bandwidth_km  -- Gaussian bandwidth for spatially-smoothed genesis density
    min_storms            -- basins below this are insufficient_reference (e.g. SA, n=3)
    combo_tail/combo_min_axes -- provisional-candidate combination rule (continuous, multi-axis)
    """
    d = dict(reference_period=[1980, 2022], annulus_inner_km=200.0, annulus_outer_km=800.0,
             lead_hours=48.0, low_shear_ms=10.0, shear_climo_month_halfwidth=1,
             shear_climo_radius_deg=5.0, shear_climo_years=[1980, 2022], shear_climo_max_samples=4000,
             genesis_bandwidth_km=500.0, min_storms=30, combo_tail=0.10, combo_min_axes=3)
    for k, v in (conf.get("genesis_environment") or {}).items():
        if k in d:
            d[k] = v
    return d


def impacts_cfg_from(conf):
    """Physical-impact reporting parameters (airwie.precip / airwie.wind), with in-code fallbacks."""
    d = dict(radius_km=500.0, sensitivity_radius_km=800.0, heavy_rain_mm_h=10.0, area_thresh_mm=200.0,
             strong_wind_ms=17.0, wind_thresholds_ms=[17.0, 25.0, 33.0])
    for k, v in (conf.get("impacts") or {}).items():
        if k in d:
            d[k] = v
    return d


def tc_cfg_from(conf):
    """Flatten the `detection` section into a DEFAULT_CFG-shaped dict (in-code defaults fill any gaps)."""
    merged = dict(DEFAULT_CFG)
    for k, v in (conf.get("detection") or {}).items():
        if k in DEFAULT_CFG:
            merged[k] = v
    return merged


def block_cfg_from(conf):
    """Merge blocking+steering+compound sections into a DEFAULT_BLOCK_CFG-shaped dict."""
    merged = dict(DEFAULT_BLOCK_CFG)
    for section in ("blocking", "steering", "compound"):
        for k, v in (conf.get(section) or {}).items():
            if k in DEFAULT_BLOCK_CFG:
                merged[k] = tuple(v) if k == "band_lat" else v
    return merged


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=str(Path(__file__).resolve().parent)).decode().strip()
    except Exception:
        return "unknown"


def record_provenance(conf, out_dir, extra=None):
    """Write out_dir/run_config.yaml capturing the exact config + run provenance (Phase 9 data provenance)."""
    import yaml

    prov = dict(conf)
    prov["_provenance"] = dict(
        utc_time=_dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        git_commit=_git_commit(),
        **_package_versions(),
        **(extra or {}),
    )
    out = Path(out_dir) / "run_config.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        yaml.safe_dump(prov, fh, sort_keys=False)
    return str(out)


def _package_versions():
    vers = {}
    for name in ("numpy", "pandas", "scipy", "xarray", "zarr"):
        try:
            vers[f"{name}_version"] = __import__(name).__version__
        except Exception:
            vers[f"{name}_version"] = "not-installed"
    return vers
