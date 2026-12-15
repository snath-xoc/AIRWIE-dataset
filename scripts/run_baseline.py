# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Phase 2 / Checkpoint 2 -- baseline historical-event experiment.

Runs the EXISTING (unchanged) detector on Harvey, Sandy, Allison and Ike and records, for each storm:
TC detected by the tracker? a persistent Z500 block nearby? the weak-steering (stall) criterion met?
the existing compound criterion met? -- plus the supporting metrics. No thresholds are changed here
(AIRWIE plan Phase 2.2); this is the reference the Checkpoint-3+ improvements are compared against.

Steering and compound are evaluated on the OBSERVED (IBTrACS) reference track so the diagnostics exist
even when the ERA5 tracker misses the storm; `tc_detected` separately reports whether the tracker found
a matching storm. This choice is documented in the report.

USAGE (needs a GCS-reachable machine for ERA5, and an IBTrACS netCDF):
    python scripts/run_baseline.py --ibtracs /path/IBTrACS.since1980.v04r01.nc --out results/baseline

DRY RUN (no ERA5/IBTrACS; emits the real storm-identifier table with detector columns marked pending):
    python scripts/run_baseline.py --dry-run --out results/baseline
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from airwie import config as cfgmod  # noqa: E402
from airwie.blocking_tracker import build_climatology  # noqa: E402
from airwie.blocking_tracker import detect_blocks, standardised_anomaly
from airwie.compound_events import assess_compound  # noqa: E402
from airwie.reference_tracks import REFERENCE_STORMS  # noqa: E402
from airwie.reference_tracks import (load_reference_track,
                                     reference_summary_frame)
from airwie.steering import steering_from_fields  # noqa: E402
from airwie.tc_tracker import (detect_candidates, haversine_km,  # noqa: E402
                               link_tracks, summarize_tracks)

PENDING = "pending_era5_run"
COMPARISON_COLUMNS = [
    "storm", "year", "sid", "expected_signature", "tc_detected", "tc_match_frac",
    "era5_vmax_kt", "era5_min_mslp_hpa", "era5_category",
    "blocking_detected", "nearest_block_days", "min_block_dist_km", "max_block_zscore",
    "weak_steering_met", "stall_hours", "min_steering_ms",
    "compound_met", "compound_steps", "buffered_block_days", "notes",
]


def _read_daily_z500_window(ds, t0, t1):
    from airwie.era5_io import read_daily_z500_coarse
    zs, ts, lat, lon = [], [], None, None
    for yr in range(pd.Timestamp(t0).year, pd.Timestamp(t1).year + 1):
        z, t, lat, lon = read_daily_z500_coarse(ds, yr)
        zs.append(z); ts.append(t)
    z = np.concatenate(zs); times = ts[0].append(ts[1:]) if len(ts) > 1 else ts[0]
    keep = np.asarray((times >= pd.Timestamp(t0)) & (times <= pd.Timestamp(t1)))
    return z[keep], times[keep], lat, lon


def build_clim(ds, conf):
    """Build the Z500 day-of-year climatology over the configured clim_years (the expensive step)."""
    from airwie.era5_io import read_daily_z500_coarse
    y0, y1 = conf.get("blocking", {}).get("clim_years", (1991, 2020))
    zs, ts, lat, lon = [], [], None, None
    for yr in range(y0, y1 + 1):
        z, t, lat, lon = read_daily_z500_coarse(ds, yr)
        zs.append(z); ts.append(t)
    z = np.concatenate(zs); times = ts[0].append(ts[1:]) if len(ts) > 1 else ts[0]
    return build_climatology(z, times, lat, cfgmod.block_cfg_from(conf)), (lat, lon)


def _detect_over_window(ds, win0, win1, cfg):
    from airwie.era5_io import read_step_fields
    times = pd.DatetimeIndex(ds["time"].values)
    sel = times[(times >= win0) & (times <= win1) & (times.hour % cfg["step_hours"] == 0)]
    frames = []
    for t in sel:
        fields, grid = read_step_fields(ds, t, cfg)
        frames.append(detect_candidates(fields, grid, t, cfg))
    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    cands = pd.concat(frames, ignore_index=True)
    tracks = link_tracks(cands, cfg)
    return summarize_tracks(tracks, cfg)


def _match_track(ref, pts, storms, cfg, match_km, min_frac):
    """Best ERA5-detected storm matching the reference track (>= min_frac of ref points within match_km)."""
    if len(storms) == 0:
        return None, 0.0
    best, best_frac = None, 0.0
    ref6 = ref[pd.DatetimeIndex(ref["time"]).hour % cfg["step_hours"] == 0]
    if len(ref6) == 0:
        ref6 = ref
    # round both sides to the hour so clean IBTrACS times and (possibly jittered) ERA5-derived
    # candidate times merge reliably
    ref6 = ref6.assign(time=pd.DatetimeIndex(ref6["time"]).round("h"))
    for tid, g in pts.groupby("track_id"):
        g = g.assign(time=pd.DatetimeIndex(g["time"]).round("h"))
        m = ref6.merge(g[["time", "lat", "lon"]], on="time", suffixes=("", "_d"))
        if len(m) == 0:
            continue
        hit = (haversine_km(m["lat"], m["lon"], m["lat_d"], m["lon_d"]) <= match_km).mean()
        frac = hit * len(m) / max(len(ref6), 1)
        if frac > best_frac:
            best, best_frac = tid, float(frac)
    if best is not None and best_frac >= min_frac:
        return storms[storms["track_id"] == best].iloc[0], best_frac
    return None, best_frac


def baseline_for_storm(ds, key, conf, clim, blk_grid=None, ref_track=None, ibtracs_path=None):
    """Compute the baseline diagnostics for one storm. Returns a dict (one comparison-table row)."""
    from airwie.era5_io import read_steering_inputs
    cfg, bcfg = cfgmod.tc_cfg_from(conf), cfgmod.block_cfg_from(conf)
    spec = REFERENCE_STORMS[key]
    notes = []
    if ref_track is None:
        ref_track = load_reference_track(ibtracs_path, key)
    ref_track = ref_track.sort_values("time").reset_index(drop=True)
    t0, t1 = ref_track["time"].min(), ref_track["time"].max()
    pad = pd.Timedelta(days=bcfg["buffer_days"] + 2)
    win0, win1 = t0 - pad, t1 + pad

    # --- TC detection over the window, matched to the observed track ---
    pts, storms = _detect_over_window(ds, win0, win1, cfg)
    match, frac = _match_track(ref_track, pts, storms, cfg,
                               conf.get("validation", {}).get("match_km", 300.0),
                               conf.get("validation", {}).get("min_match_frac", 0.5))
    tc_detected = match is not None

    # --- blocking over the window (anomaly vs the prebuilt climatology) ---
    zw, tw, lat, lon = _read_daily_z500_window(ds, win0, win1)
    zscore = standardised_anomaly(zw, tw, lat, clim, bcfg)
    events, block_ids = detect_blocks(zscore, tw, lat, lon, bcfg)

    # --- steering on the OBSERVED track (so the diagnostic exists even if detection missed) ---
    ref6 = ref_track[pd.DatetimeIndex(ref_track["time"]).hour % cfg["step_hours"] == 0].copy()
    if len(ref6) < 2:
        ref6 = ref_track.copy()
    spd = []
    for _, p in ref6.iterrows():
        arrs, wg, lon_w = read_steering_inputs(ds, p["time"], p["lat"], p["lon"])
        u, v = steering_from_fields(arrs["u850"], arrs["v850"], arrs["u200"], arrs["v200"], wg, p["lat"], lon_w, bcfg)
        spd.append(float(np.hypot(u, v)))
    ref6 = ref6.assign(steer_speed_ms=spd)
    res = assess_compound(ref6, block_ids, tw, lat, lon, cfg["step_hours"], bcfg)

    nearest = events[events["block_id"] == res["nearest_block_id"]] if len(events) else events
    return {
        "storm": spec["name"], "year": spec["season"], "sid": ref_track["sid"].iloc[0],
        "expected_signature": spec["expected"],
        "tc_detected": tc_detected, "tc_match_frac": round(frac, 3),
        "era5_vmax_kt": round(float(match["era5_vmax_kt"]), 1) if tc_detected else np.nan,
        "era5_min_mslp_hpa": round(float(match["era5_min_mslp_hpa"]), 1) if tc_detected else np.nan,
        "era5_category": int(match["era5_category"]) if tc_detected else np.nan,
        "blocking_detected": bool(res["block_overlap_steps"] > 0),
        "nearest_block_days": int(nearest["duration_days"].iloc[0]) if len(nearest) else 0,
        "min_block_dist_km": round(res["min_block_dist_km"], 0) if np.isfinite(res["min_block_dist_km"]) else np.nan,
        "max_block_zscore": round(float(nearest["max_zscore"].iloc[0]), 2) if len(nearest) and "max_zscore" in nearest else np.nan,
        "weak_steering_met": bool(res["stall_only"]),
        "stall_hours": int(res["stall_hours"]), "min_steering_ms": round(float(min(spd)), 2) if spd else np.nan,
        "compound_met": bool(res["compound"]), "compound_steps": int(res["compound_steps"]),
        "buffered_block_days": int(res["buffered_block_days"]),
        "notes": ";".join(notes) + f" (match={ref_track.attrs.get('match_how', '?')})",
    }


def write_outputs(df, out_dir, dry_run, conf_source):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df = df.reindex(columns=COMPARISON_COLUMNS)
    df.to_csv(out / "historical_event_comparison.csv", index=False)
    _write_report(df, out / "report.md", dry_run, conf_source)
    return out


def _fmt_storm_block(df):
    lines = []
    for _, r in df.iterrows():
        lines.append(f"### {r['storm']} ({int(r['year'])}) — expected: {r['expected_signature']}\n")
        if str(r.get("tc_detected")) == PENDING:
            lines.append("- All detector columns: **pending the ERA5 run** (dry run).\n")
        else:
            lines.append(
                f"- TC detected by tracker: **{r['tc_detected']}** (match frac {r['tc_match_frac']}); "
                f"ERA5 Vmax {r['era5_vmax_kt']} kt / MSLP {r['era5_min_mslp_hpa']} hPa / Cat {r['era5_category']}\n"
                f"- Block nearby: **{r['blocking_detected']}** (nearest block {r['nearest_block_days']} d, "
                f"min dist {r['min_block_dist_km']} km, max z {r['max_block_zscore']})\n"
                f"- Weak-steering (stall) met: **{r['weak_steering_met']}** "
                f"(stall {r['stall_hours']} h, min steering {r['min_steering_ms']} m/s)\n"
                f"- Existing compound criterion met: **{r['compound_met']}** "
                f"(compound steps {r['compound_steps']}, buffered block days {r['buffered_block_days']})\n")
    return "\n".join(lines)


def _write_report(df, path, dry_run, conf_source):
    head = "# Baseline historical-event comparison (Checkpoint 2)\n\n"
    if dry_run:
        head += ("> **DRY RUN.** This table lists the real, documented storm identifiers only. Every "
                 "detector column is `pending_era5_run`: the baseline detector has not been executed "
                 "because ERA5 was not available in this environment. Run the full command (see "
                 "`scripts/run_baseline.py`) on a GCS-reachable machine with an IBTrACS netCDF to fill them.\n\n")
    head += (f"Config: `{conf_source}`. Detector thresholds are the **unchanged** defaults "
             "(`configs/default.yaml`) — nothing is tuned to make Harvey/Sandy pass (AIRWIE principle 1).\n\n"
             "**Method note.** `tc_detected` is whether the ERA5 tracker found a storm matching the IBTrACS "
             "track (>=50% of points within 300 km). Blocking, weak-steering and compound are evaluated on "
             "the **observed IBTrACS track**, so they are reported even when the tracker misses the storm. "
             "The weak-steering criterion equates low steering speed with stalling and the 2000 km radius is "
             "a search criterion, not proof of coupling — both are revisited at Checkpoints 3–4.\n\n")
    tbl = df.reindex(columns=COMPARISON_COLUMNS).to_markdown(index=False)
    body = ("## Comparison table\n\n" + tbl + "\n\n## Per-storm detail\n\n" + _fmt_storm_block(df) +
            "\n## Interpretation checklist (to complete once the ERA5 run is in)\n\n"
            "- Does Harvey show the stall-associated western-US high pattern?\n"
            "- Does Sandy show the N Atlantic/Greenland block and the westward deflection?\n"
            "- Does Allison resemble Harvey's mechanism?\n"
            "- Does Ike give a useful contrasting (fast-mover) regime?\n"
            "- Which conclusions are robust vs threshold-sensitive?\n")
    with open(path, "w") as fh:
        fh.write(head + body)


def main(argv=None):
    ap = argparse.ArgumentParser(description="AIRWIE Checkpoint-2 baseline experiment")
    ap.add_argument("--ibtracs", default=None, help="IBTrACS netCDF path (required unless --dry-run)")
    ap.add_argument("--out", default="results/baseline")
    ap.add_argument("--config", default=None)
    ap.add_argument("--storms", nargs="+", default=list(REFERENCE_STORMS), choices=list(REFERENCE_STORMS))
    ap.add_argument("--dry-run", action="store_true", help="emit the storm-identifier table with detector columns pending")
    a = ap.parse_args(argv)
    conf = cfgmod.load_config(a.config)

    if a.dry_run:
        ref = reference_summary_frame().set_index("key").loc[a.storms].reset_index()
        rows = []
        for _, r in ref.iterrows():
            row = {c: PENDING for c in COMPARISON_COLUMNS}
            row.update(storm=r["name"], year=r["season"], sid=r["sid"], expected_signature=r["expected_signature"],
                       notes="dry run — no ERA5")
            rows.append(row)
        write_outputs(pd.DataFrame(rows), a.out, True, conf.get("_source", "default"))
        print(f"[baseline] dry-run table written to {a.out}/")
        return

    if not a.ibtracs:
        ap.error("--ibtracs is required unless --dry-run")
    from airwie.era5_io import open_era5
    ds = open_era5()
    clim, _ = build_clim(ds, conf)
    rows = [baseline_for_storm(ds, k, conf, clim, ibtracs_path=a.ibtracs) for k in a.storms]
    write_outputs(pd.DataFrame(rows), a.out, False, conf.get("_source", "default"))
    cfgmod.record_provenance(conf, a.out, extra=dict(experiment="baseline", storms=a.storms, ibtracs=a.ibtracs))
    print(f"[baseline] wrote {a.out}/historical_event_comparison.csv and report.md")


if __name__ == "__main__":
    main()
