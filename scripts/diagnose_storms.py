# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
AIRWIE baseline diagnostics (plan Tasks 1-4). For each storm, with the UNCHANGED detector, produce:
  * <storm>_per_timestep.csv  -- IBTrACS state, nearest ERA5 candidate + first failing gate,
                                 steering (u,v,|V|), observed translation speed, nearest block.
  * <storm>_blocks.csv        -- detected blocking objects + min TC-block distance / proximity days.
  * <storm>_track_map.png     -- IBTrACS track, ERA5 detections, block footprint.
  * <storm>_timeseries.png    -- steering components/magnitude, translation speed, 2 m/s line, stalls.
  * report.md                 -- answers to the Task-4 questions, from the computed numbers.

Runs where ERA5 (GCS) is reachable. Example:
  python scripts/diagnose_storms.py --ibtracs IBTrACS.since1980.v04r01.nc --out results/diagnostics
Plots use plain matplotlib (no cartopy needed).
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_baseline as rb  # noqa: E402

from airwie import config as cfgmod  # noqa: E402
from airwie import diagnostics as dg  # noqa: E402
from airwie import interaction  # noqa: E402
from airwie.blocking_tracker import detect_blocks  # noqa: E402
from airwie.blocking_tracker import standardised_anomaly
from airwie.reference_tracks import REFERENCE_STORMS  # noqa: E402
from airwie.reference_tracks import load_reference_track
from airwie.tc_motion import max_duration_below  # noqa: E402

STALL_THRESHOLDS_KMH = [2.0, 5.0, 8.0]


def storm_window(ref, bcfg):
    pad = pd.Timedelta(days=bcfg["buffer_days"] + 2)
    return ref["time"].min() - pad, ref["time"].max() + pad


def blocks_for_window(ds, win0, win1, conf, clim):
    bcfg = cfgmod.block_cfg_from(conf)
    zw, tw, lat, lon = rb._read_daily_z500_window(ds, win0, win1)
    zscore = standardised_anomaly(zw, tw, lat, clim, bcfg)
    events, block_ids = detect_blocks(zscore, tw, lat, lon, bcfg)
    return events, block_ids, tw, lat, lon, zscore


def make_track_map(key, ref, pts_det, block_ids, tw, blk_lat, blk_lon, perts, out):
    plt.rcdefaults()
    fig, ax = plt.subplots(figsize=(9, 6))
    # block footprint: union of active block cells over the window
    if block_ids is not None and block_ids.size:
        foot = (block_ids > 0).any(axis=0)
        if foot.any():
            LO, LA = np.meshgrid(blk_lon, blk_lat)
            ax.contourf(np.where(LO > 180, LO - 360, LO), LA, foot.astype(float), levels=[0.5, 1.5],
                        colors=["#b0c4de"], alpha=0.5)
    ax.plot(ref["lon"], ref["lat"], "-", color="C0", lw=2, label="IBTrACS track", zorder=3)
    det = perts[perts["detected"]]
    miss = perts[~perts["detected"]]
    ax.scatter(miss["ib_lon"], miss["ib_lat"], c="C3", s=22, label="obs pt: not detected", zorder=4)
    ax.scatter(det["ib_lon"], det["ib_lat"], c="C2", s=22, label="obs pt: detected", zorder=4)
    if pts_det is not None and len(pts_det):
        ax.scatter(pts_det["lon"], pts_det["lat"], marker="x", c="k", s=18, label="ERA5 detections", zorder=5)
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_title(f"{REFERENCE_STORMS[key]['name']} {REFERENCE_STORMS[key]['season']}: "
                 f"IBTrACS track, ERA5 detections, block footprint")
    ax.grid(True, ls=":", alpha=0.5); ax.legend(fontsize=8, loc="best")
    fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig)


def make_timeseries(key, perts, out):
    """Consistent-unit (m/s) comparison of environmental steering and TC translation, plus residual."""
    plt.rcdefaults()
    t = pd.DatetimeIndex(perts["time"])
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 10), sharex=True)

    # (1) magnitudes in m/s + the translation-based stall thresholds (converted to m/s)
    ax1.plot(t, perts["steer_mag_ms"], color="C0", lw=2, label="|environmental steering|")
    ax1.plot(t, perts["trans_mag_ms"], color="C4", lw=2, label="|TC translation|")
    for thr in STALL_THRESHOLDS_KMH:
        ax1.axhline(thr / 3.6, color="gray", ls=":", lw=1)
    ax1.text(t[0], 8.0 / 3.6 + 0.1, "2/5/8 km/h stall lines", fontsize=7, color="gray")
    ax1.set_ylabel("speed (m/s)"); ax1.grid(True, ls=":", alpha=0.5); ax1.legend(fontsize=8, ncol=2)
    ax1.set_title(f"{REFERENCE_STORMS[key]['name']} {REFERENCE_STORMS[key]['season']}: "
                  f"environmental steering vs TC translation (m/s)")

    # (2) zonal and meridional components, steering vs translation
    ax2.plot(t, perts["steer_u_ms"], color="C0", label="steer u (zonal)")
    ax2.plot(t, perts["trans_u_ms"], color="C0", ls="--", label="trans u")
    ax2.plot(t, perts["steer_v_ms"], color="C1", label="steer v (merid.)")
    ax2.plot(t, perts["trans_v_ms"], color="C1", ls="--", label="trans v")
    ax2.axhline(0, color="k", lw=0.6)
    ax2.set_ylabel("component (m/s)"); ax2.grid(True, ls=":", alpha=0.5); ax2.legend(fontsize=8, ncol=2)

    # (3) steering-minus-translation residual magnitude (consistency check)
    ax3.plot(t, perts["steer_trans_residual_ms"], color="C3", lw=2, label="|steering - translation| residual")
    ax3.axhline(2.0, color="gray", ls="--", lw=1, label="~beta-drift scale (2 m/s)")
    ax3.set_ylabel("residual (m/s)"); ax3.set_xlabel("time"); ax3.grid(True, ls=":", alpha=0.5)
    ax3.legend(fontsize=8)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig)


def make_block_maps(key, ref, zscore, block_ids, tw, blk_lat, blk_lon, perts, out):
    """
    Time-SPECIFIC regional Z500 standardised-anomaly + blocking maps on the physically important days
    (do NOT aggregate unrelated blocks across the whole window). Days chosen: min TC translation
    (stall), max |track bearing change| (deflection), and closest TC-block approach -- deduplicated.
    """
    plt.rcdefaults()
    tw = pd.DatetimeIndex(tw)
    from airwie.tc_motion import track_deflection
    dfl = track_deflection(ref)
    key_times = []
    if perts["trans_mag_ms"].notna().any():
        key_times.append(("min translation (stall)", perts.loc[perts["trans_mag_ms"].idxmin(), "time"]))
    if dfl["abs_bearing_change"].notna().any():
        key_times.append(("max deflection", dfl.loc[dfl["abs_bearing_change"].idxmax(), "time"]))
    if perts["block_dist_km"].notna().any():
        key_times.append(("closest block", perts.loc[perts["block_dist_km"].idxmin(), "time"]))
    seen, panels = set(), []
    for lbl, tt in key_times:
        di = int(np.argmin(np.abs(tw.values - np.datetime64(pd.Timestamp(tt).normalize() + pd.Timedelta(hours=12)))))
        if di in seen:
            continue
        seen.add(di); panels.append((lbl, tt, di))
    if not panels:
        return
    LO, LA = np.meshgrid(np.where(blk_lon > 180, blk_lon - 360, blk_lon), blk_lat)
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5), squeeze=False)
    for ax, (lbl, tt, di) in zip(axes[0], panels):
        pm = ax.contourf(LO, LA, zscore[di], levels=np.linspace(-4, 4, 17), cmap="RdBu_r", extend="both")
        active = block_ids[di] > 0
        if active.any():
            ax.contour(LO, LA, active.astype(float), levels=[0.5], colors="k", linewidths=1.5)
        tcp = ref[pd.DatetimeIndex(ref["time"]).normalize() == pd.Timestamp(tt).normalize()]
        ax.plot(ref["lon"], ref["lat"], "-", color="0.4", lw=1)
        if len(tcp):
            ax.plot(tcp["lon"].iloc[0], tcp["lat"].iloc[0], "k*", ms=16)
        c = ref[ref["time"] == tt] if (ref["time"] == tt).any() else tcp
        if len(c):
            lon0, lat0 = float(c["lon"].iloc[0]), float(c["lat"].iloc[0])
            ax.set_xlim(lon0 - 40, lon0 + 40); ax.set_ylim(max(lat0 - 30, -5), min(lat0 + 30, 85))
        ax.set_title(f"{lbl}\n{pd.Timestamp(tt).strftime('%Y-%m-%d %HZ')}", fontsize=9)
        ax.set_xlabel("lon"); ax.grid(True, ls=":", alpha=0.4)
    axes[0][0].set_ylabel("lat")
    fig.colorbar(pm, ax=axes[0].tolist(), shrink=0.8, label="Z500 standardised anomaly (sigma); black = block")
    fig.suptitle(f"{REFERENCE_STORMS[key]['name']} {REFERENCE_STORMS[key]['season']}: "
                 f"regional Z500 anomaly + blocking on key days (star = TC)", fontsize=11)
    fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)


def make_consistency_plot(key, perts, cls, out):
    """S-parallel (anomaly vs expected motion), block-anomaly dynamical consistency, and translation."""
    plt.rcdefaults()
    t = pd.DatetimeIndex(perts["time"])
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    ax1.plot(t, perts["s_parallel_clim_ms"], color="C0", lw=2, label="S∥ onto clim-steering dir")
    if "s_parallel_preint_ms" in perts:
        ax1.plot(t, perts["s_parallel_preint_ms"], color="C1", lw=1.2, ls="--", label="S∥ onto pre-interaction dir")
    ax1.axhline(0, color="k", lw=0.6); ax1.axhline(-3, color="gray", ls=":", lw=1)
    ax1.set_ylabel("S∥ (m/s)  (neg = opposing)"); ax1.grid(True, ls=":", alpha=0.5); ax1.legend(fontsize=8)
    lab = cls.get("label", "") if cls else ""
    ax1.set_title(f"{REFERENCE_STORMS[key]['name']} {REFERENCE_STORMS[key]['season']}: interaction — {lab}")
    if "dyn_consistency_cos" in perts:
        ax2.plot(t, perts["dyn_consistency_cos"], color="C2", lw=2, label="block–anomaly consistency (cos)")
        ax2.axhline(0.5, color="gray", ls=":", lw=1, label="consistency threshold 0.5")
        ax2.axhline(0, color="k", lw=0.6)
    ax2.set_ylim(-1.05, 1.05); ax2.set_ylabel("cos(anomaly, block flow)")
    ax2.grid(True, ls=":", alpha=0.5); ax2.legend(fontsize=8)
    ax3.plot(t, perts["trans_speed_kmh"], color="C4", lw=2, label="translation (km/h)")
    for thr in STALL_THRESHOLDS_KMH:
        ax3.axhline(thr, color="gray", ls=":", lw=1)
    ax3.set_ylabel("translation (km/h)"); ax3.set_xlabel("time"); ax3.grid(True, ls=":", alpha=0.5); ax3.legend(fontsize=8)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig)


def diagnose_one(ds, key, conf, clim, ibtracs, outdir, anomaly=True):
    cfg, bcfg = cfgmod.tc_cfg_from(conf), cfgmod.block_cfg_from(conf)
    ref = load_reference_track(ibtracs, key)
    win0, win1 = storm_window(ref, bcfg)
    events, block_ids, tw, blk_lat, blk_lon, zscore = blocks_for_window(ds, win0, win1, conf, clim)
    pts_det, _ = rb._detect_over_window(ds, win0, win1, cfg)

    perts = dg.per_timestep_diagnostics(ds, ref, cfg, bcfg, block_ids, tw, blk_lat, blk_lon, cfg["step_hours"],
                                        anomaly=anomaly, clim_years=tuple(conf["blocking"]["clim_years"]))
    if anomaly:
        perts = interaction.add_block_consistency(perts, events)   # block geometry vs steering anomaly
    perts.to_csv(outdir / f"{key}_per_timestep.csv", index=False)
    blocks = dg.block_object_summary(events, block_ids, tw, blk_lat, blk_lon, ref, bcfg["block_radius_km"])
    blocks.to_csv(outdir / f"{key}_blocks.csv", index=False)
    cls = interaction.classify_storm(perts, cfgmod.interaction_cfg_from(conf)) if anomaly else {}
    make_track_map(key, ref, pts_det, block_ids, tw, blk_lat, blk_lon, perts, outdir / f"{key}_track_map.png")
    make_timeseries(key, perts, outdir / f"{key}_timeseries.png")
    make_block_maps(key, ref, zscore, block_ids, tw, blk_lat, blk_lon, perts, outdir / f"{key}_block_maps.png")
    if anomaly:
        make_consistency_plot(key, perts, cls, outdir / f"{key}_interaction.png")

    det_frac = float(perts["detected"].mean())
    fail_counts = perts.loc[~perts["detected"], "first_fail"].value_counts().to_dict()
    steer_dur = max_duration_below(perts["steer_mag_ms"], perts["time"], bcfg["stall_steer_ms"])
    trans_dur2 = max_duration_below(perts["trans_speed_kmh"], perts["time"], 2.0)
    trans_dur8 = max_duration_below(perts["trans_speed_kmh"], perts["time"], 8.0)
    resid_med = float(perts["steer_trans_residual_ms"].median())
    s_par_min = float(perts["s_parallel_clim_ms"].min()) if "s_parallel_clim_ms" in perts else np.nan
    return dict(
        key=key, name=REFERENCE_STORMS[key]["name"], season=REFERENCE_STORMS[key]["season"],
        expected=REFERENCE_STORMS[key]["expected"], n_points=len(perts), detected_frac=round(det_frac, 3),
        fail_breakdown=fail_counts, n_blocks=0 if blocks is None else len(blocks),
        min_steer_ms=round(float(perts["steer_mag_ms"].min()), 2),
        max_weak_steer_hours=round(steer_dur[0], 1),
        min_trans_kmh=round(float(np.nanmin(perts["trans_speed_kmh"])), 2) if perts["trans_speed_kmh"].notna().any() else np.nan,
        max_stall_le2_hours=round(trans_dur2[0], 1), max_stall_le8_hours=round(trans_dur8[0], 1),
        min_block_km=round(float(perts["block_dist_km"].min()), 0) if perts["block_dist_km"].notna().any() else np.nan,
        median_steer_trans_residual_ms=round(resid_med, 2),
        min_s_parallel_clim_ms=round(s_par_min, 2) if np.isfinite(s_par_min) else np.nan,
        classification=cls,
    )


def write_report(summaries, out):
    L = ["# Baseline diagnostic report (AIRWIE Tasks 1-4, revised)\n",
         "Unchanged detector thresholds (`configs/default.yaml`). TC motion uses the **IBTrACS** track as "
         "the primary reference and ERA5 only for the circulation fields; `detected` is the instrumented "
         "ERA5 detector reported separately. No thresholds changed.\n",
         "**Steering–translation consistency (the prerequisite check):** `median residual` is the median "
         "|environmental steering − observed translation| in m/s. A value of order the beta drift (~1–2 m/s) "
         "means the diagnosed steering is consistent with the observed motion, validating the steering "
         "fields before any anomaly interpretation.\n",
         "## Summary\n",
         "| storm | pts | detected frac | first-fail | blocks | min translation (km/h) | max stall (h ≤8 km/h) | median steer−trans resid (m/s) | min S∥,clim (m/s) | min TC-block (km) |",
         "|---|--:|--:|---|--:|--:|--:|--:|--:|--:|"]
    for s in summaries:
        fb = ", ".join(f"{k}:{v}" for k, v in s["fail_breakdown"].items()) or "(all detected)"
        L.append(f"| {s['name']} {s['season']} | {s['n_points']} | {s['detected_frac']} | {fb} | {s['n_blocks']} | "
                 f"{s['min_trans_kmh']} | {s['max_stall_le8_hours']} | {s.get('median_steer_trans_residual_ms')} | "
                 f"{s.get('min_s_parallel_clim_ms')} | {s['min_block_km']} |")

    if any(s.get("classification") for s in summaries):
        L.append("\n## Checkpoint-3 interaction classification\n")
        L.append("Proximity (2000 km) is screening only; coupling requires the steering anomaly to be "
                 "dynamically consistent with the block's anticyclonic circulation. Thresholds are "
                 "provisional (`configs/default.yaml` → `interaction`); continuous values are shown so they "
                 "can be revised.\n")
        L.append("| storm | label | block nearby | anomaly present (max m/s) | opposing (min S∥) | stall (h) | deflection (deg) | consistent (cos) |")
        L.append("|---|---|---|--:|--:|--:|--:|--:|")
        for s in summaries:
            c = s.get("classification") or {}
            if not c:
                continue
            L.append(f"| {s['name']} {s['season']} | {c.get('label')} | {c.get('block_nearby')} "
                     f"({c.get('min_block_dist_km')} km) | {c.get('steering_anomaly_present')} ({c.get('max_anomaly_ms')}) | "
                     f"{c.get('opposing_steering')} ({c.get('min_s_parallel_clim_ms')}) | "
                     f"{c.get('stall')} ({c.get('max_stall_hours')}) | {c.get('deflection')} ({c.get('max_deflection_deg')}) | "
                     f"{c.get('dynamically_consistent')} ({c.get('consistency_cos_median')}) |")
    L.append("\n## Task-4 questions\n")
    byk = {s["key"]: s for s in summaries}
    if "harvey" in byk:
        h = byk["harvey"]
        L.append(f"**1. Does the tracker identify Harvey during its Texas stall?** Detected fraction "
                 f"{h['detected_frac']} overall; first-failing gates: {h['fail_breakdown']}. See "
                 f"`harvey_per_timestep.csv` for the exact synoptic times the detector drops (compare the "
                 f"stall window to the full lifetime).")
    if "allison" in byk:
        a = byk["allison"]
        L.append(f"**2. Why does the tracker miss Allison?** Detected fraction {a['detected_frac']}; "
                 f"first-failing gates: {a['fail_breakdown']}. If `wind`/`warm_core` dominate, Allison is "
                 f"rejected as a weak/shallow system (expected for a TS that never organised), not a bug.")
    if "sandy" in byk:
        s = byk["sandy"]
        L.append(f"**3. Does the block near Sandy match its westward turn?** {s['n_blocks']} block object(s); "
                 f"min TC-block {s['min_block_km']} km. Check `sandy_blocks.csv` centroid (expect N Atlantic/"
                 f"Greenland) and `sandy_track_map.png` for whether the block sits poleward/east of the turn.")
    if "ike" in byk:
        i = byk["ike"]
        L.append(f"**4. Why is Ike flagged as having nearby blocking despite being the fast mover?** "
                 f"min TC-block {i['min_block_km']} km, but max stall (<=8 km/h) only {i['max_stall_le8_hours']} h. "
                 f"Proximity is a search criterion, not coupling — see `ike_blocks.csv`.")
    L.append("**5. Is weak-steering failing on persistence, direction, or the steering-vs-translation gap?** "
             "Compare, per storm, `max weak-steer (<=2 m/s)` against `max stall (<=8 km/h)` in the table: where "
             "a storm stalls (low translation) but |steering| stays above 2 m/s, the criterion is failing on the "
             "steering!=translation conceptual gap, not persistence. The 2 m/s magnitude bar is the likely cause.")
    L.append("**6. Data-processing / indexing errors?** See the delivered bug list; the per-timestep CSV exposes "
             "any NaN steering (empty disc / over-land) and whether low-steering runs are broken by time gaps.")
    with open(out / "report.md", "w") as fh:
        fh.write("\n\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="AIRWIE baseline diagnostics (Tasks 1-4)")
    ap.add_argument("--ibtracs", required=True)
    ap.add_argument("--out", default="results/diagnostics")
    ap.add_argument("--config", default=None)
    ap.add_argument("--storms", nargs="+", default=list(REFERENCE_STORMS), choices=list(REFERENCE_STORMS))
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    conf = cfgmod.load_config(a.config)
    from airwie.era5_io import open_era5
    ds = open_era5()
    clim, _ = rb.build_clim(ds, conf)
    summaries = [diagnose_one(ds, k, conf, clim, a.ibtracs, out) for k in a.storms]
    write_report(summaries, out)
    cfgmod.record_provenance(conf, out, extra=dict(experiment="diagnostics", storms=a.storms))
    print(f"[diagnostics] wrote per-storm CSVs/plots and report.md to {out}/")


if __name__ == "__main__":
    main()
