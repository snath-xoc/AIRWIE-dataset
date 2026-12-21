# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Diagnose WHY a pending storm passes motion + steering + persistent-blocking yet gets interaction_hours=0.

For each requested storm (default: Harvey 2017228N14314, Sandy 2012296N14283) this reproduces the EXACT
blocking enrichment (same full-year Z500 block detection, same cached climatology) and then writes, per
6-hourly track point, every component of the interaction test SEPARATELY:

    time, tc_lat, tc_lon, trans_speed_kmh, sustained_deflection_deg,
    block_active (any active block that day), tc_block_dist_km, within_radius (<= block_radius_km),
    block_id_at_point, is_dominant_block, steering_anomaly_ms, anomaly_present,
    unusual_motion, stall_point, deflection_point, dyn_consistency_cos,
    interaction_dominant  (current gate: near DOMINANT block & anomaly & unusual),
    interaction_anyblock  (relaxed: near ANY qualifying block & anomaly & unusual)

The `interaction_dominant` vs `interaction_anyblock` comparison is the decisive test:
  * if `anyblock` qualifies (>= min_interaction_hours) but `dominant` does not, the failure is an
    IMPLEMENTATION limitation -- the test is tied to the single most-frequent block (enrich_storm line
    `near_dom = near & (bid == dom)`), not to the block contemporaneous with the unusual motion;
  * if NEITHER qualifies, the failure is PHYSICAL/DETECTION -- the qualifying block is simply not near
    (within radius) while the storm is stalling/turning, or the relevant ridge is not detected as a
    persistent block at that time.

It also writes regional maps (Z500 anomaly + block footprint + TC position + steering-anomaly vectors)
for the key dates, and a short per-storm report.md. NOTHING is accepted and NO threshold is changed;
this only measures. Runs where ERA5 (GCS) is reachable. It reuses the cached climatology written by
scripts/airwie_blocking_enrichment.py (results/airwie/by_year_blocking/z500_clim.npz) if present.

  python scripts/airwie_interaction_diagnose.py --reference results/airwie/reference_snapshot.csv \
      --out results/airwie/diagnose_interaction
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from airwie import airwie_pipeline as ap  # noqa: E402
from airwie import blocking_enrichment as be  # noqa: E402
from airwie import config as cfgmod  # noqa: E402
from airwie import era5_io  # noqa: E402
from airwie.blocking_tracker import build_climatology  # noqa: E402
from airwie.blocking_tracker import detect_blocks, standardised_anomaly
from airwie.interaction import dynamical_consistency  # noqa: E402
from airwie.tc_motion import sustained_track_deflection  # noqa: E402
from airwie.tc_motion import translation_velocity

STORMS = {"2017228N14314": "Harvey (2017)", "2012296N14283": "Sandy (2012)"}


def _log(m):
    print(f"[diag] {m}", flush=True)


def load_climatology(out_root, ds, clim_years, bcfg, coarse_deg):
    cache = Path(out_root).parent / "by_year_blocking" / "z500_clim.npz"
    if cache.exists():
        _log(f"loading cached climatology {cache}")
        d = np.load(cache)
        return dict(mean=d["mean"], std=d["std"])
    _log(f"no cached climatology; building {clim_years[0]}-{clim_years[1]} (slow)")
    zs, ts, lat = [], [], None
    for y in range(int(clim_years[0]), int(clim_years[1]) + 1):
        z, t, la, _ = era5_io.read_daily_z500_coarse(ds, y, target_deg=coarse_deg)
        zs.append(z); ts.append(pd.DatetimeIndex(t)); lat = la
    z = np.concatenate(zs); t = ts[0].append(ts[1:]) if len(ts) > 1 else ts[0]
    return build_climatology(z, t, lat, bcfg)


def _wrap180(lon):
    return np.where(np.asarray(lon) > 180, np.asarray(lon) - 360, np.asarray(lon))


def diagnose_storm(sid, name, ref, ds, clim, bcfg, icfg, coarse_deg, out):
    g = ref[ref["sid"] == sid]
    if len(g) < 3:
        _log(f"{name}: <3 points, skipping"); return None
    season = int(g["season"].iloc[0]); basin = g["basin"].iloc[0]
    g6, mo = ap.storm_motion(g, icfg)
    mv = translation_velocity(g6)
    sdf = sustained_track_deflection(g6.rename(columns={"lat": "lat", "lon": "lon"}),
                                     window_hours=icfg["deflection_window_hours"],
                                     min_speed_kmh=icfg["deflection_min_speed_kmh"])
    anom = ap.steering_anomaly_series(g6, ref, icfg, sid, season, basin)

    # EXACT reproduction of the enrichment: detect blocks over the full storm-year
    z, tw, blat, blon = era5_io.read_daily_z500_coarse(ds, season, target_deg=coarse_deg)
    zscore = standardised_anomaly(z, tw, blat, clim, bcfg)
    events, block_ids = detect_blocks(zscore, tw, blat, blon, bcfg)
    dist, bid, near = be.associate_blocks_to_track(g6, block_ids, tw, blat, blon, icfg["block_radius_km"])
    dom, _attr = be._dominant_block(bid, near, events)

    speed = mv["trans_speed_kmh"].to_numpy()
    sust = sdf["sustained_deflection_deg"].to_numpy()
    unusual = g6["unusual_motion"].to_numpy()
    stall_pt = speed <= icfg["stall_speed_kmh"]
    defl_pt = np.nan_to_num(sust, nan=0.0) >= icfg["deflection_deg"]
    present = anom["present"].to_numpy()
    anom_mag = anom["anom_mag_ms"].to_numpy()

    tp = pd.DatetimeIndex(g6["time"]).normalize()
    bdates = pd.DatetimeIndex(tw).normalize()
    block_active = np.array([bool((block_ids[int(np.argmin(np.abs(bdates.values - np.datetime64(d))))] > 0).any())
                             for d in tp])
    cen = {int(r["block_id"]): (float(r["centroid_lat"]), float(r["centroid_lon"]))
           for _, r in events.iterrows()} if len(events) else {}
    au, av = anom["anom_u_ms"].to_numpy(), anom["anom_v_ms"].to_numpy()
    cons = []
    for i in range(len(g6)):
        b = int(bid[i])
        if b in cen and np.isfinite(au[i]):
            cons.append(round(dynamical_consistency(float(g6["lat"].iloc[i]), float(g6["lon"].iloc[i]),
                                                    cen[b][0], cen[b][1], au[i], av[i]), 3))
        else:
            cons.append(np.nan)

    is_dom = (bid == dom) & (bid > 0)
    near_dom = near & is_dom
    inter_dom = near_dom & present & unusual
    inter_any = near & present & unusual
    h_dom, d0, d1 = be.max_true_duration(inter_dom, g6["time"])
    h_any, a0, a1 = be.max_true_duration(inter_any, g6["time"])

    tab = pd.DataFrame(dict(
        time=pd.DatetimeIndex(g6["time"]), tc_lat=g6["lat"].to_numpy(), tc_lon=g6["lon"].to_numpy(),
        trans_speed_kmh=np.round(speed, 2), sustained_deflection_deg=np.round(sust, 1),
        block_active=block_active, tc_block_dist_km=np.round(dist, 0), within_radius=near,
        block_id_at_point=bid, is_dominant_block=is_dom,
        steering_anomaly_ms=np.round(anom_mag, 2), anomaly_present=present,
        unusual_motion=unusual, stall_point=stall_pt, deflection_point=defl_pt,
        dyn_consistency_cos=cons,
        interaction_dominant=inter_dom, interaction_anyblock=inter_any))
    tab.to_csv(out / f"{sid}_interaction_timestep.csv", index=False)

    # blocks that come within radius at any point, with how many points each covers
    near_ids, near_counts = (np.unique(bid[near & (bid > 0)], return_counts=True)
                             if (near & (bid > 0)).any() else (np.array([]), np.array([])))
    blocks_near = []
    for b, c in zip(near_ids, near_counts):
        r = events[events["block_id"] == b]
        if len(r):
            r = r.iloc[0]
            blocks_near.append(dict(block_id=int(b), n_points_near=int(c), start=str(r["start"]),
                                    end=str(r["end"]), duration_days=int(r["duration_days"]),
                                    max_zscore=round(float(r["max_zscore"]), 2),
                                    centroid_lat=round(float(r["centroid_lat"]), 1),
                                    centroid_lon=round(float(_wrap180(r["centroid_lon"])), 1)))

    def _span(mask):
        t = pd.DatetimeIndex(g6["time"])[np.asarray(mask, bool)]
        return (str(t.min()), str(t.max())) if len(t) else (None, None)

    rep = dict(
        storm=name, sid=sid, n_points=len(g6), lifetime=[str(g6["time"].min()), str(g6["time"].max())],
        motion_type=mo["motion_type"] if "motion_type" in mo else None,
        dominant_block_id=int(dom), blocks_within_radius=blocks_near,
        counts=dict(block_active=int(block_active.sum()), within_radius=int(near.sum()),
                    within_radius_dominant=int(near_dom.sum()), anomaly_present=int(present.sum()),
                    unusual_motion=int(unusual.sum()), stall_points=int(stall_pt.sum()),
                    deflection_points=int(defl_pt.sum()),
                    pair_block_motion=int((near_dom & unusual).sum()),
                    pair_block_anomaly=int((near_dom & present).sum()),
                    pair_motion_anomaly=int((unusual & present).sum()),
                    all_three_dominant=int(inter_dom.sum()), all_three_anyblock=int(inter_any.sum())),
        interaction_hours_dominant=round(float(h_dom), 1), interaction_window_dominant=[str(d0), str(d1)],
        interaction_hours_anyblock=round(float(h_any), 1), interaction_window_anyblock=[str(a0), str(a1)],
        unusual_motion_span=list(_span(unusual)), within_radius_span=list(_span(near)),
        anomaly_span=list(_span(present)),
    )
    # verdict
    mn = icfg["min_interaction_hours"]
    if h_any >= mn > h_dom:
        rep["verdict"] = ("IMPLEMENTATION: a qualifying block IS contemporaneous with the unusual motion "
                          "and steering anomaly, but it is not the single most-frequent ('dominant') block, "
                          "so the `bid == dom` restriction zeroes the interaction. The gate should test "
                          "ANY qualifying nearby block, not only the dominant one.")
    elif h_any < mn and near.sum() and unusual.sum():
        rep["verdict"] = ("PHYSICAL/DETECTION: even allowing any nearby block, block-near & anomaly & "
                          "unusual motion do not co-occur for >= min_interaction_hours. Inspect the pair "
                          "counts and maps: the block is not within radius during the motion episode, or "
                          "the relevant ridge is not detected as a persistent block then.")
    else:
        rep["verdict"] = "INCONCLUSIVE: see component counts and maps."

    _make_maps(sid, name, g6, anom, zscore, block_ids, tw, blat, blon, dom, bid, unusual, out)
    return rep


def _make_maps(sid, name, g6, anom, zscore, block_ids, tw, blat, blon, dom, bid, unusual, out):
    tp = pd.DatetimeIndex(g6["time"])
    bdates = pd.DatetimeIndex(tw).normalize()
    # key dates: the unusual-motion days (cap at 6 panels), else the closest-approach day
    days = pd.DatetimeIndex(tp[np.asarray(unusual, bool)]).normalize().unique()
    if len(days) == 0:
        days = pd.DatetimeIndex([tp[0].normalize()])
    days = days[:: max(1, len(days) // 6)][:6]
    LO, LA = np.meshgrid(_wrap180(blon), blat)
    fig, axes = plt.subplots(1, len(days), figsize=(5.2 * len(days), 5), squeeze=False)
    au, av = anom["anom_u_ms"].to_numpy(), anom["anom_v_ms"].to_numpy()
    lon_t = _wrap180(g6["lon"].to_numpy()); lat_t = g6["lat"].to_numpy()
    for ax, d in zip(axes[0], days):
        di = int(np.argmin(np.abs(bdates.values - np.datetime64(d))))
        pm = ax.contourf(LO, LA, zscore[di], levels=np.linspace(-4, 4, 17), cmap="RdBu_r", extend="both")
        dom_foot = (block_ids[di] == dom) if dom else np.zeros_like(block_ids[di], bool)
        other_foot = (block_ids[di] > 0) & ~dom_foot
        if other_foot.any():
            ax.contour(LO, LA, other_foot.astype(float), levels=[0.5], colors="0.5", linewidths=1.0)
        if dom_foot.any():
            ax.contour(LO, LA, dom_foot.astype(float), levels=[0.5], colors="k", linewidths=1.8)
        ax.plot(lon_t, lat_t, "-", color="0.3", lw=1.2)
        onday = pd.DatetimeIndex(tp).normalize() == d
        ax.scatter(lon_t[onday], lat_t[onday], s=55, c="lime", edgecolor="k", zorder=5)
        ax.quiver(lon_t, lat_t, au, av, color="magenta", scale=120, width=0.004, zorder=6)
        if onday.any():
            lon0 = float(np.mean(lon_t[onday])); lat0 = float(np.mean(lat_t[onday]))
            ax.set_xlim(lon0 - 40, lon0 + 40); ax.set_ylim(max(lat0 - 30, -5), min(lat0 + 35, 88))
        ax.set_title(pd.Timestamp(d).strftime("%Y-%m-%d"), fontsize=9)
        ax.set_xlabel("lon"); ax.grid(True, ls=":", alpha=0.4)
    axes[0][0].set_ylabel("lat")
    fig.colorbar(pm, ax=axes[0].tolist(), shrink=0.8,
                 label="Z500 std anomaly (σ); black=dominant block, grey=other block")
    fig.suptitle(f"{name}: Z500 anomaly + block footprint + steering-anomaly vectors (green=TC that day)",
                 fontsize=12)
    fig.savefig(out / f"{sid}_interaction_maps.png", dpi=130, bbox_inches="tight"); plt.close(fig)


def main(argv=None):
    pa = argparse.ArgumentParser(description="Diagnose interaction_hours=0 for pending storms")
    pa.add_argument("--reference", required=True)
    pa.add_argument("--out", default="results/airwie/diagnose_interaction")
    pa.add_argument("--config", default=None)
    pa.add_argument("--storms", nargs="+", default=list(STORMS))
    pa.add_argument("--coarse-deg", type=float, default=2.5)
    a = pa.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    conf = cfgmod.load_config(a.config)
    bcfg = cfgmod.block_cfg_from(conf); icfg = cfgmod.interaction_cfg_from(conf)
    clim_years = conf.get("blocking", {}).get("clim_years", [1991, 2020])
    ref = ap.load_reference(a.reference)
    ds = era5_io.open_era5()
    clim = load_climatology(a.out, ds, clim_years, bcfg, a.coarse_deg)

    import json
    reports = []
    for sid in a.storms:
        name = STORMS.get(sid, sid)
        _log(f"diagnosing {name} ({sid})")
        try:
            r = diagnose_storm(sid, name, ref, ds, clim, bcfg, icfg, a.coarse_deg, out)
            if r:
                reports.append(r)
                _log(f"  dominant interaction {r['interaction_hours_dominant']} h | "
                     f"any-block interaction {r['interaction_hours_anyblock']} h -> {r['verdict'][:60]}...")
        except Exception as e:
            _log(f"  {sid}: FAILED ({type(e).__name__}: {e})")
    (out / "interaction_diagnosis.json").write_text(json.dumps(reports, indent=2, default=str))
    _write_report(reports, icfg, out)
    _log(f"DONE. tables, maps and report.md in {out}/")


def _write_report(reports, icfg, out):
    mn = icfg["min_interaction_hours"]
    L = [f"# Interaction diagnosis (min_interaction_hours = {mn}, block_radius_km = {icfg['block_radius_km']})\n",
         "Per-storm: are block-near, steering-anomaly and unusual-motion contemporaneous? "
         "`dominant` = current gate (most-frequent block only); `anyblock` = same test allowing any "
         "qualifying nearby block. No thresholds changed; nothing accepted.\n"]
    for r in reports:
        c = r["counts"]
        L.append(f"## {r['storm']}  (`{r['sid']}`)\n")
        L.append(f"- points: {r['n_points']}, lifetime {r['lifetime'][0]} .. {r['lifetime'][1]}")
        L.append(f"- dominant block id: {r['dominant_block_id']}; blocks within radius: "
                 + (", ".join(f"id {b['block_id']} ({b['n_points_near']} pts, {b['start'][:10]}..{b['end'][:10]}, "
                              f"{b['duration_days']}d, {b['max_zscore']}σ, centroid {b['centroid_lat']},{b['centroid_lon']})"
                              for b in r["blocks_within_radius"]) or "none"))
        L.append(f"- unusual-motion span: {r['unusual_motion_span'][0]} .. {r['unusual_motion_span'][1]}")
        L.append(f"- within-radius span: {r['within_radius_span'][0]} .. {r['within_radius_span'][1]}")
        L.append(f"- steering-anomaly span: {r['anomaly_span'][0]} .. {r['anomaly_span'][1]}")
        L.append(f"- component counts (of {r['n_points']}): block_active {c['block_active']}, "
                 f"within_radius {c['within_radius']} (dominant {c['within_radius_dominant']}), "
                 f"anomaly_present {c['anomaly_present']}, unusual_motion {c['unusual_motion']} "
                 f"(stall {c['stall_points']}, deflection {c['deflection_points']})")
        L.append(f"- pairwise overlap: block&motion {c['pair_block_motion']}, block&anomaly {c['pair_block_anomaly']}, "
                 f"motion&anomaly {c['pair_motion_anomaly']}")
        L.append(f"- **all three — dominant block: {c['all_three_dominant']} pts "
                 f"({r['interaction_hours_dominant']} h); any block: {c['all_three_anyblock']} pts "
                 f"({r['interaction_hours_anyblock']} h)**")
        L.append(f"- **verdict:** {r['verdict']}\n")
        L.append(f"See `{r['sid']}_interaction_timestep.csv` and `{r['sid']}_interaction_maps.png`.\n")
    (out / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
