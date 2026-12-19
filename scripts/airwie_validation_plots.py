# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
AIRWIE quick validation figures (correction item 3) -- one per provisionally-selected candidate.

For each selected TC-block interaction candidate the figure shows, so the physical interaction can be
eyeballed before the event is treated as scientifically accepted:
  * the TC track, with the qualifying INTERACTION-episode points highlighted;
  * the contemporaneous Z500 standardised anomaly + the detected block footprint (daily geometry on the
    representative interaction day, the day of closest TC-block approach);
  * the TC-conditioned STEERING-ANOMALY vectors along the track (quiver);
  * a time series of translation speed, SUSTAINED deflection (with the 60 and 150 deg lines), steering-
    anomaly magnitude and TC-block distance, with the interaction episode shaded.

Events with a sustained deflection > 150 deg are flagged in the title: the time-series panel is there to
confirm the turn is SUSTAINED and coincides with the block, not a bearing artefact from near-stationary
motion (the raw vs sustained deflection are both drawn).

Runs where ERA5 (GCS) is reachable (the VM). Example:
  python scripts/airwie_validation_plots.py --events results/airwie/airwie_events.csv \
      --reference results/airwie/reference_snapshot.csv --out results/airwie/validation
Thresholds come from configs/default.yaml; nothing is tuned to any storm.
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

from airwie import airwie_pipeline as ap
from airwie import blocking_enrichment as be
from airwie import config as cfgmod
from airwie import era5_io
from airwie.blocking_tracker import (build_climatology, detect_blocks,
                                     standardised_anomaly)
from airwie.tc_motion import sustained_track_deflection, translation_velocity

DEFLECTION_FLAG_DEG = 150.0


def _log(m):
    print(f"[airwie-val] {m}", flush=True)


def load_selected(events_csv):
    df = pd.read_csv(events_csv, keep_default_na=False,
                     na_values=["", "NaN", "nan", "NULL", "null", "#N/A"],
                     parse_dates=["genesis", "lysis"])
    if "selected_under_budget" in df.columns:
        keep = df["selected_under_budget"].map(lambda v: v is True or str(v).strip().lower() in ("true", "1", "1.0"))
        df = df[keep]
    return df.reset_index(drop=True)


def read_z500_window(ds, year0, year1, coarse_deg):
    zs, ts, lat, lon = [], [], None, None
    for y in range(int(year0), int(year1) + 1):
        z, t, la, lo = era5_io.read_daily_z500_coarse(ds, y, target_deg=coarse_deg)
        zs.append(z); ts.append(pd.DatetimeIndex(t)); lat, lon = la, lo
    return np.concatenate(zs), ts[0].append(ts[1:]) if len(ts) > 1 else ts[0], lat, lon


def _wrap180(lon):
    return np.where(np.asarray(lon) > 180, np.asarray(lon) - 360, np.asarray(lon))


def plot_event(ev, ref, ds, clim, bcfg, icfg, coarse_deg, out):
    sid = str(ev["sid"]); season = int(ev["season"]); basin = str(ev["basin"])
    g = ref[ref["sid"] == sid]
    if len(g) < 3:
        return None
    g6, _mo = ap.storm_motion(g, icfg)
    sdf = sustained_track_deflection(g6.rename(columns={"lat": "lat", "lon": "lon"}),
                                     window_hours=icfg["deflection_window_hours"],
                                     min_speed_kmh=icfg["deflection_min_speed_kmh"])
    mv = translation_velocity(g6)
    anom = ap.steering_anomaly_series(g6, ref, icfg, sid, season, basin)

    win0 = pd.Timestamp(g6["time"].min()) - pd.Timedelta(days=bcfg["buffer_days"])
    win1 = pd.Timestamp(g6["time"].max()) + pd.Timedelta(days=bcfg["buffer_days"])
    z, tw, blat, blon = read_z500_window(ds, win0.year, win1.year, coarse_deg)
    keep = np.asarray((tw >= win0) & (tw <= win1))
    z, tw = z[keep], tw[keep]
    zscore = standardised_anomaly(z, tw, blat, clim, bcfg)
    _events, block_ids = detect_blocks(zscore, tw, blat, blon, bcfg)
    dist, _bid, _near = be.associate_blocks_to_track(g6, block_ids, tw, blat, blon, icfg["block_radius_km"])

    imask = be.interaction_point_mask(g6["time"], ev.get("interaction_start"), ev.get("interaction_end"))
    # representative day = closest TC-block approach (fallback: min translation)
    rep_t = g6["time"].iloc[int(np.argmin(dist))] if np.isfinite(dist).any() else g6["time"].iloc[int(np.argmin(mv["trans_speed_kmh"].to_numpy()))]
    di = int(np.argmin(np.abs(pd.DatetimeIndex(tw).values - np.datetime64(pd.Timestamp(rep_t).normalize() + pd.Timedelta(hours=12)))))
    # block footprint over interaction days (union)
    idays = pd.DatetimeIndex(g6["time"][imask]).normalize().unique() if imask.any() else pd.DatetimeIndex([pd.Timestamp(rep_t).normalize()])
    foot = np.zeros(block_ids.shape[1:], bool)
    for d in idays:
        k = int(np.argmin(np.abs(pd.DatetimeIndex(tw).normalize().values - np.datetime64(d))))
        foot |= block_ids[k] > 0

    max_defl = float(np.nanmax(sdf["sustained_deflection_deg"].to_numpy())) if sdf["sustained_deflection_deg"].notna().any() else np.nan
    flag = np.isfinite(max_defl) and max_defl > DEFLECTION_FLAG_DEG

    plt.rcdefaults()
    fig = plt.figure(figsize=(15, 6))
    axm = fig.add_subplot(1, 2, 1)
    LO, LA = np.meshgrid(_wrap180(blon), blat)
    pm = axm.contourf(LO, LA, zscore[di], levels=np.linspace(-4, 4, 17), cmap="RdBu_r", extend="both")
    if foot.any():
        axm.contour(LO, LA, foot.astype(float), levels=[0.5], colors="k", linewidths=1.6)
    lon_t = _wrap180(g6["lon"].to_numpy())
    axm.plot(lon_t, g6["lat"].to_numpy(), "-", color="0.25", lw=1.6, zorder=3)
    axm.scatter(lon_t[~imask], g6["lat"].to_numpy()[~imask], s=16, c="0.4", zorder=4, label="track")
    axm.scatter(lon_t[imask], g6["lat"].to_numpy()[imask], s=42, c="lime", edgecolor="k",
                zorder=5, label="interaction episode")
    au, av = anom["anom_u_ms"].to_numpy(), anom["anom_v_ms"].to_numpy()
    axm.quiver(lon_t, g6["lat"].to_numpy(), au, av, color="magenta", scale=120, width=0.004,
               zorder=6, label="steering anomaly")
    lat0, lon0 = float(g6["lat"].mean()), float(np.mean(lon_t))
    axm.set_xlim(lon0 - 35, lon0 + 35); axm.set_ylim(max(lat0 - 28, -5), min(lat0 + 28, 85))
    axm.set_xlabel("longitude"); axm.set_ylabel("latitude"); axm.grid(True, ls=":", alpha=0.4)
    axm.legend(fontsize=8, loc="best")
    fig.colorbar(pm, ax=axm, shrink=0.8, label="Z500 std anomaly (sigma); black = block")
    axm.set_title(f"{sid} {season} ({basin}) — Z500 anomaly + block on {pd.Timestamp(rep_t).strftime('%Y-%m-%d')}")

    axt = fig.add_subplot(1, 2, 2)
    t = pd.DatetimeIndex(g6["time"])
    axt.plot(t, mv["trans_speed_kmh"], color="C4", lw=1.8, label="translation (km/h)")
    axt.axhline(icfg["stall_speed_kmh"], color="C4", ls=":", lw=1)
    axt.plot(t, sdf["sustained_deflection_deg"], color="C1", lw=1.8, label="sustained deflection (deg)")
    axt.plot(t, anom["anom_mag_ms"], color="magenta", lw=1.8, label="steering anomaly (m/s)")
    # block distance scaled by 1/100 so it shares the axis with the other quantities
    axt.plot(t, np.where(np.isfinite(dist), dist, np.nan) / 100.0, color="C0", lw=1.2, ls="--",
             label="TC-block dist (km/100)")
    for yv, c in [(60, "C1"), (150, "red"), (icfg["anomaly_min_ms"], "magenta"),
                  (icfg["block_radius_km"] / 100.0, "C0")]:
        axt.axhline(yv, color=c, ls=":", lw=0.8)
    if imask.any():
        axt.axvspan(t[imask].min(), t[imask].max(), color="lime", alpha=0.15, label="interaction episode")
    axt.set_ylim(bottom=0)
    axt.set_xlabel("time"); axt.grid(True, ls=":", alpha=0.4); axt.legend(fontsize=8, ncol=2, loc="upper right")
    ih = ev.get("interaction_hours"); bidv = ev.get("block_id")
    axt.set_title(f"interaction {ih} h, block {bidv}" + ("   ⚠ DEFLECTION >150° — verify sustained turn" if flag else ""))
    fig.suptitle(f"AIRWIE validation — {sid} {season} ({basin}){'   [REVIEW: >150 deg]' if flag else ''}",
                 fontsize=12, color=("crimson" if flag else "black"))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    path = out / f"{sid}_validation.png"
    fig.savefig(path, dpi=130); plt.close(fig)
    return dict(sid=sid, season=season, basin=basin, max_sustained_deflection_deg=round(max_defl, 1) if np.isfinite(max_defl) else None,
                deflection_gt_150=bool(flag), interaction_hours=ih, block_id=bidv, figure=str(path.name))


def main(argv=None):
    pa = argparse.ArgumentParser(description="AIRWIE validation figures for provisionally-selected candidates")
    pa.add_argument("--events", required=True, help="airwie_events.csv (selected_under_budget rows are used)")
    pa.add_argument("--reference", required=True)
    pa.add_argument("--out", default="results/airwie/validation")
    pa.add_argument("--config", default=None)
    pa.add_argument("--coarse-deg", type=float, default=2.5)
    a = pa.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    conf = cfgmod.load_config(a.config)
    bcfg = cfgmod.block_cfg_from(conf); icfg = cfgmod.interaction_cfg_from(conf)
    clim_years = conf.get("blocking", {}).get("clim_years", [1991, 2020])
    ref = ap.load_reference(a.reference)
    sel = load_selected(a.events)
    _log(f"{len(sel)} provisionally-selected candidates to plot")

    ds = era5_io.open_era5()
    _log(f"building Z500 climatology {clim_years[0]}-{clim_years[1]}")
    zc, tc, lat, _ = read_z500_window(ds, clim_years[0], clim_years[1], a.coarse_deg)
    clim = build_climatology(zc, tc, lat, bcfg)

    index = []
    for _, ev in sel.iterrows():
        try:
            r = plot_event(ev, ref, ds, clim, bcfg, icfg, a.coarse_deg, out)
            if r:
                index.append(r); _log(f"  {r['sid']} {r['season']} -> {r['figure']}"
                                      + ("  [>150 deg REVIEW]" if r["deflection_gt_150"] else ""))
        except Exception as e:                                  # one bad event must not sink the batch
            _log(f"  {ev['sid']}: FAILED ({type(e).__name__}: {e})")
    pd.DataFrame(index).to_csv(out / "validation_index.csv", index=False)
    n_flag = sum(1 for r in index if r["deflection_gt_150"])
    _log(f"DONE. {len(index)} figures in {out}/ ({n_flag} flagged >150 deg for review)")


if __name__ == "__main__":
    main()
