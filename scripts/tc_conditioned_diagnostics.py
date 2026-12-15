# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
TC-conditioned vs unconditional steering-anomaly diagnostics for Harvey, Sandy, Allison, Ike
(Checkpoint 3 addition). For each 6-hourly target point it reports: actual steering; the unconditional
seasonal climatology and anomaly (airwie.steering, leave-one-year-out); the TC-conditioned climatology
and anomaly (airwie.tc_conditioned, built from other historical TCs matched by basin/location/season,
target storm and year excluded); both projected anomalies; reference sample sizes; and a storm-level
bootstrap spread on the TC-conditioned projection.

Requires the reference table from scripts/build_tc_steering_reference.py and runs where ERA5 is reachable.

  python scripts/tc_conditioned_diagnostics.py --ibtracs IBTrACS.since1980.v04r01.nc \
      --reference results/tc_steering_reference_NA.csv --out results/tc_conditioned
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

from airwie import config as cfgmod  # noqa: E402
from airwie import tc_conditioned as tcc  # noqa: E402
from airwie.era5_io import open_era5, read_steering_inputs  # noqa: E402
from airwie.reference_tracks import REFERENCE_STORMS  # noqa: E402
from airwie.reference_tracks import load_reference_track
from airwie.steering import (_unit, climatological_steering,  # noqa: E402
                             steering_from_fields)

RADII = [7.5, 10.0, 15.0]
DOY_WINDOWS = [21, 30, 45]


def _event_and_unconditional(ds, p, bcfg, clim_years):
    arrs, wg, lon_w = read_steering_inputs(ds, p["time"], p["lat"], p["lon"])
    ue, ve = steering_from_fields(arrs["u850"], arrs["v850"], arrs["u200"], arrs["v200"], wg, p["lat"], lon_w, bcfg)
    uc, vc, n = climatological_steering(ds, p["lat"], p["lon"], p["time"], clim_years, bcfg,
                                        exclude_year=pd.Timestamp(p["time"]).year)
    au, av = ue - uc, ve - vc
    chu, chv = _unit(uc, vc)
    proj = au * chu + av * chv if np.isfinite(chu) else np.nan
    return dict(steer_u=ue, steer_v=ve, uncond_u=uc, uncond_v=vc, uncond_n=n,
                uncond_anom_u=au, uncond_anom_v=av, uncond_anom_mag=float(np.hypot(au, av)),
                uncond_proj=float(proj) if np.isfinite(proj) else np.nan)


def run_storm(ds, key, conf, ibtracs, ref_table, outdir, radius_deg=10.0, doy_window=30):
    bcfg = cfgmod.block_cfg_from(conf)
    clim_years = tuple(conf["blocking"]["clim_years"])
    spec = REFERENCE_STORMS[key]
    track = load_reference_track(ibtracs, key)
    track = track[pd.DatetimeIndex(track["time"]).hour % cfgmod.tc_cfg_from(conf)["step_hours"] == 0].reset_index(drop=True)
    sid = track["sid"].iloc[0]
    rows = []
    for _, p in track.iterrows():
        base = _event_and_unconditional(ds, p, bcfg, clim_years)
        clim = tcc.tc_conditioned_climatology(ref_table, p["lat"], p["lon"], p["time"], spec["basin"],
                                              exclude_sid=sid, exclude_year=spec["season"],
                                              radius_deg=radius_deg, doy_window=doy_window)
        anom = tcc.conditioned_anomaly(base["steer_u"], base["steer_v"], clim)
        rows.append(dict(
            time=p["time"], lat=p["lat"], lon=p["lon"],
            steer_u_ms=round(base["steer_u"], 3), steer_v_ms=round(base["steer_v"], 3),
            uncond_u_ms=round(base["uncond_u"], 3), uncond_v_ms=round(base["uncond_v"], 3), uncond_n=base["uncond_n"],
            uncond_anom_u_ms=round(base["uncond_anom_u"], 3), uncond_anom_v_ms=round(base["uncond_anom_v"], 3),
            uncond_anom_mag_ms=round(base["uncond_anom_mag"], 3),
            uncond_proj_ms=round(base["uncond_proj"], 3) if np.isfinite(base["uncond_proj"]) else np.nan,
            tccond_u_ms=round(clim["clim_u"], 3) if np.isfinite(clim["clim_u"]) else np.nan,
            tccond_v_ms=round(clim["clim_v"], 3) if np.isfinite(clim["clim_v"]) else np.nan,
            tccond_anom_u_ms=anom["anom_u"], tccond_anom_v_ms=anom["anom_v"], tccond_anom_mag_ms=anom["anom_mag"],
            tccond_proj_ms=anom["proj"], tccond_proj_reliable=anom["proj_reliable"],
            tccond_proj_boot_std=anom["proj_boot_std"],
            ref_n_storms=clim["n_storms"], ref_n_years=clim["n_years"], ref_n_samples=clim["n_samples"],
            ref_insufficient=clim["insufficient"],
        ))
    df = pd.DataFrame(rows)
    df.to_csv(outdir / f"{key}_tc_conditioned.csv", index=False)
    make_plot(key, df, outdir / f"{key}_tc_conditioned.png")
    return df


def make_plot(key, df, out):
    plt.rcdefaults()
    t = pd.DatetimeIndex(df["time"])
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    ax1.plot(t, df["uncond_anom_mag_ms"], color="C0", lw=2, label="unconditional |anomaly|")
    ax1.plot(t, df["tccond_anom_mag_ms"], color="C3", lw=2, label="TC-conditioned |anomaly|")
    ax1.set_ylabel("|steering anomaly| (m/s)"); ax1.grid(True, ls=":", alpha=0.5); ax1.legend(fontsize=8)
    ax1.set_title(f"{REFERENCE_STORMS[key]['name']} {REFERENCE_STORMS[key]['season']}: "
                  f"unconditional vs TC-conditioned steering anomaly")
    ax2.plot(t, df["uncond_proj_ms"], color="C0", lw=2, label="unconditional projection")
    ax2.plot(t, df["tccond_proj_ms"], color="C3", lw=2, label="TC-conditioned projection")
    if df["tccond_proj_boot_std"].notna().any():
        ax2.fill_between(t, df["tccond_proj_ms"] - df["tccond_proj_boot_std"],
                         df["tccond_proj_ms"] + df["tccond_proj_boot_std"], color="C3", alpha=0.2,
                         label="TC-cond. bootstrap ±1σ")
    ax2.axhline(0, color="k", lw=0.6)
    ax2.set_ylabel("projected anomaly (m/s)\n(neg = opposing)"); ax2.grid(True, ls=":", alpha=0.5); ax2.legend(fontsize=8)
    ax3.plot(t, df["ref_n_storms"], color="C2", lw=2, label="# reference storms")
    ax3.axhline(tcc.MIN_REFERENCE_STORMS, color="gray", ls=":", lw=1, label=f"min {tcc.MIN_REFERENCE_STORMS}")
    ax3.set_ylabel("reference storms"); ax3.set_xlabel("time"); ax3.grid(True, ls=":", alpha=0.5); ax3.legend(fontsize=8)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig)


def sensitivity(ds, key, conf, ibtracs, ref_table, outdir):
    rows = []
    for rad in RADII:
        for dw in DOY_WINDOWS:
            df = run_storm(ds, key, conf, ibtracs, ref_table, outdir, radius_deg=rad, doy_window=dw)
            rows.append(dict(radius_deg=rad, doy_window=dw,
                             median_tccond_anom_mag=round(float(df["tccond_anom_mag_ms"].median()), 2),
                             median_tccond_proj=round(float(df["tccond_proj_ms"].median(skipna=True)), 2),
                             median_ref_storms=int(df["ref_n_storms"].median()),
                             frac_insufficient=round(float(df["ref_insufficient"].mean()), 2)))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="TC-conditioned vs unconditional steering anomalies")
    ap.add_argument("--ibtracs", required=True)
    ap.add_argument("--reference", required=True, help="reference table from build_tc_steering_reference.py")
    ap.add_argument("--out", default="results/tc_conditioned")
    ap.add_argument("--config", default=None)
    ap.add_argument("--storms", nargs="+", default=list(REFERENCE_STORMS), choices=list(REFERENCE_STORMS))
    ap.add_argument("--radius-deg", type=float, default=10.0)
    ap.add_argument("--doy-window", type=int, default=30)
    ap.add_argument("--sensitivity", action="store_true", help="also sweep radius/doy windows")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    conf = cfgmod.load_config(a.config)
    ref_table = pd.read_csv(a.reference, parse_dates=["time"])
    print(f"[tccond] reference: {len(ref_table)} positions, {ref_table['sid'].nunique()} storms, "
          f"{ref_table['season'].nunique()} seasons")
    ds = open_era5()
    summary = []
    for key in a.storms:
        df = run_storm(ds, key, conf, a.ibtracs, ref_table, out, a.radius_deg, a.doy_window)
        summary.append(dict(storm=REFERENCE_STORMS[key]["name"], season=REFERENCE_STORMS[key]["season"],
                            median_uncond_anom=round(float(df["uncond_anom_mag_ms"].median()), 2),
                            median_tccond_anom=round(float(df["tccond_anom_mag_ms"].median()), 2),
                            median_uncond_proj=round(float(df["uncond_proj_ms"].median(skipna=True)), 2),
                            median_tccond_proj=round(float(df["tccond_proj_ms"].median(skipna=True)), 2),
                            median_ref_storms=int(df["ref_n_storms"].median()),
                            frac_insufficient=round(float(df["ref_insufficient"].mean()), 2)))
        if a.sensitivity:
            sensitivity(ds, key, conf, a.ibtracs, ref_table, out).to_csv(out / f"{key}_sensitivity.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "tc_conditioned_summary.csv", index=False)
    cfgmod.record_provenance(conf, out, extra=dict(experiment="tc_conditioned", storms=a.storms,
                                                   radius_deg=a.radius_deg, doy_window=a.doy_window))
    print(f"[tccond] wrote per-storm CSVs/plots + tc_conditioned_summary.csv to {out}/")


if __name__ == "__main__":
    main()
