# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Reproducibly compute the basin-relative motion reference from IBTrACS and emit the revised catalogue.

Reads an IBTrACS v04 "list" CSV (SID, ISO_TIME, LAT, LON, BASIN), computes each independent storm's
stall-duration and sustained-deflection with the EXISTING tc_motion implementation (airwie.basin_motion),
builds per-basin 95th-percentile thresholds (sparse basins -> insufficient_reference), and writes:

  results/airwie/basin_motion_thresholds.csv
  results/airwie/ibtracs_storm_motion_<p0>_<p1>.csv
  results/airwie/airwie_candidates_basin_percentiles.csv

No ERA5 is read. If an existing candidate CSV is supplied (--candidates), its blocking/episode fields are
joined in (so blocking_evaluated reflects the prior motion-gated run); otherwise those columns are left as
not-yet-evaluated, to be filled by the blocking-for-all-storms ERA5 pass.

  python scripts/airwie_basin_thresholds.py --ibtracs ibtracs.ALL.list.v04r01.csv --out results/airwie \
      [--candidates results/airwie/airwie_candidates.csv] [--period 1980 2022] [--min-storms 30]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from airwie import basin_motion as bm

NA = dict(keep_default_na=False, na_values=["", "NaN", "nan", "NULL", "null", "#N/A"])
SYNOPTIC = {0, 6, 12, 18}


def _log(m):
    print(f"[airwie-basin] {m}", flush=True)


def load_ibtracs_tracks(path, period):
    """Synoptic (00/06/12/18 UTC) storm-centre tracks for the period. Returns tidy (sid, basin, time,
    lat, lon). Logs per-stage counts and fails loudly if nothing survives (e.g. a truncated / wrong
    IBTrACS file) rather than emitting an empty frame that breaks downstream with a cryptic KeyError."""
    need = ["SID", "SEASON", "BASIN", "ISO_TIME", "LAT", "LON"]
    head = pd.read_csv(path, nrows=0)
    missing = [c for c in need if c not in head.columns]
    if missing:
        raise SystemExit(f"IBTrACS file {path!r} is missing columns {missing}; found {list(head.columns)[:12]}. "
                         "Use the v04 'list' CSV (ibtracs.ALL.list.v04r01.csv).")
    df = pd.read_csv(path, skiprows=[1], usecols=need, dtype=str, **NA)
    _log(f"raw IBTrACS rows: {len(df)}")
    df["season"] = pd.to_numeric(df["SEASON"], errors="coerce")
    df["time"] = pd.to_datetime(df["ISO_TIME"], errors="coerce")
    df["lat"] = pd.to_numeric(df["LAT"], errors="coerce")
    df["lon"] = pd.to_numeric(df["LON"], errors="coerce")
    df = df.dropna(subset=["time", "lat", "lon"])
    df = df[(df["season"] >= period[0]) & (df["season"] <= period[1])]
    _log(f"in-period rows ({period[0]}-{period[1]}): {len(df)}")
    df = df[df["time"].dt.hour.isin(list(SYNOPTIC)) & (df["time"].dt.minute == 0)]
    df = df.rename(columns={"SID": "sid", "BASIN": "basin"})
    df = df[["sid", "basin", "time", "lat", "lon"]].drop_duplicates(["sid", "time"]).sort_values(["sid", "time"])
    _log(f"synoptic track points: {len(df)} across {df['sid'].nunique()} storms")
    if df.empty:
        raise SystemExit(f"no synoptic storm tracks parsed from {path!r} for {period[0]}-{period[1]}. "
                         "Check that this is the full IBTrACS v04 list CSV (the one on the Mac has ~144k "
                         "synoptic points 1980-2022); the file on this machine may be truncated or different.")
    return df


def per_storm_motion(tracks):
    rows = []
    for sid, g in tracks.groupby("sid"):
        mm = bm.motion_metrics(g)
        rows.append(dict(sid=sid, basin=g["basin"].iloc[0], season=int(str(sid)[:4]), **mm))
    return pd.DataFrame(rows)


def main(argv=None):
    pa = argparse.ArgumentParser(description="AIRWIE basin-relative motion thresholds + revised catalogue")
    pa.add_argument("--ibtracs", required=True)
    pa.add_argument("--out", default="results/airwie")
    pa.add_argument("--candidates", default=None, help="existing candidate CSV to join blocking/episode from")
    pa.add_argument("--period", nargs=2, type=int, default=[1980, 2022])
    pa.add_argument("--min-storms", type=int, default=bm.MIN_STORMS)
    a = pa.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    _log(f"loading IBTrACS tracks {a.period[0]}-{a.period[1]}")
    tracks = load_ibtracs_tracks(a.ibtracs, a.period)
    _log(f"{tracks['sid'].nunique()} storms, {len(tracks)} synoptic points")
    m = per_storm_motion(tracks)
    m.to_csv(out / f"ibtracs_storm_motion_{a.period[0]}_{a.period[1]}.csv", index=False)

    th = bm.build_thresholds(m, min_storms=a.min_storms)
    th.to_csv(out / "basin_motion_thresholds.csv", index=False)
    _log("basin thresholds:\n" + th[["basin", "n_storms", "q95_stall_hours", "q95_deflection_deg", "status"]].to_string(index=False))

    cat = _catalogue(m, th, a.candidates)
    cat.to_csv(out / "airwie_candidates_basin_percentiles.csv", index=False)
    _log(f"wrote revised catalogue ({len(cat)} storms) -> {out}/")


def _catalogue(m, th, candidates_path):
    e = m.copy()
    thi = th.set_index("basin")
    e["stall_duration_percentile"] = bm.leave_one_out_percentile(e, "stall_hours")
    e["deflection_percentile"] = bm.leave_one_out_percentile(e, "deflection_deg")
    e["basin_stall_q95_hours"] = e["basin"].map(thi["q95_stall_hours"])
    e["basin_deflection_q95_deg"] = e["basin"].map(thi["q95_deflection_deg"])
    e["motion_reference_n"] = e["basin"].map(thi["n_storms"])
    e["motion_reference_status"] = e["basin"].map(thi["status"])
    passed = [bm.classify_basin_motion(s, d, b, th)[0]
              for s, d, b in zip(e["stall_hours"], e["deflection_deg"], e["basin"])]
    e["motion_pass_percentile"] = [np.nan if p is None else bool(p) for p in passed]
    sh = pd.to_numeric(e["stall_hours"], errors="coerce"); de = pd.to_numeric(e["deflection_deg"], errors="coerce")
    e["fixed_stall_pass"] = sh >= 48.0
    e["fixed_deflection_pass"] = de >= 60.0
    e["fixed_motion_pass"] = e["fixed_stall_pass"] | e["fixed_deflection_pass"]

    e["blocking_evaluated"] = False
    e["blocking_detected"] = False
    e["episode_pass"] = False
    if candidates_path and Path(candidates_path).exists():
        ex = pd.read_csv(candidates_path, **NA)[["sid", "block_status", "blocking_pass", "episode_pass"]]
        ex = ex.rename(columns={"episode_pass": "_ep"})
        e = e.merge(ex, on="sid", how="left")
        e["blocking_evaluated"] = e["block_status"].map(
            lambda v: isinstance(v, str) and v not in ("pending_era5", "") and not pd.isna(v))
        e["blocking_detected"] = e["blocking_pass"].map(_b)
        e["episode_pass"] = e["_ep"].map(_b)
        e = e.drop(columns=["block_status", "blocking_pass", "_ep"])
    e["genesis_structure_candidate"] = False   # set by the Catarina/ERA5 genesis diagnostic, not here
    e["candidate_status"] = e.apply(_status, axis=1)
    cols = ["sid", "season", "basin", "stall_hours", "deflection_deg", "stall_duration_percentile",
            "deflection_percentile", "basin_stall_q95_hours", "basin_deflection_q95_deg", "motion_reference_n",
            "motion_reference_status", "motion_pass_percentile", "fixed_stall_pass", "fixed_deflection_pass",
            "fixed_motion_pass", "blocking_evaluated", "blocking_detected", "episode_pass",
            "genesis_structure_candidate", "candidate_status"]
    return e[cols]


def _b(v):
    return v is True or str(v).strip().lower() in ("true", "1", "1.0")


def _status(r):
    if r["motion_reference_status"] == "insufficient_reference":
        return "insufficient_reference"
    if r["episode_pass"]:
        return "episode_candidate"
    if r["motion_pass_percentile"] is True:
        return "motion_percentile_pass"
    return "not_candidate"


if __name__ == "__main__":
    main()
