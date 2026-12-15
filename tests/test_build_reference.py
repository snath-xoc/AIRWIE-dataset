# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Reference-builder performance/robustness fixes (science unchanged): batched reads == per-position
reads; atomic/manifest/resume; timestamp normalisation; validation; retry."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_tc_steering_reference as B  # noqa: E402

from airwie import config as cfgmod  # noqa: E402
from airwie.era5_io import _level_idx, read_steering_inputs  # noqa: E402
from airwie.steering import steering_from_fields  # noqa: E402
from airwie.tc_tracker import Grid  # noqa: E402
from tests._fixtures import TIMES, build_ds  # noqa: E402


def test_batched_steering_matches_per_position():
    # the batched time-slice reader must give the SAME steering as the original per-position path
    ds, truth = build_ds()
    bcfg = cfgmod.block_cfg_from(cfgmod.load_config())
    la, lo = ds["latitude"].values, ds["longitude"].values
    g = Grid(la, lo)
    lvl850, lvl200 = _level_idx(ds, 850), _level_idx(ds, 200)
    t = TIMES[10]
    for lat0, lon0 in [(truth[10]["A"][0], (truth[10]["A"][1] + 180) % 360 - 180), (15.0, 2.0)]:
        arrs, wg, lon_w = read_steering_inputs(ds, t, lat0, lon0)
        u_ref, v_ref = steering_from_fields(arrs["u850"], arrs["v850"], arrs["u200"], arrs["v200"], wg, lat0, lon_w, bcfg)
        sl = ds.sel(time=t, method="nearest")
        u_b, v_b = B._window_steering_from_slice(sl, g, lat0, lon0, bcfg, lvl850, lvl200)
        assert abs(u_b - u_ref) < 1e-4 and abs(v_b - v_ref) < 1e-4


def test_compute_year_batched():
    ds, truth = build_ds()
    bcfg = cfgmod.block_cfg_from(cfgmod.load_config())
    g = Grid(ds["latitude"].values, ds["longitude"].values)
    lvl850, lvl200 = _level_idx(ds, 850), _level_idx(ds, 200)
    pos = pd.DataFrame([dict(sid="A", season=2005, basin="NA", time=t,
                             lat=truth[i]["A"][0], lon=(truth[i]["A"][1] + 180) % 360 - 180, wind_kt=80.0)
                        for i, t in enumerate(TIMES)])
    out, n_times, n_fail = B.compute_year(ds, g, pos, bcfg, lvl850, lvl200)
    assert list(out.columns) == B.COLUMNS
    assert len(out) == len(TIMES) and n_times == len(TIMES) and n_fail == 0
    assert out["steer_u"].notna().all()
    assert (out["time"].str.len() == 19).all()                     # exact 'YYYY-MM-DD HH:MM:SS', no jitter


def test_timestamp_normalisation():
    jittery = pd.to_datetime(["2017-08-25 06:00:00.000039936", "2017-08-25 12:00:00.000040448"])
    rounded = pd.DatetimeIndex(jittery).round("h")
    assert (rounded.second == 0).all() and (rounded.microsecond == 0).all()
    assert list(rounded.hour) == [6, 12]


def test_atomic_write_and_manifest(tmp_path):
    df = pd.DataFrame({c: [1] for c in B.COLUMNS})
    p = tmp_path / "1985.csv"
    B._atomic_write_csv(df, p)
    assert p.exists() and not (tmp_path / "1985.csv.tmp").exists()
    B._save_manifest(tmp_path, {"completed_years": {"1985": {"rows": 1}}, "intended": [1980, 2022]})
    m = B._load_manifest(tmp_path)
    assert m["completed_years"]["1985"]["rows"] == 1


def test_migrate_existing_and_validate(tmp_path):
    # a pre-existing monolithic CSV (two complete years) must be preserved as per-year parts
    out_csv = tmp_path / "ref.csv"
    old = pd.concat([
        pd.DataFrame(dict(sid=["A"] * 3, season=1980, basin="NA", time=["t1", "t2", "t3"],
                          lat=1.0, lon=2.0, wind_kt=40, steer_u=-5.0, steer_v=0.0)),
        pd.DataFrame(dict(sid=["B"] * 2, season=1981, basin="WP", time=["t4", "t5"],
                          lat=1.0, lon=2.0, wind_kt=50, steer_u=-3.0, steer_v=1.0))])
    old.to_csv(out_csv, index=False)
    parts = Path(str(out_csv) + ".parts"); parts.mkdir()
    manifest = B._load_manifest(parts)
    B._migrate_existing_csv(out_csv, parts, manifest)
    assert (parts / "1980.csv").exists() and (parts / "1981.csv").exists()
    assert set(manifest["completed_years"]) == {"1980", "1981"}
    rep = B._combine_and_validate(parts, out_csv, list(range(1980, 1983)))
    assert rep["rows"] == 5 and rep["n_years"] == 2 and rep["n_storms"] == 2
    assert rep["missing_years"] == [1982] and rep["duplicate_rows"] == 0


def test_retry_succeeds_and_gives_up():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 2:
            raise RuntimeError("transient")
        return 42
    assert B._retry(flaky, "flaky") == 42
    assert B._retry(lambda: (_ for _ in ()).throw(RuntimeError("always")), "always") is None
