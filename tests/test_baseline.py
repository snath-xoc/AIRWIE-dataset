# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Checkpoint-2 baseline runner: dry-run output, track matching, and a full synthetic end-to-end row."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_baseline as rb  # noqa: E402

from airwie import config as cfgmod  # noqa: E402
from airwie.reference_tracks import REFERENCE_STORMS  # noqa: E402
from tests._fixtures import TIMES, build_ds  # noqa: E402


def test_dry_run_table(tmp_path):
    rb.main(["--dry-run", "--out", str(tmp_path)])
    df = pd.read_csv(tmp_path / "historical_event_comparison.csv")
    assert len(df) == len(REFERENCE_STORMS)
    assert set(df["storm"]) == {s["name"] for s in REFERENCE_STORMS.values()}
    # real identifiers are present; detector columns are explicitly pending
    assert (df["tc_detected"].astype(str) == rb.PENDING).all()
    assert df.loc[df["storm"] == "SANDY", "sid"].iloc[0] == REFERENCE_STORMS["sandy"]["sid"]
    assert (tmp_path / "report.md").exists()
    assert "DRY RUN" in (tmp_path / "report.md").read_text()


def test_match_track():
    cfg = cfgmod.tc_cfg_from(cfgmod.load_config())
    t = pd.date_range("2005-08-20", periods=12, freq="6h")
    ref = pd.DataFrame(dict(time=t, lat=20 + 0.1 * np.arange(12), lon=-60 + 0.3 * np.arange(12)))
    pts = pd.DataFrame(dict(track_id=7, time=t, lat=20 + 0.1 * np.arange(12) + 0.2,
                            lon=-60 + 0.3 * np.arange(12)))
    storms = pd.DataFrame([dict(track_id=7, era5_vmax_kt=120.0, era5_min_mslp_hpa=940.0, era5_category=4)])
    match, frac = rb._match_track(ref, pts, storms, cfg, match_km=300.0, min_frac=0.5)
    assert match is not None and frac > 0.9
    # a far-away detected track does not match
    far = pts.assign(lat=pts.lat - 40)
    m2, f2 = rb._match_track(ref, far, storms, cfg, match_km=300.0, min_frac=0.5)
    assert m2 is None and f2 == 0.0


def test_baseline_for_storm_end_to_end():
    # block (persistent Z500 high) centred over TC-A's stall location (26N, 281E)
    ds, truth = build_ds(z500_high=(28.0, 281.0, 8.0, 8.0, 800.0))
    conf = cfgmod.load_config()

    # fabricate a day-of-year climatology on the window's coarse grid (no block in the climatology)
    pad = pd.Timedelta(days=cfgmod.block_cfg_from(conf)["buffer_days"] + 2)
    _, _, lat, lon = rb._read_daily_z500_window(ds, TIMES.min() - pad, TIMES.max() + pad)
    clim = dict(mean=np.full((366, len(lat), len(lon)), 55000.0, np.float32),
                std=np.full((366, len(lat), len(lon)), 60.0, np.float32))

    ref = pd.DataFrame(dict(time=TIMES,
                            lat=[truth[i]["A"][0] for i in range(len(TIMES))],
                            lon=[(truth[i]["A"][1] + 180) % 360 - 180 for i in range(len(TIMES))],
                            wind_kt=120.0, mslp_hpa=915.0, nature="TS", sid="TESTA", name="TESTA"))
    ref.attrs["match_how"] = "synthetic"

    row = rb.baseline_for_storm(ds, "harvey", conf, clim, ref_track=ref)
    assert row["tc_detected"] is True and row["tc_match_frac"] > 0.5
    assert row["era5_category"] == 5
    assert row["blocking_detected"] is True
    assert row["nearest_block_days"] >= 5
    assert row["stall_hours"] >= 48
    assert row["compound_met"] is True
    # every comparison column is populated
    for col in rb.COMPARISON_COLUMNS:
        assert col in row
