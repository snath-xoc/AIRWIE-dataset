# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Regression: the snapshot generator must preserve the North-Atlantic IBTrACS basin code 'NA' for the
Atlantic reference storms (Harvey, Sandy, Allison, Ike), which pandas' default read_csv turns into NaN.
This is the bug that made those storms look like insufficient_data."""

import importlib.util
from pathlib import Path

import pandas as pd

from airwie import airwie_pipeline as ap

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_reference_snapshot.py"
NA_STORMS = {
    "2017228N14314": "Harvey (2017)",
    "2012296N14283": "Sandy (2012)",
    "2001157N28265": "Allison (2001)",
    "2008245N17323": "Ike (2008)",
}


def _load_snapshot_main():
    spec = importlib.util.spec_from_file_location("make_reference_snapshot", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.main


def _live_table():
    rows = []
    for sid, _ in NA_STORMS.items():
        season = int(sid[:4])
        for h in range(0, 24, 6):
            rows.append(dict(sid=sid, season=season, basin="NA",
                             time=pd.Timestamp(f"{season}-08-25") + pd.Timedelta(hours=h),
                             lat=25.0, lon=-80.0, wind_kt=70, steer_u=-5.0, steer_v=1.0))
    for h in range(0, 24, 6):                                # a non-Atlantic storm, unaffected by the bug
        rows.append(dict(sid="2010001W05150", season=2010, basin="WP",
                         time=pd.Timestamp("2010-09-01") + pd.Timedelta(hours=h),
                         lat=15.0, lon=150.0, wind_kt=60, steer_u=-8.0, steer_v=0.0))
    return pd.DataFrame(rows)


def test_snapshot_preserves_north_atlantic_basin(tmp_path):
    live = tmp_path / "tc_steering_reference_all.csv"
    _live_table().to_csv(live, index=False)
    # sanity: the default pandas read WOULD lose the NA basin (this is the bug being guarded)
    assert pd.read_csv(live)["basin"].isna().any()

    snap = tmp_path / "reference_snapshot.csv"
    _load_snapshot_main()(["--live", str(live), "--out", str(snap)])

    # the snapshot on disk keeps the NA code for every Atlantic storm, with steering values intact
    raw = pd.read_csv(snap, keep_default_na=False, na_values=[""])
    for sid in NA_STORMS:
        rows = raw[raw["sid"] == sid]
        assert len(rows) and (rows["basin"] == "NA").all(), f"{NA_STORMS[sid]} lost its basin"
        assert rows["steer_u"].notna().all()                # steering preserved, not re-extracted

    # and load_reference reads them back as NA (so the TC-conditioned match can find reference storms)
    ref = ap.load_reference(snap)
    for sid in NA_STORMS:
        assert (ref.loc[ref["sid"] == sid, "basin"] == "NA").all()
    assert not ref["basin"].isna().any()
