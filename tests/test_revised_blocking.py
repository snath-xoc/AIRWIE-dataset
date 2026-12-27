# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Revised selection sections 4-5: blocking evaluated independent of motion (the Catarina correction),
and basin-relative episode thresholds. The ERA5 block detection itself is not exercised here (it runs on
the VM); these tests pin the motion-INDEPENDENT association and the threshold plumbing."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from airwie import airwie_pipeline as ap
from airwie import blocking_enrichment as be
from airwie import config as cfgmod

ROOT = Path(__file__).resolve().parents[1]


def _track(lats, lons, start="2004-03-25", freq="6h"):
    t = pd.date_range(start, periods=len(lats), freq=freq)
    return pd.DataFrame(dict(time=t, lat=lats, lon=lons))


def _load_driver():
    spec = importlib.util.spec_from_file_location("blk", ROOT / "scripts" / "airwie_blocking_enrichment.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["blk"] = mod; spec.loader.exec_module(mod)
    return mod


def test_blocking_detected_independent_of_motion():
    # A storm moving STEADILY (no stall, no deflection -> NOT unusual motion) that nonetheless sits next to
    # a persistent block must still register blocking_detected=True. This is the section-4 correction that
    # would have let Catarina be evaluated.
    track = _track([30.0 + 0.0 * i for i in range(8)], [300.0 + 1.0 * i for i in range(8)])  # due-east, steady
    blat = np.array([28.0, 30.0, 32.0]); blon = np.array([300.0, 302.0, 304.0])
    btimes = pd.DatetimeIndex(["2004-03-25", "2004-03-26"])
    block_ids = np.zeros((2, 3, 3), np.int32); block_ids[:, 1, 1] = 7     # block near mid-track
    events = pd.DataFrame([dict(block_id=7, max_zscore=2.4, duration_days=6, peak_area_km2=2.0e6)])
    _dist, bid, near = be.associate_blocks_to_track(track, block_ids, btimes, blat, blon, radius_km=2000.0)
    dom, _ = be._dominant_block(bid, near, events)
    assert dom == 7 and near.any()                       # a qualifying block was found near the storm...
    # ...with no reliance on any motion flag (we never passed one)


def test_no_block_is_evaluated_not_missing():
    # A storm far from any block: blocking is EVALUATED (we looked) and the correct answer is "none found",
    # which must read as detected=False, never as missing/unevaluated.
    track = _track([5.0] * 6, [120.0] * 6)
    blat = np.array([28.0, 30.0, 32.0]); blon = np.array([300.0, 302.0, 304.0])
    btimes = pd.DatetimeIndex(["2004-03-25", "2004-03-26"])
    block_ids = np.zeros((2, 3, 3), np.int32); block_ids[:, 1, 1] = 7     # block on the far side of the globe
    events = pd.DataFrame([dict(block_id=7, max_zscore=2.4, duration_days=6, peak_area_km2=2.0e6)])
    _dist, bid, near = be.associate_blocks_to_track(track, block_ids, btimes, blat, blon, radius_km=2000.0)
    dom, _ = be._dominant_block(bid, near, events)
    assert not near.any() and dom == 0                   # evaluated, no qualifying object -> detected False


def test_basin_episode_threshold_overrides_episode_mask():
    # a genuine ~90 deg sustained turn: flagged as a deflection EPISODE under the fixed 60 deg threshold,
    # but NOT under a basin 95th-pct of 120 deg. The strict pointwise flag stays on the fixed threshold.
    icfg = cfgmod.interaction_cfg_from(cfgmod.load_config(None))
    east = [-80.0 + i for i in range(6)]
    tr = pd.DataFrame(dict(time=pd.date_range("2004-03-25", periods=11, freq="6h"),
                           lat=[20.0] * 6 + [20.0 + i for i in range(1, 6)],
                           lon=east + [-75.0] * 5))
    g_fixed, _ = ap.storm_motion(tr, icfg)
    g_basin, _ = ap.storm_motion(tr, icfg, episode_deflection_deg=120.0)
    assert g_fixed["deflection_episode"].any()           # fixed 60 deg: it's a deflection episode
    assert not g_basin["deflection_episode"].any()       # basin 120 deg: not unusual for that basin
    # strict pointwise flag unchanged by the basin override
    assert g_fixed["unusual_motion"].equals(g_basin["unusual_motion"])


def test_basin_episode_thresholds_helper():
    blk = _load_driver()
    th = {"NA": dict(status="ok", q95_stall_hours=48.0, q95_deflection_deg=168.0),
          "SA": dict(status="insufficient_reference", q95_stall_hours=np.nan, q95_deflection_deg=np.nan)}
    assert blk._basin_episode_thresholds(th, "NA") == (48.0, 168.0)
    assert blk._basin_episode_thresholds(th, "SA") == (None, None)     # sparse -> fixed thresholds kept
    assert blk._basin_episode_thresholds(th, "WP") == (None, None)     # unknown basin
    assert blk._basin_episode_thresholds(None, "NA") == (None, None)   # no table supplied


def test_load_basin_thresholds_keeps_na_basin(tmp_path):
    blk = _load_driver()
    p = tmp_path / "basin_motion_thresholds.csv"
    pd.DataFrame([dict(basin="NA", status="ok", q95_stall_hours=48.0, q95_deflection_deg=168.0),
                  dict(basin="SA", status="insufficient_reference", q95_stall_hours=np.nan,
                       q95_deflection_deg=np.nan)]).to_csv(p, index=False)
    m = blk._load_basin_thresholds(str(p))
    assert "NA" in m and m["NA"]["status"] == "ok"        # the 'NA' basin code survived as a string
    assert m["SA"]["status"] == "insufficient_reference"
