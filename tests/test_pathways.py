# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Three-pathway classifier: Pathway A (circulation-stall, no steering anomaly needed), B (steering-
motion, no block needed), C (weak-steering stagnation), compound labelling, missing-steering is NOT
weak, and the mechanism-specific iconicity = max of eligible pathway scores."""

import numpy as np
import pandas as pd

from airwie import airwie_pipeline as ap
from airwie import blocking_enrichment as be
from airwie import config as cfgmod

PCFG = be.PATHWAY_DEFAULTS


def _track(n=14, start="2017-08-25", lat=30.0, lon=290.0):
    return pd.DataFrame(dict(time=pd.date_range(start, periods=n, freq="6h"),
                             lat=[lat] * n, lon=[lon] * n))


def _grid():
    blat = np.array([26.0, 28.0, 30.0, 32.0, 34.0])
    blon = np.array([286.0, 288.0, 290.0, 292.0, 294.0])
    btimes = pd.DatetimeIndex(pd.date_range("2017-08-22", periods=8, freq="D"))
    return blat, blon, btimes


def _steer(n, event_speed=6.0, clim_speed=6.0, anom_present=False, anom_mag=1.0,
           insufficient=False, deficit=0.0):
    return pd.DataFrame(dict(
        event_speed_ms=[event_speed] * n, clim_speed_ms=[clim_speed] * n,
        speed_deficit_ms=[deficit] * n, anom_mag_ms=[anom_mag] * n,
        anom_present=[anom_present] * n, insufficient=[insufficient] * n))


def _block_grid(nday=8, active_days=(3, 4, 5, 6), bid=1):
    bids = np.zeros((nday, 5, 5), np.int32)
    for d in active_days:
        bids[d, 2, 2] = bid                              # cell over the TC (30N, 290E)
    return bids


def _events(bid=1, zmax=2.5):
    return pd.DataFrame([dict(block_id=bid, max_zscore=zmax, duration_days=6, peak_area_km2=2e6,
                              start=pd.Timestamp("2017-08-24"), end=pd.Timestamp("2017-08-29"),
                              centroid_lat=30.0, centroid_lon=290.0)])


def test_pathway_A_circulation_stall_without_steering_anomaly():
    blat, blon, bt = _grid()
    tr = _track(14)
    stall = np.ones(14, bool); defl = np.zeros(14, bool)
    steer = _steer(14, event_speed=6.0, anom_present=False)       # no anomaly, not weak
    block_ids = np.zeros((8, 5, 5), np.int32); block_ids[:, 2, 2] = 1   # block near every day
    zscore = np.zeros((8, 5, 5), np.float32)
    r = be.classify_pathways(tr, stall, defl, steer, zscore, block_ids, bt, blat, blon, _events(),
                             radius_km=2000.0, pcfg=PCFG)
    assert r["pw_A_eligible"] and not r["pw_B_eligible"] and not r["pw_C_eligible"]
    assert r["pw_mechanisms"] == "circulation_stall" and r["pw_circulation_type"] == "block"
    assert r["pw_candidate"]


def test_pathway_B_steering_motion_without_block():
    blat, blon, bt = _grid()
    tr = _track(14)
    stall = np.zeros(14, bool); defl = np.zeros(14, bool); defl[4:12] = True   # sustained deflection
    steer = _steer(14, event_speed=8.0, anom_present=True, anom_mag=6.0)        # sustained anomaly
    block_ids = np.zeros((8, 5, 5), np.int32)                      # NO block
    zscore = np.zeros((8, 5, 5), np.float32)                       # NO ridge
    r = be.classify_pathways(tr, stall, defl, steer, zscore, block_ids, bt, blat, blon,
                             pd.DataFrame(columns=["block_id", "max_zscore", "start", "end"]),
                             radius_km=2000.0, pcfg=PCFG)
    assert r["pw_B_eligible"] and not r["pw_A_eligible"] and not r["pw_C_eligible"]
    assert r["pw_circulation_type"] == "steering_associated"       # steering-associated, not a block


def test_pathway_C_weak_steering_stall():
    blat, blon, bt = _grid()
    tr = _track(14)
    stall = np.ones(14, bool); defl = np.zeros(14, bool)
    steer = _steer(14, event_speed=1.5, anom_present=False)        # persistently WEAK absolute steering
    block_ids = np.zeros((8, 5, 5), np.int32)
    zscore = np.zeros((8, 5, 5), np.float32)
    r = be.classify_pathways(tr, stall, defl, steer, zscore, block_ids, bt, blat, blon,
                             pd.DataFrame(columns=["block_id", "max_zscore", "start", "end"]),
                             radius_km=2000.0, pcfg=PCFG)
    assert r["pw_C_eligible"] and not r["pw_A_eligible"] and not r["pw_B_eligible"]
    assert r["pw_C_abs_steering_min_ms"] <= 3.0


def test_missing_steering_is_not_weak():
    # insufficient steering (no reference) must NOT be read as weak steering -> Pathway C not eligible
    blat, blon, bt = _grid()
    tr = _track(14)
    stall = np.ones(14, bool); defl = np.zeros(14, bool)
    steer = _steer(14, event_speed=1.0, anom_present=False, insufficient=True)
    block_ids = np.zeros((8, 5, 5), np.int32); zscore = np.zeros((8, 5, 5), np.float32)
    r = be.classify_pathways(tr, stall, defl, steer, zscore, block_ids, bt, blat, blon,
                             pd.DataFrame(columns=["block_id", "max_zscore", "start", "end"]),
                             radius_km=2000.0, pcfg=PCFG)
    assert not r["pw_C_eligible"] and not r["pw_candidate"]


def test_compound_event_keeps_all_labels():
    blat, blon, bt = _grid()
    tr = _track(14)
    stall = np.ones(14, bool); defl = np.zeros(14, bool)
    steer = _steer(14, event_speed=6.0, anom_present=True, anom_mag=7.0)        # anomaly present
    block_ids = np.zeros((8, 5, 5), np.int32); block_ids[:, 2, 2] = 1           # block present
    zscore = np.zeros((8, 5, 5), np.float32)
    r = be.classify_pathways(tr, stall, defl, steer, zscore, block_ids, bt, blat, blon, _events(),
                             radius_km=2000.0, pcfg=PCFG)
    assert r["pw_A_eligible"] and r["pw_B_eligible"] and r["pw_is_compound"]
    assert "circulation_stall" in r["pw_mechanisms"] and "steering_motion" in r["pw_mechanisms"]


def test_pathway_iconicity_is_max_of_eligible():
    # a storm eligible only for weak-steering must not be penalised for lacking deflection/anomaly
    rows = [
        dict(sid="WEAK", season=2017, basin="NA", pw_A_eligible=False, pw_B_eligible=False, pw_C_eligible=True,
             pw_A_stall_hours=np.nan, pw_A_circ_strength_sigma=np.nan, pw_A_circ_persist_hours=np.nan,
             pw_A_coherence_hours=np.nan, pw_B_anom_mag_ms=np.nan, pw_B_anom_persist_hours=np.nan,
             stall_hours=72.0, sustained_deflection_deg=np.nan,
             pw_C_stall_hours=72.0, pw_C_abs_steering_min_ms=1.0, pw_C_speed_deficit_ms=4.0,
             pw_C_weak_persist_hours=60.0),
        dict(sid="BLK", season=2017, basin="NA", pw_A_eligible=True, pw_B_eligible=False, pw_C_eligible=False,
             pw_A_stall_hours=80.0, pw_A_circ_strength_sigma=3.0, pw_A_circ_persist_hours=70.0,
             pw_A_coherence_hours=60.0, pw_B_anom_mag_ms=np.nan, pw_B_anom_persist_hours=np.nan,
             stall_hours=80.0, sustained_deflection_deg=np.nan,
             pw_C_stall_hours=np.nan, pw_C_abs_steering_min_ms=np.nan, pw_C_speed_deficit_ms=np.nan,
             pw_C_weak_persist_hours=np.nan),
    ]
    weights = cfgmod.iconicity_weights_from(cfgmod.load_config())
    e = ap.add_pathway_iconicity(pd.DataFrame(rows), weights)
    w = e[e["sid"] == "WEAK"].iloc[0]
    assert np.isfinite(w["pw_iconicity"]) and w["pw_primary_mechanism"] == "weak_steering"
    assert np.isnan(w["pw_score_circulation_stall"])            # not eligible -> NaN, not a zero penalty
