# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""AIRWIE pipeline: basin-NA fix, sustained deflection, insufficient-data status, assessment, budget cut,
exclusion, budget accounting, and the selection funnel."""

import numpy as np
import pandas as pd

from airwie import airwie_pipeline as ap
from airwie import config as cfgmod


def _icfg():
    return cfgmod.interaction_cfg_from(cfgmod.load_config())


def _ref_table(basin="NA"):
    # a target stalling storm T with strong steering, and >=5 background storms with weak steering nearby
    t = pd.date_range("2005-08-25", periods=12, freq="6h")
    rows = [dict(sid="T", season=2005, basin=basin, time=tt, lat=28.0, lon=-95.0, wind_kt=80,
                 steer_u=10.0, steer_v=0.0) for tt in t]
    for k in range(6):                                   # background reference storms, weak steering
        tb = pd.date_range(f"2001-08-2{k}", periods=5, freq="6h") if k < 4 else pd.date_range("2008-08-24", periods=5, freq="6h")
        for tt in tb:
            rows.append(dict(sid=f"B{k}", season=2001 + k, basin=basin, time=tt, lat=28.2, lon=-95.2,
                             wind_kt=60, steer_u=0.0, steer_v=0.0))
    return pd.DataFrame(rows)


def test_assess_stall_storm_reaches_pending_blocking():
    ref = _ref_table()
    storm = ref[ref["sid"] == "T"]
    rec = ap.assess_storm(storm, ref, _icfg(), compute_anomaly=True, n_boot=0)
    assert rec["motion_pass"] and rec["stall_hours"] >= 48            # stationary -> stall
    assert rec["steering_status"] == "present" and rec["steering_pass"]   # 10 m/s vs ~0 background
    assert rec["status"] == ap.ST_PENDING and "stall" in rec["motion_type"]
    assert rec["block_status"] == "pending_era5"                      # blocking left for the ERA5 stage


def test_basin_NA_is_not_coerced_to_nan(tmp_path):
    # pandas' default read_csv turns the North-Atlantic code "NA" into NaN; load_reference must not,
    # or Atlantic storms lose their basin and match zero TC-conditioned reference storms.
    p = tmp_path / "ref.csv"
    _ref_table("NA").to_csv(p, index=False)
    assert pd.read_csv(p)["basin"].isna().all()                      # the bug, if left unfixed
    ref = ap.load_reference(p)
    assert (ref["basin"] == "NA").all() and not ref["basin"].isna().any()
    rec = ap.assess_storm(ref[ref["sid"] == "T"], ref, _icfg(), compute_anomaly=True, n_boot=0)
    assert np.isfinite(rec["ref_storms_median"]) and rec["ref_storms_median"] >= 5
    assert np.isfinite(rec["max_steer_anom_ms"]) and rec["steering_pass"]


def test_insufficient_reference_flags_insufficient_data():
    # a stalling NA storm with only TWO background reference storms -> steering cannot be computed;
    # the storm must be flagged insufficient_data and kept, NOT silently rejected.
    ref = _ref_table()
    ref = ref[ref["sid"].isin(["T", "B0", "B1"])]                    # 2 reference storms < MIN_REFERENCE_STORMS
    rec = ap.assess_storm(ref[ref["sid"] == "T"], ref, _icfg(), compute_anomaly=True, n_boot=0)
    assert rec["motion_pass"]                                        # still a motion candidate
    assert rec["steering_status"] == "insufficient_data"
    assert rec["status"] == ap.ST_INSUFFICIENT                       # visible, not rejected


def test_budget_cut_respects_limit():
    t0 = pd.Timestamp("2000-06-01")
    ev = []
    for i in range(40):
        g = t0 + pd.Timedelta(days=5 * i)
        ev.append(dict(sid=f"S{i}", season=2000 + i // 20, basin="NA", genesis=g, lysis=g + pd.Timedelta(days=2),
                       motion_type="stall", stall_hours=100 - i, sustained_deflection_deg=50.0,
                       max_steer_anom_ms=5.0, peak_wind_kt=90, min_tccond_proj_ms=-2.0, ref_storms_median=20))
    events = pd.DataFrame(ev)
    ps, pe = pd.Timestamp("2000-01-01"), pd.Timestamp("2001-12-31")
    ranked = ap.select_under_budget(events, buffer_days=5, period_start=ps, period_end=pe, limit=0.05)
    sel = ranked[ranked["selected_under_budget"]]
    _, excl = ap.exclusion_from_events(sel, 5, ps, pe)
    total = len(pd.date_range(ps.normalize(), pe.normalize() + pd.Timedelta(hours=18), freq="6h"))
    assert len(excl) / total <= 0.05 + 1e-9                           # union stays within budget
    assert 0 < len(sel) < len(events)                                 # some cut, not all, not none
    assert ranked.iloc[0]["selected_under_budget"]                    # highest iconicity first
    assert ranked["iconicity"].is_monotonic_decreasing


def test_budget_accounting_and_aifs():
    ps, pe = pd.Timestamp("2000-01-01"), pd.Timestamp("2000-12-31")
    grid = pd.date_range(ps, pe + pd.Timedelta(hours=18), freq="6h")
    excl = grid[:100]
    b = ap.budget(excl, ps, pe)
    assert b["n_excluded_timestamps"] == 100 and b["aifs_training_example_fraction"] is None
    assert abs(b["provisional_timestamp_fraction"] - 100 / len(grid)) < 1e-4
    aifs = pd.Series(grid[:50])
    b2 = ap.budget(excl, ps, pe, aifs_sample_index=aifs, limit=0.05)
    assert b2["n_aifs_removed"] == 50 and b2["aifs_training_example_fraction"] == 1.0
    assert b2["aifs_within_limit"] is False


def test_load_reference_dedups_jittered_duplicate_rows(tmp_path):
    t = pd.date_range("2005-08-25", periods=6, freq="6h")
    jit = pd.to_timedelta("0.000040448s")
    one = pd.DataFrame([dict(sid="T", season=2005, basin="NA", time=tt + jit, lat=28.0,
                             lon=-95.0, wind_kt=80, steer_u=10.0, steer_v=0.0) for tt in t])
    doubled = pd.concat([one, one], ignore_index=True)
    p = tmp_path / "ref.csv"
    doubled.to_csv(p, index=False)
    ref = ap.load_reference(p)
    assert len(ref) == len(t)
    assert not ref.duplicated(subset=["sid", "time"]).any()
    assert (ref["time"].dt.minute == 0).all() and (ref["time"].dt.second == 0).all()
    rec = ap.assess_storm(ref, ref, _icfg(), compute_anomaly=False, n_boot=0)
    assert np.isfinite(rec["stall_hours"])


def test_selection_funnel_counts():
    rows = [
        dict(status=ap.ST_NO_MOTION, motion_pass=False, steering_pass=False),
        dict(status=ap.ST_INSUFFICIENT, motion_pass=True, steering_pass=False),
        dict(status=ap.ST_NO_STEER, motion_pass=True, steering_pass=False),
        dict(status=ap.ST_PENDING, motion_pass=True, steering_pass=True),
        dict(status=ap.ST_PENDING, motion_pass=True, steering_pass=True),
    ]
    a = pd.DataFrame(rows)
    a["blocking_pass"] = np.nan; a["interaction_pass"] = np.nan        # stage 1: blocking not done
    f = ap.selection_funnel(a)
    assert f["n_storms"] == 5 and f["unusual_motion"] == 4 and f["anomalous_steering"] == 2
    assert f["steering_insufficient_data"] == 1
    assert f["persistent_block"] is None and f["contemporaneous_interaction"] is None
    assert f["blocking_stage_done"] is False


def test_finalize_outputs_blocking_applied_and_intervals(tmp_path):
    # after the ERA5 stage some storms are `candidate`; finalize switches to the blocking_applied stage,
    # selects from the candidate set, catalogues them as `provisionally_selected`, and stores the REAL
    # interaction episode + block object dates (distinct from the storm lifetime).
    def row(sid, status, g, block_status, bpass, ipass):
        return dict(sid=sid, season=2015, basin="NA", genesis=g, lysis=g + pd.Timedelta(days=6),
                    n_points=24, peak_wind_kt=90, min_trans_kmh=3.0, stall_hours=72.0,
                    sustained_deflection_deg=np.nan, max_bearing_change_deg=120.0,
                    max_steer_anom_ms=6.0, min_tccond_proj_ms=-3.0, ref_storms_median=20,
                    n_steer_points=24, n_steer_insufficient=0,
                    block_id=(5 if bpass else 0), block_strength_sigma=2.4, block_duration_days=7,
                    min_tc_block_km=800.0, interaction_hours=(36.0 if ipass else 6.0),
                    interaction_start=(str(g + pd.Timedelta(days=2)) if ipass else None),
                    interaction_end=(str(g + pd.Timedelta(days=3, hours=12)) if ipass else None),
                    block_start=(str(g - pd.Timedelta(days=1)) if bpass else None),
                    block_end=(str(g + pd.Timedelta(days=5)) if bpass else None),
                    motion_type="stall", motion_pass=True, steering_status="present", steering_pass=True,
                    blocking_pass=bpass, interaction_pass=ipass, block_status=block_status,
                    status=status, selection_reason="stall 72h; steer_anom 6.0m/s")
    rows = [
        row("CAND1", ap.ST_CANDIDATE, pd.Timestamp("2015-07-01"), "block_interaction", True, True),
        row("CAND2", ap.ST_CANDIDATE, pd.Timestamp("2015-09-01"), "block_interaction", True, True),
        row("NOINT", ap.ST_NO_INTERACTION, pd.Timestamp("2015-08-01"), "block_near_no_interaction", True, False),
        row("NOBLK", ap.ST_NO_BLOCK, pd.Timestamp("2015-10-01"), "no_persistent_block", False, False),
    ]
    assessed = pd.DataFrame(rows).reindex(columns=ap.CANDIDATE_COLUMNS)
    res = ap.finalize_outputs(assessed, tmp_path, buffer_days=5,
                              period_start="2015-01-01", period_end="2015-12-31", limit=0.05)
    assert res["stage"] == "blocking_applied"
    assert res["funnel"]["blocking_stage_done"] and res["funnel"]["candidates"] == 2
    assert res["funnel"]["persistent_block"] == 3 and res["funnel"]["contemporaneous_interaction"] == 2
    import json
    bud = json.loads((tmp_path / "budget_summary.json").read_text())
    assert bud["stage"] == "blocking_applied" and bud["blocking_confirmation"] == "applied"
    assert bud["aifs_constraint_verified"] is False and bud["aifs_training_example_fraction"] is None
    events = pd.read_csv(tmp_path / "airwie_events.csv")
    assert set(events["sid"]) == {"CAND1", "CAND2"}              # only candidates are selectable
    cat = json.loads((tmp_path / "airwie_catalogue.json").read_text())
    assert cat and all(c["curation_status"] == "provisionally_selected" for c in cat)
    # the catalogue stores the REAL interaction episode + block dates, separate from the storm lifetime
    c0 = next(c for c in cat if c["event_id"] == "CAND1")
    assert c0["storm_start"] == "2015-07-01 00:00:00" and c0["storm_end"] == "2015-07-07 00:00:00"
    assert c0["interaction_start"] == "2015-07-03 00:00:00" and c0["interaction_end"] == "2015-07-04 12:00:00"
    assert c0["blocking_start"] == "2015-06-30 00:00:00" and c0["blocking_end"] == "2015-07-06 00:00:00"
    # exclusion windows still use the FULL lifetime +/-5 days, not the short interaction episode
    excl = pd.read_csv(tmp_path / "exclusion_dates.csv")
    assert pd.Timestamp(excl["exclusion_start"].min()) <= pd.Timestamp("2015-06-26")


def test_exclusion_timestamps_inside_windows():
    ev = pd.DataFrame([dict(sid="X", genesis=pd.Timestamp("2005-08-25"), lysis=pd.Timestamp("2005-08-28"))])
    merged, excl = ap.exclusion_from_events(ev, buffer_days=5, period_start="2005-01-01", period_end="2005-12-31")
    assert len(merged) == 1
    assert excl.min() >= pd.Timestamp("2005-08-20") and excl.max() <= pd.Timestamp("2005-09-02 18:00")
