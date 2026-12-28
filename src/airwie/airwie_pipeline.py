# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
AIRWIE v0.1 dataset-generation pipeline.

Turns the TC steering-reference table (scripts/build_tc_steering_reference.py output: one row per
historical TC position with its environmental steering vector) into a curated catalogue of candidate
iconic TC-blocking events and their ERA5 exclusion windows. It reuses the existing physical modules and
adds no new climatology, rarity model or analogue search (that is out of scope for v0.1).

Physical criteria (instruction 8), all computed from the reference table alone (no ERA5 needed):
  * UNUSUAL TC MOTION  -- sustained low translation speed (stall) OR a large sustained heading change
    (deflection), from airwie.tc_motion.
  * PERSISTENT ANOMALOUS STEERING  -- the TC's steering is anomalous relative to the steering other
    historical TCs experienced at a similar basin/location/season (airwie.tc_conditioned). A persistent,
    large, motion-opposing steering anomaly IS the signature a blocking ridge leaves in the steering
    field, so v0.1 detects the ridge through that signature.
The explicit Z500 blocking object (airwie.blocking_tracker) and the geometric dynamical-consistency
check (airwie.interaction) require ERA5 and are an OPTIONAL enrichment applied by the full run; in the
reference-only v0.1 run each event's `block_confirmed` is left False/`pending_era5` and the acceptance
rests on motion + steering anomaly. Thresholds come from configs/default.yaml `interaction`/`exclusion`
and are NOT tuned to any particular storm (instruction 8).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from airwie import tc_conditioned as tcc
from airwie.catalogue import EventRecord, save_catalogue
from airwie.exclusion import build_windows, merge_intervals
from airwie.tc_motion import (max_duration_below, sustained_run_mask,
                              sustained_track_deflection, track_deflection,
                              translation_velocity)

STEP_HOURS = 6

# Full candidate catalogue (ALL assessed storms stay visible, including rejected and insufficient-data).
CANDIDATE_COLUMNS = [
    "sid", "season", "basin", "genesis", "lysis", "n_points", "peak_wind_kt",
    # unusual motion
    "min_trans_kmh", "stall_hours", "sustained_deflection_deg", "max_bearing_change_deg",
    # anomalous steering
    "max_steer_anom_ms", "min_tccond_proj_ms", "ref_storms_median", "n_steer_points", "n_steer_insufficient",
    # STRICT blocking / interaction (same-timestamp, dominant block; preserved unchanged)
    "block_id", "block_strength_sigma", "block_duration_days", "min_tc_block_km", "interaction_hours",
    # exact strict episode windows (distinct from the full storm lifetime genesis..lysis above)
    "interaction_start", "interaction_end", "block_start", "block_end",
    # blocking evaluated for ALL storms (revised milestone): motion-independent of the strict gate, so
    # blocking_detected can be True while strict motion_pass is False. Never read a missing value as "no
    # blocking" -- blocking_evaluated False means the storm was not assessed (e.g. too short a track).
    "blocking_evaluated", "blocking_detected",
    # per-basin episode thresholds actually applied to this storm (revised milestone)
    "basin_episode_stall_min_hours", "basin_episode_deflection_deg",
    # EPISODE-based interaction (parallel classifier; circulation may be a block OR a ridge, kept distinct)
    "episode_pass", "episode_status", "episode_circulation_type", "episode_interaction_hours",
    "n_motion_episodes", "episode_block_id", "episode_block_sigma", "episode_ridge_max_sigma",
    "motion_episode_start", "motion_episode_end", "circulation_start", "circulation_end",
    "anomaly_start", "anomaly_end", "episode_interaction_start", "episode_interaction_end",
    # PATHWAY classifier (revised): three parallel mechanisms (A circulation-stall, B steering-motion,
    # C weak-steering stagnation), mechanism-specific iconicity, global + stratified selection.
    "pw_candidate", "pw_A_eligible", "pw_B_eligible", "pw_C_eligible",
    "pw_mechanisms", "pw_is_compound", "pw_primary_mechanism", "pw_circulation_type",
    "pw_A_stall_hours", "pw_A_circ_strength_sigma", "pw_A_circ_persist_hours", "pw_A_coherence_hours",
    "pw_B_anom_mag_ms", "pw_B_anom_persist_hours", "pw_B_stall_hours", "pw_B_has_deflection",
    "pw_C_stall_hours", "pw_C_abs_steering_min_ms", "pw_C_speed_deficit_ms", "pw_C_weak_persist_hours",
    "pw_circulation_start", "pw_circulation_end", "pw_steering_start", "pw_steering_end",
    "pw_weak_start", "pw_weak_end", "pw_interaction_start", "pw_interaction_end",
    "pw_score_circulation_stall", "pw_score_steering_motion", "pw_score_weak_steering", "pw_iconicity",
    "pw_global_rank", "pw_rank_circulation_stall", "pw_rank_steering_motion", "pw_rank_weak_steering",
    "pw_selected_global", "pw_selected_stratified", "pw_status",
    # per-criterion pass/fail + final status (the STRICT classifier drives `status`)
    "motion_type", "motion_pass", "steering_status", "steering_pass",
    "blocking_pass", "interaction_pass", "block_status",
    "status", "selection_reason",
]

# Final per-storm status taxonomy.
ST_NO_MOTION = "no_unusual_motion"            # failed criterion 1
ST_INSUFFICIENT = "insufficient_data"          # motion ok but steering anomaly could not be computed
ST_NO_STEER = "steering_not_anomalous"         # motion ok, steering computed but below threshold
ST_PENDING = "pending_blocking"                # motion + steering ok, awaiting the ERA5 blocking stage
# A storm passing motion + steering + a contemporaneous block is an automated CANDIDATE interaction, NOT
# a scientifically accepted event: the physical interaction still has to be reviewed (the validation
# figures). Budget-selected candidates are catalogued as `provisionally_selected`.
ST_CANDIDATE = "candidate"                      # motion + steering + contemporaneous block (stage 2)
ST_ACCEPTED = ST_CANDIDATE                      # backwards-compatible alias (do not use in new code)
ST_NO_BLOCK = "no_persistent_block"            # stage 2: no persistent block near the storm
ST_NO_INTERACTION = "no_temporal_interaction"  # stage 2: block near but not contemporaneous long enough
CURATION_SELECTED = "provisionally_selected"   # catalogue status for budget-selected candidates


def load_reference(path):
    """Read the reference table, normalise jittery timestamps to exact hours, sort.

    IMPORTANT basin fix: pandas' ``read_csv`` treats the literal string ``"NA"`` as a missing value by
    default, so the North-Atlantic basin code is silently turned into NaN. That is why Atlantic storms
    (Harvey, Sandy, ...) lost their basin label, matched zero TC-conditioned reference storms (NaN != NaN)
    and produced no steering anomaly. We therefore disable NaN-coercion for the string ``basin`` column
    (only the real empty string counts as missing there) while leaving numeric NaN parsing untouched for
    every other column. The reference generator always writes a basin, so no genuine value is lost.
    """
    # keep_default_na=False stops "NA" (and "N/A", "NULL", ...) being coerced to NaN, so the basin
    # code survives as a string; we still treat a genuinely empty cell as missing for numeric columns.
    df = pd.read_csv(path, keep_default_na=False, na_values=["", "NaN", "nan", "NULL", "null", "#N/A"])
    df["time"] = pd.DatetimeIndex(pd.to_datetime(df["time"])).round("h")
    # The reference file can contain exact duplicate rows (e.g. a resumed
    # combine step re-appending per-year parts). After rounding the sub-second
    # jitter to the hour these collapse to identical (sid, time) pairs, which
    # would otherwise put dt=0 between consecutive track points and break the
    # translation-velocity calculation. Exact dupes carry no conflicting
    # steering, so dropping them is lossless.
    df = df.drop_duplicates(subset=["sid", "time"], keep="first").reset_index(drop=True)
    return df.sort_values(["sid", "time"]).reset_index(drop=True)


def completed_years(ref_df, drop_last=False):
    years = sorted(int(y) for y in ref_df["season"].unique())
    return years[:-1] if (drop_last and len(years) > 1) else years


def storm_motion(storm_df, icfg, step_hours=STEP_HOURS,
                 episode_stall_min_hours=None, episode_deflection_deg=None):
    """Per-point motion frame for one storm (6-hourly): translation speed, sustained deflection, and the
    motion flags. Returns (g6, summary dict). Two per-point motion masks are produced and kept distinct:

    BASIN-RELATIVE OPTION (revised AIRWIE): `episode_stall_min_hours` / `episode_deflection_deg`, when
    given, replace the FIXED stall-duration / deflection thresholds *for the EPISODE masks only* (the
    basin-specific 95th percentiles from airwie.basin_motion). The STRICT pointwise flag and the summary
    is_stall/is_deflection/motion_pass stay on the fixed icfg thresholds, so the strict classifier is
    unchanged and remains available for comparison. Defaults (None) reproduce the original behaviour.

      * `unusual_motion` -- the POINTWISE flag (speed <= stall_speed OR sustained_deflection >= threshold
        at that point). Unchanged; it is what the STRICT classifier consumes.
      * `unusual_episode` -- EPISODE membership: a point is True only if it belongs to a *sustained*
        stall episode (a >= stall_min_hours low-speed run, via tc_motion.sustained_run_mask) or to a
        sustained-deflection episode (contiguous points at/above the deflection threshold -- the
        sustained_track_deflection value is already a windowed, coherence-checked measure, so these are
        not isolated crossings). This is what the EPISODE classifier consumes, so a single brief
        <=8 km/h slowdown that is not part of a 48 h stall no longer counts as unusual motion.

    Storm-level summary statistics (stall_hours, sustained_deflection_deg, motion_pass, ...) are computed
    exactly as before and are unchanged."""
    g = storm_df.sort_values("time").reset_index(drop=True)
    g6 = g[pd.DatetimeIndex(g["time"]).hour % step_hours == 0].reset_index(drop=True)
    if len(g6) < 3:
        g6 = g
    mv = translation_velocity(g6)
    sdf = sustained_track_deflection(g6.rename(columns={"lat": "lat", "lon": "lon"}),
                                     window_hours=icfg["deflection_window_hours"],
                                     min_speed_kmh=icfg["deflection_min_speed_kmh"])
    raw = track_deflection(g6.rename(columns={"lat": "lat", "lon": "lon"}),
                           window_hours=icfg["deflection_window_hours"])["abs_bearing_change"]
    sust = sdf["sustained_deflection_deg"].to_numpy()
    speed = mv["trans_speed_kmh"].to_numpy()
    stall_h = max_duration_below(mv["trans_speed_kmh"], mv["time"], icfg["stall_speed_kmh"])[0]
    max_sust = float(np.nanmax(sust)) if np.isfinite(sust).any() else np.nan
    max_raw = float(np.nanmax(raw)) if raw.notna().any() else np.nan
    is_stall = np.isfinite(stall_h) and stall_h >= icfg["stall_min_hours"]
    is_defl = np.isfinite(max_sust) and max_sust >= icfg["deflection_deg"]
    # pointwise flag (STRICT classifier): near-stationary OR a sustained heading change at that point
    unusual = ((speed <= icfg["stall_speed_kmh"]) | (np.nan_to_num(sust, nan=0.0) >= icfg["deflection_deg"]))
    # episode-membership flag (EPISODE classifier): only points inside a SUSTAINED stall or deflection.
    # Basin-relative thresholds override the fixed ones here when supplied (strict flag above is untouched).
    ep_stall_min = icfg["stall_min_hours"] if episode_stall_min_hours is None else float(episode_stall_min_hours)
    ep_defl_thr = icfg["deflection_deg"] if episode_deflection_deg is None else float(episode_deflection_deg)
    stall_episode = sustained_run_mask(speed <= icfg["stall_speed_kmh"], g6["time"], min_hours=ep_stall_min)
    deflection_episode = np.nan_to_num(sust, nan=0.0) >= ep_defl_thr
    unusual_episode = stall_episode | deflection_episode
    out = g6.copy()
    out["unusual_motion"] = unusual
    out["stall_episode"] = stall_episode
    out["deflection_episode"] = deflection_episode
    out["unusual_episode"] = unusual_episode
    summary = dict(
        n_points=len(g6),
        min_trans_kmh=round(float(np.nanmin(speed)), 2) if np.isfinite(speed).any() else np.nan,
        stall_hours=round(float(stall_h), 1),
        sustained_deflection_deg=round(max_sust, 1) if np.isfinite(max_sust) else np.nan,
        max_bearing_change_deg=round(max_raw, 1) if np.isfinite(max_raw) else np.nan,
        is_stall=bool(is_stall), is_deflection=bool(is_defl), motion_pass=bool(is_stall or is_defl),
    )
    return out, summary


def storm_steering_anomaly(g6, ref_table, icfg, sid, season, basin, n_boot=0):
    """Per-point TC-conditioned steering anomaly for one storm. Returns (per_point_present, summary).
    `present` is a bool array aligned with g6; a point whose reference pool is insufficient is NOT
    counted as present and is tallied separately so storms with no usable reference can be flagged
    `insufficient_data` rather than silently rejected.

    CLIMATOLOGY CHOICE (see the reviewer note): this global classifier uses the TC-CONDITIONED steering
    climatology (airwie.tc_conditioned), because it is cheap -- it is built from the existing TC-position
    reference table with no extra ERA5 I/O. The UNCONDITIONAL atmospheric steering climatology
    (airwie.steering.climatological_steering) is NOT available as a stored repository output: it is
    computed live from ERA5 (~30 years of day-of-year steering per location) and is only affordable for a
    handful of storms (the Harvey/Sandy/Allison/Ike diagnostics). Making it the PRIMARY global reference
    needs a precomputed gridded day-of-year steering climatology (a one-time ERA5 pass) that does not yet
    exist; until it does, TC-conditioned is the primary and the unconditional anomaly stays a per-storm
    diagnostic."""
    present = np.zeros(len(g6), bool)
    anoms, projs, nst = [], [], []
    n_insuff = 0
    for i, (_, p) in enumerate(g6.iterrows()):
        clim = tcc.tc_conditioned_climatology(ref_table, p["lat"], p["lon"], p["time"], basin,
                                              exclude_sid=sid, exclude_year=season, n_boot=n_boot)
        if clim.get("insufficient", True):
            n_insuff += 1
        a = tcc.conditioned_anomaly(p["steer_u"], p["steer_v"], clim)
        if not clim.get("insufficient", True) and np.isfinite(a["anom_mag"]):
            anoms.append(a["anom_mag"])
            present[i] = a["anom_mag"] >= icfg["anomaly_min_ms"]
        if a["proj_reliable"] and np.isfinite(a["proj"]):
            projs.append(a["proj"])
        nst.append(clim["n_storms"])
    summary = dict(
        max_steer_anom_ms=round(float(np.nanmax(anoms)), 2) if anoms else np.nan,
        min_tccond_proj_ms=round(float(np.nanmin(projs)), 2) if projs else np.nan,
        ref_storms_median=round(float(np.nanmedian(nst)), 0) if nst else np.nan,
        n_steer_points=len(g6), n_steer_insufficient=int(n_insuff),
        n_usable=len(anoms),
    )
    return present, summary


def steering_series(g6, ref_table, icfg, sid, season, basin, n_boot=0):
    """Per-point steering diagnostics for the pathway classifier (reference-only, no ERA5). For each
    track point: the event steering speed |V_event|, the TC-conditioned CLIMATOLOGICAL steering speed
    |V_clim|, the speed deficit (|V_clim| - |V_event|), the steering-VECTOR anomaly magnitude, and an
    explicit `insufficient` flag. Missing steering (insufficient reference) is flagged, NEVER silently
    read as weak steering. Returns a DataFrame aligned with g6."""
    recs = []
    for _, p in g6.iterrows():
        clim = tcc.tc_conditioned_climatology(ref_table, p["lat"], p["lon"], p["time"], basin,
                                              exclude_sid=sid, exclude_year=season, n_boot=n_boot)
        insuff = bool(clim.get("insufficient", True))
        a = tcc.conditioned_anomaly(p["steer_u"], p["steer_v"], clim)
        ev_speed = float(np.hypot(p["steer_u"], p["steer_v"]))
        cl_speed = float(np.hypot(clim.get("clim_u", np.nan), clim.get("clim_v", np.nan)))
        deficit = (cl_speed - ev_speed) if (not insuff and np.isfinite(cl_speed)) else np.nan
        recs.append(dict(time=p["time"], lat=p["lat"], lon=p["lon"],
                         event_speed_ms=round(ev_speed, 3),
                         clim_speed_ms=round(cl_speed, 3) if np.isfinite(cl_speed) else np.nan,
                         speed_deficit_ms=round(deficit, 3) if np.isfinite(deficit) else np.nan,
                         anom_mag_ms=(a["anom_mag"] if not insuff else np.nan),
                         anom_present=bool(not insuff and np.isfinite(a["anom_mag"])
                                          and a["anom_mag"] >= icfg["anomaly_min_ms"]),
                         insufficient=insuff))
    return pd.DataFrame(recs)


def steering_anomaly_series(g6, ref_table, icfg, sid, season, basin, n_boot=0):
    """Per-point TC-conditioned steering-anomaly VECTORS for the validation figures. Returns a DataFrame
    aligned with g6 (time, lat, lon, anom_u_ms, anom_v_ms, anom_mag_ms, present) — the (u, v) anomaly to
    draw as a quiver along the track. Reuses the same TC-conditioned climatology as the detector."""
    recs = []
    for _, p in g6.iterrows():
        clim = tcc.tc_conditioned_climatology(ref_table, p["lat"], p["lon"], p["time"], basin,
                                              exclude_sid=sid, exclude_year=season, n_boot=n_boot)
        a = tcc.conditioned_anomaly(p["steer_u"], p["steer_v"], clim)
        usable = not clim.get("insufficient", True) and np.isfinite(a["anom_mag"])
        recs.append(dict(time=p["time"], lat=p["lat"], lon=p["lon"],
                         anom_u_ms=a["anom_u"] if usable else np.nan,
                         anom_v_ms=a["anom_v"] if usable else np.nan,
                         anom_mag_ms=a["anom_mag"] if usable else np.nan,
                         present=bool(usable and a["anom_mag"] >= icfg["anomaly_min_ms"])))
    return pd.DataFrame(recs)


def _blank_blocking():
    return dict(block_id=np.nan, block_strength_sigma=np.nan, block_duration_days=np.nan,
                min_tc_block_km=np.nan, interaction_hours=np.nan,
                interaction_start=None, interaction_end=None, block_start=None, block_end=None,
                episode_pass=np.nan, episode_status="pending_era5", episode_circulation_type=None,
                episode_interaction_hours=np.nan, n_motion_episodes=np.nan, episode_block_id=np.nan,
                episode_block_sigma=np.nan, episode_ridge_max_sigma=np.nan,
                motion_episode_start=None, motion_episode_end=None, circulation_start=None,
                circulation_end=None, anomaly_start=None, anomaly_end=None,
                episode_interaction_start=None, episode_interaction_end=None,
                blocking_pass=np.nan, interaction_pass=np.nan, block_status="pending_era5",
                **_blank_pathways())


def _blank_pathways():
    d = dict(pw_candidate=np.nan, pw_A_eligible=np.nan, pw_B_eligible=np.nan, pw_C_eligible=np.nan,
             pw_mechanisms=None, pw_is_compound=np.nan, pw_primary_mechanism=None, pw_circulation_type=None,
             pw_B_has_deflection=np.nan, pw_status="pending_era5")
    for c in ("pw_A_stall_hours", "pw_A_circ_strength_sigma", "pw_A_circ_persist_hours", "pw_A_coherence_hours",
              "pw_B_anom_mag_ms", "pw_B_anom_persist_hours", "pw_B_stall_hours",
              "pw_C_stall_hours", "pw_C_abs_steering_min_ms", "pw_C_speed_deficit_ms", "pw_C_weak_persist_hours",
              "pw_score_circulation_stall", "pw_score_steering_motion", "pw_score_weak_steering", "pw_iconicity",
              "pw_global_rank", "pw_rank_circulation_stall", "pw_rank_steering_motion", "pw_rank_weak_steering"):
        d[c] = np.nan
    for c in ("pw_circulation_start", "pw_circulation_end", "pw_steering_start", "pw_steering_end",
              "pw_weak_start", "pw_weak_end", "pw_interaction_start", "pw_interaction_end"):
        d[c] = None
    d["pw_selected_global"] = np.nan
    d["pw_selected_stratified"] = np.nan
    return d


def assess_storm(storm_df, ref_table, icfg, compute_anomaly=True, n_boot=0, step_hours=STEP_HOURS):
    """One storm -> a full catalogue record (reference-only / stage 1). Blocking fields are left as
    `pending_era5` placeholders for the ERA5 enrichment stage. Rejected and insufficient-data storms are
    returned too (kept visible), with a `status` explaining why."""
    g = storm_df.sort_values("time").reset_index(drop=True)
    sid = g["sid"].iloc[0]; season = int(g["season"].iloc[0]); basin = g["basin"].iloc[0]
    g6, mo = storm_motion(g, icfg, step_hours)

    max_anom = np.nan; steer = dict(max_steer_anom_ms=np.nan, min_tccond_proj_ms=np.nan,
                                    ref_storms_median=np.nan, n_steer_points=len(g6),
                                    n_steer_insufficient=np.nan, n_usable=0)
    steering_status = "not_evaluated"
    if compute_anomaly and mo["motion_pass"]:
        _, steer = storm_steering_anomaly(g6, ref_table, icfg, sid, season, basin, n_boot=n_boot)
        max_anom = steer["max_steer_anom_ms"]
        if steer["n_usable"] == 0:
            steering_status = "insufficient_data"
        elif np.isfinite(max_anom) and max_anom >= icfg["anomaly_min_ms"]:
            steering_status = "present"
        else:
            steering_status = "absent"

    steering_pass = steering_status == "present"
    if not mo["motion_pass"]:
        status = ST_NO_MOTION
    elif steering_status == "insufficient_data":
        status = ST_INSUFFICIENT
    elif not steering_pass:
        status = ST_NO_STEER
    else:
        status = ST_PENDING                               # awaits the ERA5 blocking stage

    motion_type = "+".join([t for t, f in [("stall", mo["is_stall"]),
                                           ("deflection", mo["is_deflection"])] if f]) or "none"
    bits = []
    if mo["is_stall"]:
        bits.append(f"stall {mo['stall_hours']:.0f}h")
    if mo["is_deflection"]:
        bits.append(f"deflection {mo['sustained_deflection_deg']:.0f}deg")
    if steering_pass:
        bits.append(f"steer_anom {max_anom:.1f}m/s")
    rec = dict(
        sid=sid, season=season, basin=basin, genesis=g["time"].min(), lysis=g["time"].max(),
        n_points=mo["n_points"],
        peak_wind_kt=round(float(g["wind_kt"].max()), 1) if g["wind_kt"].notna().any() else np.nan,
        min_trans_kmh=mo["min_trans_kmh"], stall_hours=mo["stall_hours"],
        sustained_deflection_deg=mo["sustained_deflection_deg"], max_bearing_change_deg=mo["max_bearing_change_deg"],
        max_steer_anom_ms=steer["max_steer_anom_ms"], min_tccond_proj_ms=steer["min_tccond_proj_ms"],
        ref_storms_median=steer["ref_storms_median"], n_steer_points=steer["n_steer_points"],
        n_steer_insufficient=steer["n_steer_insufficient"],
        motion_type=motion_type, motion_pass=mo["motion_pass"],
        steering_status=steering_status, steering_pass=bool(steering_pass),
        status=status, selection_reason="; ".join(bits),
    )
    rec.update(_blank_blocking())
    return rec


def assess_year(ref_df, year, icfg, n_boot=0, step_hours=STEP_HOURS):
    """All storms of one season -> candidate records DataFrame. ref_df is the full reference table."""
    ref_table = ref_df                                   # climatology is drawn from the whole table
    recs = []
    for sid, g in ref_df[ref_df["season"] == year].groupby("sid"):
        recs.append(assess_storm(g, ref_table, icfg, compute_anomaly=True, n_boot=n_boot, step_hours=step_hours))
    return pd.DataFrame(recs).reindex(columns=CANDIDATE_COLUMNS) if recs else pd.DataFrame(columns=CANDIDATE_COLUMNS)


def add_iconicity(events_df):
    """Transparent iconicity score = sum of the rank-percentiles of the physical severity diagnostics
    (stall hours, |deflection|, steering-anomaly magnitude). No rarity model -- just an ordering of the
    existing physical features, so the budget cut takes the most physically extreme events first."""
    e = events_df.copy()
    score = np.zeros(len(e))
    for col in ["stall_hours", "sustained_deflection_deg", "max_steer_anom_ms"]:
        v = pd.to_numeric(e[col], errors="coerce")
        score = score + v.rank(pct=True).fillna(0.0).to_numpy()
    e["iconicity"] = np.round(score, 4)
    return e.sort_values("iconicity", ascending=False).reset_index(drop=True)


def _as_bool(series):
    """Coerce a column to a boolean numpy array, tolerant of the str 'True'/'False' that a CSV round-trip
    produces and of NaN (-> False)."""
    return series.map(lambda v: v is True or str(v).strip().lower() in ("true", "1", "1.0")).to_numpy()


def selection_funnel(assessed):
    """Instruction-5 funnel: how many storms survive each criterion, in sequence.
    Blocking/interaction counts are None until the ERA5 enrichment stage has filled them."""
    a = assessed
    n = len(a)
    motion = int(_as_bool(a["motion_pass"]).sum())
    insuff = int((a["status"] == ST_INSUFFICIENT).sum())
    steering = int(_as_bool(a["steering_pass"]).sum())
    blocking_done = "block_status" in a and (a["block_status"].astype(str) != "pending_era5").any()
    block = int(_as_bool(a["blocking_pass"]).sum()) if blocking_done else None
    interaction = int(_as_bool(a["interaction_pass"]).sum()) if blocking_done else None
    return dict(
        n_storms=n,
        unusual_motion=motion,
        anomalous_steering=steering,
        steering_insufficient_data=insuff,
        persistent_block=block,
        contemporaneous_interaction=interaction,
        candidates=int((a["status"] == ST_CANDIDATE).sum()),   # passed all automated criteria (not yet reviewed)
        blocking_stage_done=bool(blocking_done),
    )


def select_under_budget(events_df, buffer_days, period_start, period_end, limit=0.05, step_hours=STEP_HOURS):
    """
    Greedy budget cut (instruction 9 / the sifting question): take accepted events in iconicity order and
    keep each whose addition leaves the UNION of +/-buffer_days exclusion windows within `limit` of the
    6-hourly ERA5 timestamps. Overlapping windows are nearly free, so cheap events still fit after the
    expensive ones. Returns events_df with `iconicity`, `rank`, `selected_under_budget`.
    NOTE: this enforces the limit on the PROVISIONAL timestamp fraction; the real AIFS training-example
    limit is enforced in `budget()` once a sample index is supplied.
    """
    e = add_iconicity(events_df)
    grid = pd.date_range(pd.Timestamp(period_start).normalize(),
                         pd.Timestamp(period_end).normalize() + pd.Timedelta(hours=18), freq=f"{step_hours}h")
    total = len(grid)
    cap = int(np.floor(limit * total))
    covered = np.zeros(total, bool)
    selected = []
    buf = pd.Timedelta(days=buffer_days)
    for _, ev in e.iterrows():
        w0 = pd.Timestamp(ev["genesis"]) - buf
        w1 = pd.Timestamp(ev["lysis"]) + buf
        ts = np.asarray((grid >= w0) & (grid <= w1))        # resolution-safe boolean mask
        if int((covered | ts).sum()) <= cap:
            covered |= ts
            selected.append(ev["sid"])
    e["rank"] = np.arange(1, len(e) + 1)
    e["selected_under_budget"] = e["sid"].isin(selected)
    return e


def exclusion_from_events(events_df, buffer_days, period_start, period_end, step_hours=STEP_HOURS):
    """Accepted events -> merged exclusion windows, exclusion-date ranges, and the 6-hourly ERA5
    timestamps inside the union over [period_start, period_end]."""
    if len(events_df) == 0:
        return pd.DataFrame(columns=["win_start", "win_end"]), pd.DatetimeIndex([])
    intervals = list(zip(pd.to_datetime(events_df["genesis"]), pd.to_datetime(events_df["lysis"])))
    merged = merge_intervals(build_windows(intervals, buffer_days))
    grid = pd.date_range(pd.Timestamp(period_start).normalize(), pd.Timestamp(period_end).normalize() + pd.Timedelta(hours=18),
                         freq=f"{step_hours}h")
    mask = np.zeros(len(grid), bool)
    for _, w in merged.iterrows():
        mask |= (grid >= w["win_start"]) & (grid <= w["win_end"])
    return merged, grid[mask]


def budget(excluded_ts, period_start, period_end, step_hours=STEP_HOURS, aifs_sample_index=None, limit=0.05):
    """Provisional exclusion fraction (6-hourly ERA5 timestamps) + the AIFS training-example fraction
    once a sample index is supplied. The 5% limit is enforced on the AIFS fraction (instruction 9)."""
    grid = pd.date_range(pd.Timestamp(period_start).normalize(), pd.Timestamp(period_end).normalize() + pd.Timedelta(hours=18),
                         freq=f"{step_hours}h")
    total_6h = len(grid)
    n_excl = len(excluded_ts)
    prov = n_excl / total_6h if total_6h else np.nan
    out = dict(
        provisional_timestamp_fraction=round(prov, 5), n_excluded_timestamps=n_excl, n_total_timestamps=total_6h,
        period=[str(pd.Timestamp(period_start).date()), str(pd.Timestamp(period_end).date())], step_hours=step_hours,
        limit=limit, aifs_training_example_fraction=None, aifs_within_limit=None,
        note=("Provisional fraction is excluded 6-hourly ERA5 timestamps / total; it is NOT the AIFS "
              "training-example fraction. The 5% limit is enforced on the AIFS fraction, which needs the "
              "training sample index (input/target pairs, autoregressive rollout, union of removed samples)."),
    )
    if aifs_sample_index is not None:
        idx = pd.DatetimeIndex(pd.to_datetime(aifs_sample_index)).round("h")
        excl_set = set(pd.DatetimeIndex(excluded_ts))
        removed = int(idx.isin(excl_set).sum())
        frac = removed / len(idx) if len(idx) else np.nan
        out.update(aifs_training_example_fraction=round(frac, 5), n_aifs_samples=len(idx),
                   n_aifs_removed=removed, aifs_within_limit=bool(frac <= limit))
    return out


# --------------------------------------------------------------------------- shared output writing
TYPE_MAP = {"stall": "blocking_associated_stall", "deflection": "blocking_associated_deflection",
            "stall+deflection": "blocking_associated_both"}


def _f(x):
    return None if pd.isna(x) else float(x)


def _atomic_csv(df, path):
    tmp = str(path) + ".tmp"
    df.to_csv(tmp, index=False)
    Path(tmp).replace(path)


def _s(x):
    """None-safe string for an optional timestamp field."""
    return None if x is None or (isinstance(x, float) and pd.isna(x)) or pd.isna(x) else str(x)


def write_catalogue(selected, path):
    """Curated (budget-selected) events -> catalogue.EventRecords JSON.

    The storm LIFETIME (genesis..lysis) and the actual TC-block INTERACTION episode are recorded
    separately: `storm_start/end` is the full lifetime (and is what the +/-5-day exclusion window uses),
    while `interaction_start/end` is the exact qualifying episode and `blocking_start/end` + `block_id`
    identify the blocking object. Selected events are `provisionally_selected`, not `accepted`."""
    recs = []
    for _, e in selected.iterrows():
        # fall back to the lifetime only if the episode was not recorded (older rows); keep them distinct
        inter_start = _s(e.get("interaction_start")) or str(e["genesis"])
        inter_end = _s(e.get("interaction_end")) or str(e["lysis"])
        recs.append(EventRecord(
            event_id=str(e["sid"]), storm_name=str(e["sid"]), year=int(e["season"]),
            event_type=TYPE_MAP.get(e["motion_type"], ""),
            storm_start=str(e["genesis"]), storm_end=str(e["lysis"]),
            interaction_start=inter_start, interaction_end=inter_end,
            blocking_start=_s(e.get("block_start")), blocking_end=_s(e.get("block_end")),
            selection_reason=str(e.get("selection_reason", "")),
            physical_features=dict(
                basin=e["basin"], iconicity=_f(e.get("iconicity")), peak_wind_kt=_f(e.get("peak_wind_kt")),
                stall_hours=_f(e.get("stall_hours")), sustained_deflection_deg=_f(e.get("sustained_deflection_deg")),
                max_steer_anom_ms=_f(e.get("max_steer_anom_ms")), min_tccond_proj_ms=_f(e.get("min_tccond_proj_ms")),
                block_id=_f(e.get("block_id")), block_strength_sigma=_f(e.get("block_strength_sigma")),
                block_duration_days=_f(e.get("block_duration_days")), min_tc_block_km=_f(e.get("min_tc_block_km")),
                interaction_hours=_f(e.get("interaction_hours")), ref_storms_median=_f(e.get("ref_storms_median"))),
            reference_sources=["IBTrACS", "ERA5 (steering)", "ERA5 (Z500 blocking)", "tc_steering_reference"],
            curation_status=CURATION_SELECTED).validate())
    save_catalogue(recs, path)
    return recs


def finalize_outputs(assessed, out, buffer_days, period_start, period_end, limit=0.05,
                     aifs_index=None, years=None):
    """Write the full candidate catalogue, funnel, ranked events, exclusion windows, catalogue and
    budget summary from an assessed table. Shared by the stage-1 (motion+steering) and stage-2 (ERA5
    blocking) scripts. If any storm is `accepted`, the selection is FINAL; otherwise the `pending_blocking`
    set is selected as a provisional stand-in so the budget mechanics can be inspected before ERA5."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _atomic_csv(assessed.reindex(columns=CANDIDATE_COLUMNS), out / "airwie_candidates.csv")

    funnel = selection_funnel(assessed)
    (out / "selection_funnel.json").write_text(json.dumps(funnel, indent=2, default=str))

    ps, pe = pd.Timestamp(period_start), pd.Timestamp(period_end)
    cands = assessed[assessed["status"] == ST_CANDIDATE].copy()
    stage = "blocking_applied" if len(cands) else "pre_blocking_provisional"
    select_set = cands if len(cands) else assessed[assessed["status"] == ST_PENDING].copy()
    ranked = select_under_budget(select_set, buffer_days, ps, pe, limit=limit) if len(select_set) else select_set
    _atomic_csv(ranked, out / "airwie_events.csv")
    selected = ranked[ranked["selected_under_budget"]].copy() if len(ranked) else ranked
    write_catalogue(selected, out / "airwie_catalogue.json")

    # exclusion windows use the FULL storm lifetime (genesis..lysis) +/- buffer, NOT the interaction episode
    merged, excl_ts = exclusion_from_events(selected, buffer_days, ps, pe)
    _atomic_csv(merged.rename(columns={"win_start": "exclusion_start", "win_end": "exclusion_end"}),
                out / "exclusion_dates.csv")
    _atomic_csv(pd.DataFrame({"timestamp": excl_ts}), out / "excluded_timestamps.csv")
    _, excl_all = exclusion_from_events(select_set, buffer_days, ps, pe) if len(select_set) else (None, pd.DatetimeIndex([]))

    bud = budget(excl_ts, ps, pe, aifs_sample_index=aifs_index, limit=limit)
    total = bud["n_total_timestamps"]
    # the 5% AIFS constraint is "verified" ONLY when the real AIFS sample fraction was computed and <= limit
    aifs_verified = bud.get("aifs_within_limit") is True
    bud.update(stage=stage, provisional=(stage != "blocking_applied"), funnel=funnel,
               years_included=years, n_years=(len(years) if years else None),
               n_selected_under_budget=len(selected), buffer_days=buffer_days,
               exclusion_basis="full_storm_lifetime_plus_buffer_days",
               all_selectable_timestamp_fraction=round(len(excl_all) / total, 5) if total else None,
               blocking_confirmation=("applied" if stage == "blocking_applied" else "pending_era5"),
               aifs_constraint_verified=aifs_verified,
               aifs_note=("AIFS training-example fraction computed and within the limit."
                          if aifs_verified else
                          "AIFS 5% constraint NOT verified: only the provisional 6-hourly timestamp "
                          "fraction is reported. Supply --aifs-index to compute the true removed fraction."),
               partial_reference=True)
    (out / "budget_summary.json").write_text(json.dumps(bud, indent=2, default=str))
    return dict(funnel=funnel, stage=stage, selected=selected, budget=bud)


# --------------------------------------------------- episode-based catalogue + strict/episode comparison
EPISODE_TYPE_MAP = {("block", "stall"): "blocking_associated_stall",
                    ("block", "deflection"): "blocking_associated_deflection",
                    ("block", "stall+deflection"): "blocking_associated_both"}


def _write_episode_catalogue(selected, path):
    """Episode-based selected events -> EventRecords. Block episodes map to a blocking_* event_type;
    RIDGE episodes keep event_type blank and record circulation_type='ridge' (blocking and ridge stay
    distinct). Lifetime, the three component spans and the combined episode are stored separately."""
    recs = []
    for _, e in selected.iterrows():
        ctype = e.get("episode_circulation_type")
        etype = EPISODE_TYPE_MAP.get((ctype, e.get("motion_type")), "") if ctype == "block" else ""
        recs.append(EventRecord(
            event_id=str(e["sid"]), storm_name=str(e["sid"]), year=int(e["season"]), event_type=etype,
            storm_start=str(e["genesis"]), storm_end=str(e["lysis"]),
            interaction_start=_s(e.get("episode_interaction_start")) or str(e["genesis"]),
            interaction_end=_s(e.get("episode_interaction_end")) or str(e["lysis"]),
            blocking_start=_s(e.get("circulation_start")), blocking_end=_s(e.get("circulation_end")),
            selection_reason=f"{ctype}-associated; " + str(e.get("selection_reason", "")),
            physical_features=dict(
                basin=e["basin"], circulation_type=ctype, iconicity=_f(e.get("iconicity")),
                peak_wind_kt=_f(e.get("peak_wind_kt")), stall_hours=_f(e.get("stall_hours")),
                sustained_deflection_deg=_f(e.get("sustained_deflection_deg")),
                max_steer_anom_ms=_f(e.get("max_steer_anom_ms")),
                episode_interaction_hours=_f(e.get("episode_interaction_hours")),
                episode_block_id=_f(e.get("episode_block_id")), episode_block_sigma=_f(e.get("episode_block_sigma")),
                episode_ridge_max_sigma=_f(e.get("episode_ridge_max_sigma")),
                motion_episode=[_s(e.get("motion_episode_start")), _s(e.get("motion_episode_end"))],
                circulation=[_s(e.get("circulation_start")), _s(e.get("circulation_end"))],
                anomaly=[_s(e.get("anomaly_start")), _s(e.get("anomaly_end"))]),
            reference_sources=["IBTrACS", "ERA5 (steering)", "ERA5 (Z500 blocking/ridge)", "tc_steering_reference"],
            curation_status=CURATION_SELECTED).validate())
    save_catalogue(recs, path)
    return recs


def finalize_episode_outputs(assessed, out, buffer_days, period_start, period_end, limit=0.05):
    """Episode-based selection under the SAME 5% budget, written to the *_episode.* files (the strict
    outputs are produced separately and left untouched)."""
    out = Path(out)
    ps, pe = pd.Timestamp(period_start), pd.Timestamp(period_end)
    ep = assessed[_as_bool(assessed["episode_pass"])].copy()
    ranked = select_under_budget(ep, buffer_days, ps, pe, limit=limit) if len(ep) else ep
    _atomic_csv(ranked, out / "airwie_events_episode.csv")
    selected = ranked[ranked["selected_under_budget"]].copy() if len(ranked) else ranked
    _write_episode_catalogue(selected, out / "airwie_catalogue_episode.json")
    merged, excl_ts = exclusion_from_events(selected, buffer_days, ps, pe)
    _atomic_csv(merged.rename(columns={"win_start": "exclusion_start", "win_end": "exclusion_end"}),
                out / "exclusion_dates_episode.csv")
    _atomic_csv(pd.DataFrame({"timestamp": excl_ts}), out / "excluded_timestamps_episode.csv")
    bud = budget(excl_ts, ps, pe, limit=limit)
    bud.update(classifier="episode", n_episode_candidates=len(ep),
               n_selected_under_budget=len(selected), buffer_days=buffer_days,
               aifs_constraint_verified=False,
               aifs_note="Episode-based selection; AIFS 5% constraint not verified (provisional 6-hourly "
                         "fraction only).")
    (out / "budget_summary_episode.json").write_text(json.dumps(bud, indent=2, default=str))
    return dict(selected=selected, budget=bud, n_candidates=len(ep))


def write_classifier_comparison(assessed, strict_selected, episode_selected, out):
    """Strict vs episode-based: candidate and selected counts, which events are newly included, the
    block/ridge split, and an ordinary-motion flag (ridge-only + deflection-only + weak anomaly)."""
    out = Path(out)
    a = assessed
    strict_cand = a[a["status"] == ST_CANDIDATE]
    ep_cand = a[_as_bool(a["episode_pass"])]
    ep_block = ep_cand[ep_cand["episode_circulation_type"] == "block"]
    ep_ridge = ep_cand[ep_cand["episode_circulation_type"] == "ridge"]
    s_sel = set(strict_selected["sid"]) if len(strict_selected) else set()
    e_sel = set(episode_selected["sid"]) if len(episode_selected) else set()

    def _detail(df):
        rows = []
        for _, e in df.iterrows():
            rows.append(dict(sid=e["sid"], season=int(e["season"]), basin=e["basin"],
                             circulation_type=e.get("episode_circulation_type"),
                             motion_type=e.get("motion_type"),
                             max_steer_anom_ms=_f(e.get("max_steer_anom_ms")),
                             stall_hours=_f(e.get("stall_hours")),
                             sustained_deflection_deg=_f(e.get("sustained_deflection_deg")),
                             episode_interaction_hours=_f(e.get("episode_interaction_hours"))))
        return rows

    newly = ep_cand[ep_cand["sid"].isin(e_sel - s_sel)]
    # ordinary-motion risk: admitted via a RIDGE, motion is deflection-only (no stall), weak-ish anomaly
    def _ordinary_risk(df):
        m = ((df["episode_circulation_type"] == "ridge")
             & (df["motion_type"].astype(str) == "deflection")
             & (pd.to_numeric(df["max_steer_anom_ms"], errors="coerce") < 4.0))
        return df[m]
    ordinary = _ordinary_risk(newly)

    comp = dict(
        strict=dict(n_candidates=len(strict_cand), n_selected=len(s_sel)),
        episode=dict(n_candidates=len(ep_cand), n_selected=len(e_sel),
                     n_candidates_block=len(ep_block), n_candidates_ridge=len(ep_ridge)),
        selected_in_both=sorted(s_sel & e_sel),
        selected_strict_only=sorted(s_sel - e_sel),
        selected_episode_only=sorted(e_sel - s_sel),
        newly_included_detail=_detail(newly),
        ordinary_motion_risk=dict(
            n=len(ordinary),
            note="Episode events admitted via a RIDGE (not a block) whose motion is a deflection only "
                 "(no stall) and whose steering anomaly is < 4 m/s -- the profile most likely to be "
                 "ordinary recurvature. Review these before trusting the ridge pathway.",
            sids=sorted(ordinary["sid"].tolist())),
    )
    (out / "classifier_comparison.json").write_text(json.dumps(comp, indent=2, default=str))
    L = ["# Strict vs episode-based interaction classifier\n",
         "The strict classifier (same-timestamp, dominant block) is unchanged and still drives "
         "`status`/`airwie_catalogue.json`. The episode classifier (motion episode + 48 h lead, block OR "
         "ridge circulation, coherent sequence) is the parallel `*_episode.*` outputs. No thresholds or "
         "the 5% budget were changed.\n",
         f"- **candidates** — strict {comp['strict']['n_candidates']} · episode {comp['episode']['n_candidates']} "
         f"(block {comp['episode']['n_candidates_block']}, ridge {comp['episode']['n_candidates_ridge']})",
         f"- **selected under budget** — strict {comp['strict']['n_selected']} · episode {comp['episode']['n_selected']}",
         f"- selected in both: {len(comp['selected_in_both'])}; strict-only: {len(comp['selected_strict_only'])}; "
         f"episode-only (newly included): {len(comp['selected_episode_only'])}",
         f"\n**Ordinary-motion risk:** {comp['ordinary_motion_risk']['n']} of the newly-included events are "
         f"ridge-only + deflection-only + weak steering anomaly (the recurvature profile) — "
         f"{', '.join(comp['ordinary_motion_risk']['sids']) or 'none'}. "
         "These are the events to scrutinise before trusting the ridge pathway.\n",
         "## Newly-included events (episode-selected, not strict-selected)",
         "| sid | season | basin | circulation | motion | steer anom (m/s) | stall (h) | sust. defl (deg) | episode interaction (h) |",
         "|---|--:|---|---|---|--:|--:|--:|--:|"]
    for r in comp["newly_included_detail"]:
        if r["sid"] in comp["selected_episode_only"]:
            L.append(f"| {r['sid']} | {r['season']} | {r['basin']} | {r['circulation_type']} | {r['motion_type']} | "
                     f"{r['max_steer_anom_ms']} | {r['stall_hours']} | {r['sustained_deflection_deg']} | "
                     f"{r['episode_interaction_hours']} |")
    (out / "classifier_comparison.md").write_text("\n".join(L) + "\n")
    return comp


# ---------------------------------------------------------- mechanism-specific iconicity + budget modes
PATHWAY_NAMES = ("circulation_stall", "steering_motion", "weak_steering")


def _pct_within(e, mask, col, invert=False):
    """Percentile rank (0..1) of `col` computed WITHIN the eligible subset `mask`; non-eligible -> NaN.
    invert=True ranks small values highest (used for absolute steering weakness: slower = more iconic)."""
    s = pd.Series(np.nan, index=e.index)
    sub = pd.to_numeric(e.loc[mask, col], errors="coerce")
    if len(sub) == 0:
        return s
    r = (-sub).rank(pct=True) if invert else sub.rank(pct=True)
    s.loc[mask] = r
    return s


def add_pathway_iconicity(events, weights):
    """Mechanism-specific iconicity: each pathway's diagnostics are percentile-normalised WITHIN the
    storms eligible for that pathway, combined with the configured (equal by default) weights, and the
    overall iconicity is the MAX of a storm's eligible pathway scores (so a storm is never penalised for
    lacking a mechanism irrelevant to how it qualified). Adds pw_score_* , pw_iconicity, and ranks."""
    e = events.copy()
    A = _as_bool(e["pw_A_eligible"]); B = _as_bool(e["pw_B_eligible"]); C = _as_bool(e["pw_C_eligible"])

    # Pathway A: stall duration, circulation strength, circulation persistence, circulation-motion coherence
    a_parts = [_pct_within(e, A, c) for c in
               ("pw_A_stall_hours", "pw_A_circ_strength_sigma", "pw_A_circ_persist_hours", "pw_A_coherence_hours")]
    e["pw_score_circulation_stall"] = _weighted(a_parts, weights["weights_circulation_stall"])

    # Pathway B: anomaly magnitude, anomaly persistence, motion severity (stall OR deflection), coherence
    sev_stall = _pct_within(e, B, "stall_hours")
    sev_defl = _pct_within(e, B, "sustained_deflection_deg")
    motion_severity = pd.concat([sev_stall, sev_defl], axis=1).max(axis=1)      # whichever is present/stronger
    b_parts = [_pct_within(e, B, "pw_B_anom_mag_ms"), _pct_within(e, B, "pw_B_anom_persist_hours"),
               motion_severity.where(B), _pct_within(e, B, "pw_B_anom_persist_hours")]
    e["pw_score_steering_motion"] = _weighted(b_parts, weights["weights_steering_motion"])

    # Pathway C: stall duration, absolute steering weakness (slower=more iconic), speed deficit, weak persistence
    c_parts = [_pct_within(e, C, "pw_C_stall_hours"),
               _pct_within(e, C, "pw_C_abs_steering_min_ms", invert=True),
               _pct_within(e, C, "pw_C_speed_deficit_ms"), _pct_within(e, C, "pw_C_weak_persist_hours")]
    e["pw_score_weak_steering"] = _weighted(c_parts, weights["weights_weak_steering"])

    scores = e[["pw_score_circulation_stall", "pw_score_steering_motion", "pw_score_weak_steering"]]
    e["pw_iconicity"] = scores.max(axis=1, skipna=True)
    # primary mechanism = the eligible pathway with the highest score (skip all-NaN / non-candidate rows)
    prim = pd.Series(pd.NA, index=e.index, dtype=object)
    has_score = scores.notna().any(axis=1)
    if has_score.any():
        prim.loc[has_score] = scores.loc[has_score].idxmax(axis=1).str.replace("pw_score_", "", regex=False)
    e["pw_primary_mechanism"] = prim
    # ranks: global (by overall iconicity) and within each pathway
    e["pw_global_rank"] = e["pw_iconicity"].rank(ascending=False, method="first")
    for pw in PATHWAY_NAMES:
        e[f"pw_rank_{pw}"] = e[f"pw_score_{pw}"].rank(ascending=False, method="first")
    return e


def _weighted(parts, weights):
    num = None; den = 0.0
    for p, w in zip(parts, weights):
        contrib = p.fillna(0.0) * w
        num = contrib if num is None else num + contrib
        den += w
    out = num / den if den else num
    # keep NaN where the storm is not eligible for this pathway (all parts NaN)
    eligible = pd.concat(parts, axis=1).notna().any(axis=1)
    return out.where(eligible)


def _greedy_select(events_ranked, buffer_days, period_start, period_end, limit, step_hours=STEP_HOURS,
                   covered=None, cap=None, grid=None):
    """Greedy budget cut over an ALREADY-ranked events_df (first row = most iconic). Returns (selected
    sids list, covered mask, grid, cap). Overlapping windows are near-free, so a shared `covered`/`cap`
    lets the stratified selector add across pathways within one global budget."""
    if grid is None:
        grid = pd.date_range(pd.Timestamp(period_start).normalize(),
                             pd.Timestamp(period_end).normalize() + pd.Timedelta(hours=18), freq=f"{step_hours}h")
        cap = int(np.floor(limit * len(grid)))
        covered = np.zeros(len(grid), bool)
    buf = pd.Timedelta(days=buffer_days)
    selected = []
    for _, ev in events_ranked.iterrows():
        ts = np.asarray((grid >= pd.Timestamp(ev["genesis"]) - buf) & (grid <= pd.Timestamp(ev["lysis"]) + buf))
        if int((covered | ts).sum()) <= cap:
            covered |= ts
            selected.append(ev["sid"])
    return selected, covered, grid, cap


def select_pathways_global(events, buffer_days, period_start, period_end, limit=0.05):
    """Global selection: rank pathway candidates by overall pathway iconicity and greedily cut to budget."""
    e = events.copy()
    ranked = e.sort_values("pw_iconicity", ascending=False)
    sel, _, _, _ = _greedy_select(ranked, buffer_days, period_start, period_end, limit)
    e["pw_selected_global"] = e["sid"].isin(sel)
    return e


def select_pathways_stratified(events, buffer_days, period_start, period_end, limit=0.05, allocation=None):
    """Mechanism-stratified selection: round-robin across pathways (each taking its next-most-iconic
    not-yet-selected storm) under ONE shared global budget, so every pathway gets representation. Storms
    eligible for several pathways are deduplicated. `allocation` weights the round-robin frequency per
    pathway (default equal); a storm is attributed to its primary mechanism for the quota."""
    e = events.copy()
    alloc = allocation or dict.fromkeys(PATHWAY_NAMES, 1)
    # per-pathway queues ordered by that pathway's score (eligible storms only)
    queues = {pw: list(e[_as_bool(e[f"pw_{'A' if pw=='circulation_stall' else 'B' if pw=='steering_motion' else 'C'}_eligible"])]
                       .sort_values(f"pw_score_{pw}", ascending=False)["sid"]) for pw in PATHWAY_NAMES}
    by_sid = e.set_index("sid")
    grid = pd.date_range(pd.Timestamp(period_start).normalize(),
                         pd.Timestamp(period_end).normalize() + pd.Timedelta(hours=18), freq=f"{STEP_HOURS}h")
    cap = int(np.floor(limit * len(grid)))
    covered = np.zeros(len(grid), bool)
    buf = pd.Timedelta(days=buffer_days)
    selected = set()
    order = [pw for pw in PATHWAY_NAMES for _ in range(alloc.get(pw, 1))]
    progress = True
    while progress:
        progress = False
        for pw in order:
            q = queues[pw]
            while q:
                sid = q.pop(0)
                if sid in selected:
                    continue
                ev = by_sid.loc[sid]
                ts = np.asarray((grid >= pd.Timestamp(ev["genesis"]) - buf) & (grid <= pd.Timestamp(ev["lysis"]) + buf))
                if int((covered | ts).sum()) <= cap:
                    covered |= ts; selected.add(sid); progress = True
                break
    e["pw_selected_stratified"] = e["sid"].isin(selected)
    return e


# ---------------------------------------------------------------- pathway finalize / catalogue / validation
PATHWAY_RAW_FIELDS = [
    "pw_candidate", "pw_A_eligible", "pw_B_eligible", "pw_C_eligible", "pw_mechanisms", "pw_is_compound",
    "pw_circulation_type", "pw_A_stall_hours", "pw_A_circ_strength_sigma", "pw_A_circ_persist_hours",
    "pw_A_coherence_hours", "pw_B_anom_mag_ms", "pw_B_anom_persist_hours", "pw_B_stall_hours",
    "pw_B_has_deflection", "pw_C_stall_hours", "pw_C_abs_steering_min_ms", "pw_C_speed_deficit_ms",
    "pw_C_weak_persist_hours", "pw_circulation_start", "pw_circulation_end", "pw_steering_start",
    "pw_steering_end", "pw_weak_start", "pw_weak_end", "pw_interaction_start", "pw_interaction_end",
]


def prepare_pathways(cand, buffer_days, period_start, period_end, limit, weights):
    """Add pathway iconicity, ranks, global + stratified selection and the pw_status to the candidate
    table. Returns the enriched table (so airwie_candidates.csv carries all of it)."""
    e = add_pathway_iconicity(cand, weights)
    e = select_pathways_global(e, buffer_days, period_start, period_end, limit)
    e = select_pathways_stratified(e, buffer_days, period_start, period_end, limit)
    isc = e.get("steering_status")
    pw_cand = _as_bool(e["pw_candidate"])
    motion = _as_bool(e["motion_pass"]) if "motion_pass" in e else pd.Series(True, index=e.index)
    sel = _as_bool(e["pw_selected_global"])
    status = np.where(~motion, "no_unusual_motion",
             np.where(pw_cand & sel, "candidate_selected",
             np.where(pw_cand & ~sel, "candidate_budget_excluded",
             np.where((isc == "insufficient_data") if isc is not None else False,
                      "insufficient_data", "physical_reject"))))
    e["pw_status"] = status
    return e


def _mech_event_type(primary, circ_type, motion_type):
    if primary == "circulation_stall":
        return EPISODE_TYPE_MAP.get(("block", motion_type), "") if circ_type == "block" else ""
    return ""                                           # steering/weak mechanisms: no blocking_* event_type


def _write_pathways_catalogue(selected, path):
    recs = []
    for _, e in selected.iterrows():
        prim = e.get("pw_primary_mechanism")
        recs.append(EventRecord(
            event_id=str(e["sid"]), storm_name=str(e["sid"]), year=int(e["season"]),
            event_type=_mech_event_type(prim, e.get("pw_circulation_type"), e.get("motion_type")),
            storm_start=str(e["genesis"]), storm_end=str(e["lysis"]),
            interaction_start=_s(e.get("pw_interaction_start")) or str(e["genesis"]),
            interaction_end=_s(e.get("pw_interaction_end")) or str(e["lysis"]),
            blocking_start=_s(e.get("pw_circulation_start")), blocking_end=_s(e.get("pw_circulation_end")),
            selection_reason=f"primary:{prim}; mechanisms:{e.get('pw_mechanisms')}",
            physical_features=dict(
                basin=e["basin"], primary_mechanism=prim, mechanisms=e.get("pw_mechanisms"),
                is_compound=bool(e.get("pw_is_compound")), circulation_type=e.get("pw_circulation_type"),
                iconicity=_f(e.get("pw_iconicity")),
                score_circulation_stall=_f(e.get("pw_score_circulation_stall")),
                score_steering_motion=_f(e.get("pw_score_steering_motion")),
                score_weak_steering=_f(e.get("pw_score_weak_steering")),
                stall_hours=_f(e.get("stall_hours")), sustained_deflection_deg=_f(e.get("sustained_deflection_deg")),
                anom_mag_ms=_f(e.get("pw_B_anom_mag_ms")), abs_steering_min_ms=_f(e.get("pw_C_abs_steering_min_ms")),
                speed_deficit_ms=_f(e.get("pw_C_speed_deficit_ms")),
                circulation=[_s(e.get("pw_circulation_start")), _s(e.get("pw_circulation_end"))],
                steering=[_s(e.get("pw_steering_start")), _s(e.get("pw_steering_end"))],
                weak=[_s(e.get("pw_weak_start")), _s(e.get("pw_weak_end"))]),
            reference_sources=["IBTrACS", "ERA5 (steering)", "ERA5 (Z500 blocking/ridge)", "tc_steering_reference"],
            curation_status=CURATION_SELECTED).validate())
    save_catalogue(recs, path)
    return recs


def finalize_pathways_outputs(cand, out, buffer_days, period_start, period_end, limit=0.05, aifs_index=None):
    """Write the pathway (revised) events, catalogue, exclusion, budget and validation report. The
    candidate table must already carry the pathway scores/selection (prepare_pathways). The GLOBAL
    selection is the primary; the stratified selection is reported alongside."""
    out = Path(out); ps, pe = pd.Timestamp(period_start), pd.Timestamp(period_end)
    cands = cand[_as_bool(cand["pw_candidate"])].copy().sort_values("pw_iconicity", ascending=False)
    _atomic_csv(cands, out / "airwie_events_pathways.csv")
    selected = cands[_as_bool(cands["pw_selected_global"])].copy()
    _write_pathways_catalogue(selected, out / "airwie_catalogue_pathways.json")

    merged, excl_ts = exclusion_from_events(selected, buffer_days, ps, pe)
    _atomic_csv(merged.rename(columns={"win_start": "exclusion_start", "win_end": "exclusion_end"}),
                out / "exclusion_dates_pathways.csv")
    _atomic_csv(pd.DataFrame({"timestamp": excl_ts}), out / "excluded_timestamps_pathways.csv")
    bud = budget(excl_ts, ps, pe, aifs_sample_index=aifs_index, limit=limit)
    bud.update(classifier="pathways_global", n_pathway_candidates=len(cands),
               n_selected_global=len(selected),
               n_selected_stratified=int(_as_bool(cand["pw_selected_stratified"]).sum()),
               buffer_days=buffer_days,
               aifs_constraint_verified=(bud.get("aifs_within_limit") is True),
               aifs_note=("AIFS training-example fraction computed and within the limit."
                          if bud.get("aifs_within_limit") is True else
                          "AIFS 5% constraint NOT verified: provisional 6-hourly timestamp fraction only. "
                          "Supply --aifs-index to compute the true removed fraction."))
    (out / "budget_summary_pathways.json").write_text(json.dumps(bud, indent=2, default=str))
    _write_pathways_validation(cand, selected, out, limit)
    return dict(n_candidates=len(cands), n_selected=len(selected), budget=bud)


def _write_pathways_validation(cand, selected, out, limit):
    e = cand
    A, B, C = _as_bool(e["pw_A_eligible"]), _as_bool(e["pw_B_eligible"]), _as_bool(e["pw_C_eligible"])
    pw_cand = _as_bool(e["pw_candidate"])
    sel_g = _as_bool(e["pw_selected_global"]); sel_s = _as_bool(e["pw_selected_stratified"])
    # false-positive flags: ordinary recurvature (steering-only, deflection w/o stall, weak-ish anomaly);
    # landfall-ish slowing (weak-steering stall but no circulation); weak disturbance (low peak wind)
    defl_only = (~_as_bool(e["pw_A_eligible"]) & _as_bool(e["pw_B_eligible"])
                 & (e["motion_type"].astype(str) == "deflection")
                 & ~_as_bool(e["pw_C_eligible"]))
    weak_only = (_as_bool(e["pw_C_eligible"]) & ~_as_bool(e["pw_A_eligible"]) & ~_as_bool(e["pw_B_eligible"]))
    low_wind = pd.to_numeric(e.get("peak_wind_kt"), errors="coerce") < 50
    sids = {"2017228N14314": "Harvey", "2012296N14283": "Sandy",
            "2001157N28265": "Allison", "2008245N17323": "Ike"}
    sanity = []
    for sid, name in sids.items():
        r = e[e["sid"] == sid]
        if len(r):
            r = r.iloc[0]
            sanity.append(dict(storm=name, sid=sid, basin=r["basin"], pw_candidate=bool(_as_bool(pd.Series([r["pw_candidate"]]))[0]),
                               mechanisms=r.get("pw_mechanisms"), primary=r.get("pw_primary_mechanism"),
                               A=bool(r["pw_A_eligible"] is True or str(r["pw_A_eligible"]).lower() == "true"),
                               B=bool(r["pw_B_eligible"] is True or str(r["pw_B_eligible"]).lower() == "true"),
                               C=bool(r["pw_C_eligible"] is True or str(r["pw_C_eligible"]).lower() == "true"),
                               strict_status=r.get("status"), iconicity=_f(r.get("pw_iconicity"))))
    rep = dict(
        candidates_by_pathway=dict(circulation_stall=int(A.sum()), steering_motion=int(B.sum()),
                                   weak_steering=int(C.sum()), any=int(pw_cand.sum())),
        overlap=dict(A_and_B=int((A & B).sum()), A_and_C=int((A & C).sum()), B_and_C=int((B & C).sum()),
                     all_three=int((A & B & C).sum()), compound=int(_as_bool(e["pw_is_compound"]).sum())),
        selected_global=int(sel_g.sum()), selected_stratified=int(sel_s.sum()),
        selected_global_by_pathway={pw: int((sel_g & _as_bool(e[f"pw_{k}_eligible"])).sum())
                                    for pw, k in zip(PATHWAY_NAMES, ("A", "B", "C"))},
        selected_by_basin=selected.groupby("basin").size().to_dict() if len(selected) else {},
        selected_by_primary=selected["pw_primary_mechanism"].value_counts().to_dict() if len(selected) else {},
        false_positive_watch=dict(
            deflection_only_steering=int((defl_only & pw_cand).sum()),
            weak_steering_only=int((weak_only & pw_cand).sum()),
            low_peak_wind_lt50kt=int((low_wind & pw_cand).sum())),
        sanity_checks_harvey_sandy_allison_ike=sanity,
        note="No thresholds tuned to any storm. The false-positive watch counts candidates whose only "
             "mechanism is the one most prone to admitting ordinary recurvature / landfall slowing / weak "
             "disturbances; inspect them before trusting those pathways.")
    (out / "pathways_validation.json").write_text(json.dumps(rep, indent=2, default=str))
    L = [f"# Pathway classifier validation (budget {limit:.0%}; no storm-specific tuning)\n",
         f"- **candidates by pathway** — circulation-stall {rep['candidates_by_pathway']['circulation_stall']}, "
         f"steering-motion {rep['candidates_by_pathway']['steering_motion']}, "
         f"weak-steering {rep['candidates_by_pathway']['weak_steering']} "
         f"(any pathway {rep['candidates_by_pathway']['any']})",
         f"- **overlap** — A&B {rep['overlap']['A_and_B']}, A&C {rep['overlap']['A_and_C']}, "
         f"B&C {rep['overlap']['B_and_C']}, all three {rep['overlap']['all_three']}, "
         f"compound (>=2) {rep['overlap']['compound']}",
         f"- **selected** — global {rep['selected_global']}, stratified {rep['selected_stratified']}; "
         f"global by pathway {rep['selected_global_by_pathway']}; by basin {rep['selected_by_basin']}; "
         f"by primary mechanism {rep['selected_by_primary']}",
         f"- **false-positive watch** — deflection-only steering {rep['false_positive_watch']['deflection_only_steering']}, "
         f"weak-steering-only {rep['false_positive_watch']['weak_steering_only']}, "
         f"peak wind <50 kt {rep['false_positive_watch']['low_peak_wind_lt50kt']}\n",
         "## Sanity checks (Harvey, Sandy, Allison, Ike) — eligibility only, not tuned",
         "| storm | basin | candidate | A | B | C | mechanisms | primary | strict status |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s in sanity:
        L.append(f"| {s['storm']} | {s['basin']} | {s['pw_candidate']} | {s['A']} | {s['B']} | {s['C']} | "
                 f"{s['mechanisms']} | {s['primary']} | {s['strict_status']} |")
    (out / "pathways_validation.md").write_text("\n".join(L) + "\n")
    return rep
