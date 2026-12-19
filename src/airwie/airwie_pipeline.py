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
from airwie.tc_motion import (max_duration_below, sustained_track_deflection,
                              track_deflection, translation_velocity)

STEP_HOURS = 6

# Full candidate catalogue (ALL assessed storms stay visible, including rejected and insufficient-data).
CANDIDATE_COLUMNS = [
    "sid", "season", "basin", "genesis", "lysis", "n_points", "peak_wind_kt",
    # unusual motion
    "min_trans_kmh", "stall_hours", "sustained_deflection_deg", "max_bearing_change_deg",
    # anomalous steering
    "max_steer_anom_ms", "min_tccond_proj_ms", "ref_storms_median", "n_steer_points", "n_steer_insufficient",
    # blocking / interaction (filled by the ERA5 enrichment stage; placeholders otherwise)
    "block_id", "block_strength_sigma", "block_duration_days", "min_tc_block_km", "interaction_hours",
    # exact episode windows (distinct from the full storm lifetime genesis..lysis above)
    "interaction_start", "interaction_end", "block_start", "block_end",
    # per-criterion pass/fail + final status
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


def storm_motion(storm_df, icfg, step_hours=STEP_HOURS):
    """Per-point motion frame for one storm (6-hourly): translation speed, sustained deflection, and a
    boolean `unusual` flag (inside a stall OR a sustained deflection). Returns (g6, summary dict)."""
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
    # per-point "unusual" = near-stationary (<= stall speed) OR a sustained large heading change there
    unusual = ((speed <= icfg["stall_speed_kmh"]) | (np.nan_to_num(sust, nan=0.0) >= icfg["deflection_deg"]))
    out = g6.copy()
    out["unusual_motion"] = unusual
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
    `insufficient_data` rather than silently rejected."""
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
                blocking_pass=np.nan, interaction_pass=np.nan, block_status="pending_era5")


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
