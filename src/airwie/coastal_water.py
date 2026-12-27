# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Coastal water-level observations for the AIRWIE impact layer: a LIMITED NOAA CO-OPS ingestion pathway
(Task 5), starting with Sandy and other US coastal storms that have gauge data.

For each storm we locate US tide gauges near the track, pull the observed water level and the predicted
astronomical tide from NOAA CO-OPS, and form the NON-TIDAL RESIDUAL (observed - predicted) at each
station in that station's own datum. We record, per storm: the max observed total water level (with its
datum), the max non-tidal residual, the contributing station id/name, the number of valid gauges, the
coverage, and the time of the maximum relative to landfall.

GUARD-RAILS (encoded structurally, per the milestone):
  * NEVER assign zero surge to a storm without observations -- a storm with no usable gauge data keeps
    status "no_observations" and NaN water levels (missing, not zero). Downstream percentile labels treat
    NaN as missing.
  * NEVER compare raw water levels across incompatible vertical datums. The residual (observed-predicted)
    is formed within a single station/datum; the storm-level total water level is reported together with
    the datum of the SAME station that gave the max residual -- raw totals are not maxed across datums.
  * No global hydrodynamic surge model.

Network use is OPTIONAL and offline-safe: gauge_observations(..., do_fetch=False) (the default) returns
honest no-observation records so the driver always emits a well-formed CSV; do_fetch=True performs the
ingestion where the internet is reachable (the VM, or a machine with network). Responses are cached.
"""

import json
import time as _time
from pathlib import Path

import numpy as np
import pandas as pd

from airwie.tc_tracker import haversine_km

COLUMNS = [
    "sid", "storm_name", "season", "basin",
    "n_gauges_valid", "max_total_water_level_m", "water_level_datum",
    "max_coastal_residual_m", "residual_method", "station_id", "station_name",
    "time_of_max_water_level", "hours_from_landfall_to_max_water_level",
    "status", "note",
]

COOPS_MDAPI = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json"
COOPS_DATA = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
DEFAULT_DATUM = "MSL"             # mean sea level; residual is datum-independent (obs-pred at one station)
_NO_OBS_NOTE = ("No usable tide-gauge observations ingested. Missing water level is NOT zero surge.")


def _empty_series():
    """A typed empty (time, value) frame so a downstream merge_asof never hits an object-dtype key."""
    return pd.DataFrame({"time": pd.Series([], dtype="datetime64[ns]"), "value": pd.Series([], dtype=float)})


# --------------------------------------------------------------------------- honest no-observation record
def empty_record(sid, storm_name=None, season=None, basin=None, status="no_observations", note=_NO_OBS_NOTE):
    return {
        "sid": sid, "storm_name": storm_name if storm_name is not None else sid,
        "season": season, "basin": basin,
        "n_gauges_valid": 0,
        "max_total_water_level_m": np.nan, "water_level_datum": None,
        "max_coastal_residual_m": np.nan, "residual_method": None,
        "station_id": None, "station_name": None,
        "time_of_max_water_level": None, "hours_from_landfall_to_max_water_level": np.nan,
        "status": status, "note": note,
    }


# --------------------------------------------------------------------------- NOAA CO-OPS client
class CoopsClient:
    """Minimal NOAA CO-OPS client with on-disk caching. Network calls are isolated in `_get_json`, which
    tests monkeypatch; nothing here needs a key."""

    def __init__(self, cache_dir=None, timeout=30, pause=0.2, application="AIRWIE"):
        self.cache = Path(cache_dir) if cache_dir else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.pause = pause
        self.application = application

    def _get_json(self, url, params):
        import urllib.parse
        import urllib.request
        q = f"{url}?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(q, timeout=self.timeout) as fh:
            return json.loads(fh.read().decode())

    def _cached(self, key, fetch):
        if self.cache:
            fp = self.cache / f"{key}.json"
            if fp.exists():
                return json.loads(fp.read_text())
        data = fetch()
        if self.cache and data is not None:
            (self.cache / f"{key}.json").write_text(json.dumps(data))
        if self.pause:
            _time.sleep(self.pause)
        return data

    def stations(self):
        """All water-level stations as a DataFrame(id, name, lat, lng)."""
        data = self._cached("stations_waterlevels",
                            lambda: self._get_json(COOPS_MDAPI, dict(type="waterlevels")))
        rows = [dict(id=str(s["id"]), name=s.get("name"), lat=float(s["lat"]), lng=float(s["lng"]))
                for s in (data or {}).get("stations", [])]
        return pd.DataFrame(rows)

    def series(self, station, begin, end, product, datum=DEFAULT_DATUM):
        """One product (water_level | predictions) as DataFrame(time, value) in metres, GMT."""
        p = dict(product=product, application=self.application, station=str(station),
                 begin_date=pd.Timestamp(begin).strftime("%Y%m%d"),
                 end_date=pd.Timestamp(end).strftime("%Y%m%d"),
                 datum=datum, time_zone="gmt", units="metric", format="json")
        if product == "predictions":
            p["interval"] = "h"
        key = f"{product}_{station}_{p['begin_date']}_{p['end_date']}_{datum}"
        data = self._cached(key, lambda: self._get_json(COOPS_DATA, p))
        recs = (data or {}).get("data") or (data or {}).get("predictions") or []
        df = pd.DataFrame(recs) if recs else pd.DataFrame()
        val = "v" if "v" in df else ("value" if "value" in df else None)
        if val is None or "t" not in df:
            return _empty_series()
        out = pd.DataFrame(dict(time=pd.to_datetime(df["t"], errors="coerce"),
                                value=pd.to_numeric(df[val], errors="coerce")))
        return out.dropna(subset=["time", "value"]).reset_index(drop=True)


# --------------------------------------------------------------------------- per-storm ingestion
def nearest_stations(stations_df, track, max_km=200.0, k=8, lat_col="lat", lon_col="lon"):
    """Stations within max_km of ANY track point, nearest first (up to k)."""
    if stations_df is None or len(stations_df) == 0:
        return stations_df
    tlat = np.asarray(track[lat_col], float)
    tlon = ((np.asarray(track[lon_col], float) + 180.0) % 360.0) - 180.0
    d = np.array([haversine_km(r.lat, ((r.lng + 180) % 360) - 180, tlat, tlon).min()
                  for r in stations_df.itertuples()])
    s = stations_df.assign(dist_km=d)
    return s[s["dist_km"] <= max_km].sort_values("dist_km").head(k).reset_index(drop=True)


def storm_water_levels(client, sid, track, landfall_time=None, datum=DEFAULT_DATUM,
                       window_days=3.0, max_station_km=200.0, storm_name=None, season=None, basin=None):
    """Ingest NOAA CO-OPS water levels for one storm and summarise. Returns one COLUMNS-shaped dict.
    Residual = observed - predicted, formed within each station's own datum (never across datums)."""
    base = empty_record(sid, storm_name, season, basin)
    try:
        stns = nearest_stations(client.stations(), track, max_km=max_station_km)
    except Exception as exc:
        base["status"] = f"station_lookup_error: {type(exc).__name__}"
        return base
    if stns is None or len(stns) == 0:
        base["status"] = "no_station_near_track"
        return base

    t0 = pd.Timestamp(pd.to_datetime(track["time"]).min()) - pd.Timedelta(days=window_days)
    t1 = pd.Timestamp(pd.to_datetime(track["time"]).max()) + pd.Timedelta(days=window_days)
    def _pair(station):
        try:
            return (client.series(station, t0, t1, "water_level", datum=datum),
                    client.series(station, t0, t1, "predictions", datum=datum))
        except Exception:                                    # noqa: BLE001 - skip a bad station, keep going
            return None, None

    best = None
    n_valid = 0
    for r in stns.itertuples():
        obs, prd = _pair(r.id)
        if obs is None or len(obs) == 0:
            continue
        n_valid += 1
        obs = obs.assign(time=pd.to_datetime(obs["time"])).sort_values("time")
        if prd is not None and len(prd):
            prd = prd.assign(time=pd.to_datetime(prd["time"])).sort_values("time")
            merged = pd.merge_asof(obs, prd, on="time", direction="nearest",
                                   tolerance=pd.Timedelta("30min"), suffixes=("_obs", "_pred"))
            merged["residual"] = merged["value_obs"] - merged["value_pred"]
        else:                                                # observations but no tide prediction available
            merged = obs.rename(columns={"value": "value_obs"})
            merged["residual"] = np.nan
        max_total = float(merged["value_obs"].max())
        if merged["residual"].notna().any():
            imax = int(merged["residual"].idxmax())
            res = float(merged["residual"].iloc[imax]); tmax = merged["time"].iloc[imax]
            method = "observed_minus_coops_prediction"
        else:
            imax = int(merged["value_obs"].idxmax())
            res = np.nan; tmax = merged["time"].iloc[imax]; method = "observed_only_no_prediction"
        cand = dict(station_id=str(r.id), station_name=r.name, max_total=max_total, residual=res,
                    tmax=tmax, method=method)
        # pick the station with the largest residual (or, lacking predictions, largest total)
        key = (np.nan_to_num(res, nan=-1e9), max_total)
        if best is None or key > best["_key"]:
            best = {**cand, "_key": key}

    if best is None:
        base["status"] = "no_observations"
        return base
    hrs = (np.nan if landfall_time is None or pd.isna(pd.Timestamp(landfall_time))
           else float((pd.Timestamp(best["tmax"]) - pd.Timestamp(landfall_time)) / pd.Timedelta(hours=1)))
    return {
        "sid": sid, "storm_name": storm_name if storm_name is not None else sid,
        "season": season, "basin": basin,
        "n_gauges_valid": int(n_valid),
        "max_total_water_level_m": round(best["max_total"], 3), "water_level_datum": datum,
        "max_coastal_residual_m": (round(best["residual"], 3) if np.isfinite(best["residual"]) else np.nan),
        "residual_method": best["method"], "station_id": best["station_id"],
        "station_name": best["station_name"],
        "time_of_max_water_level": str(best["tmax"]),
        "hours_from_landfall_to_max_water_level": (round(hrs, 1) if hrs is not None and np.isfinite(hrs) else np.nan),
        "status": "ok",
        "note": f"NOAA CO-OPS; residual within datum {datum} at station {best['station_id']}.",
    }


def gauge_observations(candidates, do_fetch=False, client=None, cache_dir=None,
                       track_lookup=None, landfall_lookup=None, datum=DEFAULT_DATUM, basins=("NA", "EP")):
    """Coastal water-level table for the candidates. Offline-safe: do_fetch=False (default) emits honest
    no-observation records. do_fetch=True ingests NOAA CO-OPS for storms in `basins` (US-reachable) that
    have a track via `track_lookup(sid) -> DataFrame[time,lat,lon]`; others get the stub record."""
    if do_fetch and client is None:
        client = CoopsClient(cache_dir=cache_dir)
    recs = []
    for _, c in candidates.iterrows():
        sid = c.get("sid")
        meta = dict(storm_name=c.get("storm_name", sid), season=c.get("season"), basin=c.get("basin"))
        if not do_fetch or track_lookup is None or (basins and c.get("basin") not in basins):
            recs.append(empty_record(sid, **meta)); continue
        track = track_lookup(sid)
        if track is None or len(track) < 2:
            recs.append(empty_record(sid, **meta, status="no_track")); continue
        lf = landfall_lookup(sid) if landfall_lookup else None
        recs.append(storm_water_levels(client, sid, track, landfall_time=lf, datum=datum, **meta))
    return pd.DataFrame(recs, columns=COLUMNS)
