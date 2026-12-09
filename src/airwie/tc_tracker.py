# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
ERA5-native tropical-cyclone detection, tracking and Saffir-Simpson categorisation.

WHY THIS EXISTS: for the AIRWIE "physically iconic events" work the TC population (and each storm's
category) is defined from the ERA5 fields themselves -- the same reanalysis the AI model trains on --
NOT from IBTrACS. IBTrACS is used only (optionally, see validate_era5_vs_ibtracs.py) to *check* the
detector and to quantify ERA5's known intensity under-estimate; it never decides a storm's category.

DETECTION (per time step, simplified TempestExtremes-style; thresholds in DEFAULT_CFG)
  1. local MSLP minimum (3-degree window) below mslp_max_hpa, within +/-lat_band
  2. closed contour: MSLP >= centre + 2 hPa on >=75% of a 5.5-degree ring
  3. cyclonic 850-hPa relative vorticity >= vort_min within 1.5 degrees
  4. 10-m wind >= cand_wind_min_ms within 2.5 degrees
  5. warm core: (Z300 - Z500) at the centre exceeds its 6.5-degree ring mean by >= 58.8 m2/s2
     (rejects extratropical / cold-core lows)
TRACKING: greedy nearest-neighbour linking at the native step, link radius link_km per step, one
missed step tolerated. LIFETIME FILTER: >= min_track_hours long and >= min_ts_hours at
>= ts_wind_ms.

ERA5 CATEGORY (the part that needed an explicit decision)
  ERA5 (0.25 deg, ~31 km, hourly-instantaneous 10 m wind) under-represents TC peak intensity, so
  applying the 1-minute-sustained-wind Saffir-Simpson bins to raw ERA5 wind can leave the top
  categories nearly empty. Three ERA5-native category definitions are therefore computed side by
  side and one is selected by cfg["category_mode"]:
     "wind"     : Saffir-Simpson wind bins (Cat3 96-112 kt, Cat4 113-136, Cat5 >=137) applied to
                  ERA5 10 m wind (x cfg["wind_scale"], default 1.0 = literal)
     "pressure" : historical SS central-pressure bins (Cat5 <920 hPa, Cat4 920-944, Cat3 945-964,
                  Cat2 965-979, Cat1 980-989) applied to ERA5 MSLP. (The pressure ranges are not part
                  of the current wind-only SSHWS; they are used here as an intensity proxy because
                  ERA5 represents central pressure better than peak wind.)
     "either"   : max(wind category, pressure category)   <-- default
     "both"     : min(wind category, pressure category)   (strictest)
  The per-mode counts are printed by the pipeline so the choice is visible, never silent.
  cfg["wind_scale"] lets you apply an explicit ERA5->best-track wind correction once you have read
  the bias table from validate_era5_vs_ibtracs.py; it defaults to 1.0 (no correction).
"""

import numpy as np
import pandas as pd
from scipy import ndimage

R_EARTH_KM = 6371.0
KM_PER_DEG = 111.195
MS_TO_KT = 1.943844

SS_WIND_KT = [64, 83, 96, 113, 137]                 # lower bounds of Cat1..Cat5
SS_PRES_HPA = [990.0, 980.0, 965.0, 945.0, 920.0]    # p below each => Cat1..Cat5

DEFAULT_CFG = dict(
    step_hours=6,
    lat_band=45.0,              # candidate centres must lie within +/- this latitude
    mslp_max_hpa=1008.0,
    min_filter_deg=3.0,
    closed_contour_hpa=2.0,
    closed_contour_radius_deg=5.5,
    closed_contour_frac=0.75,
    vort_min=1.5e-4,            # s-1, cyclonic-signed (positive in both hemispheres)
    vort_radius_deg=1.5,
    wind_radius_deg=2.5,
    cand_wind_min_ms=10.0,
    warm_core=True,
    warm_core_dphi=58.8,        # m2 s-2  (= 6 m of geopotential height)
    warm_core_radius_deg=6.5,
    link_km=450.0,              # per-step max displacement (scaled by gap length)
    max_gap_steps=1,
    min_track_hours=48,
    min_ts_hours=24,
    ts_wind_ms=15.0,            # lower than 17.5 m/s because ERA5 under-represents intensity
    category_mode="either",
    wind_scale=1.0,
)


# ----------------------------------------------------------------------------- geometry helpers
class Grid:
    """Regular global lat/lon grid; lat may be ascending or descending, lon 0..360 or -180..180."""

    def __init__(self, lat, lon):
        self.lat = np.asarray(lat, float)
        self.lon = np.asarray(lon, float)
        self.nlat, self.nlon = len(self.lat), len(self.lon)
        self.dlat = (self.lat[-1] - self.lat[0]) / (self.nlat - 1)   # signed
        self.dlon = 360.0 / self.nlon

    def iy(self, lat):
        return np.clip(np.rint((np.asarray(lat) - self.lat[0]) / self.dlat).astype(int), 0, self.nlat - 1)

    def ix(self, lon):
        return np.rint(((np.asarray(lon) - self.lon[0]) % 360.0) / self.dlon).astype(int) % self.nlon


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def destination(lat0, lon0, dist_km, az_rad):
    d = dist_km / R_EARTH_KM
    la0, lo0 = np.radians(lat0), np.radians(lon0)
    la = np.arcsin(np.sin(la0) * np.cos(d) + np.cos(la0) * np.sin(d) * np.cos(az_rad))
    lo = lo0 + np.arctan2(np.sin(az_rad) * np.sin(d) * np.cos(la0), np.cos(d) - np.sin(la0) * np.sin(la))
    return np.degrees(la), (np.degrees(lo) + 180.0) % 360.0 - 180.0


def _window(grid, lat0, lon0, radius_deg):
    ry = int(np.ceil(radius_deg / abs(grid.dlat)))
    rx = min(int(np.ceil(radius_deg / (grid.dlon * max(np.cos(np.radians(lat0)), 0.05)))), grid.nlon // 2)
    iy0, ix0 = int(grid.iy(lat0)), int(grid.ix(lon0))
    ys = np.arange(iy0 - ry, iy0 + ry + 1)
    ys = ys[(ys >= 0) & (ys < grid.nlat)]
    xs = np.arange(ix0 - rx, ix0 + rx + 1) % grid.nlon
    d = haversine_km(lat0, lon0, grid.lat[ys][:, None], grid.lon[xs][None, :])
    return ys, xs, d <= radius_deg * KM_PER_DEG


def box_values(field, grid, lat0, lon0, radius_deg):
    """All field values within radius_deg (great-circle) of (lat0, lon0); dateline-safe."""
    ys, xs, mask = _window(grid, lat0, lon0, radius_deg)
    return field[np.ix_(ys, xs)][mask]


def ring_values(field, grid, lat0, lon0, radius_deg, n=16):
    az = np.linspace(0, 2 * np.pi, n, endpoint=False)
    la, lo = destination(lat0, lon0, radius_deg * KM_PER_DEG, az)
    inside = (la >= min(grid.lat[0], grid.lat[-1])) & (la <= max(grid.lat[0], grid.lat[-1]))
    return field[grid.iy(la[inside]), grid.ix(lo[inside])]


def relative_vorticity(u, v, grid):
    """zeta = 1/(R cos(phi)) * [ dv/dlambda - d(u cos(phi))/dphi ]   (s-1)."""
    R = 6.371e6
    latr, lonr = np.radians(grid.lat), np.radians(grid.lon)
    cosl = np.maximum(np.cos(latr), 1e-3)[:, None]
    dv = np.gradient(v, lonr, axis=1)
    du = np.gradient(u * cosl, latr, axis=0)
    return (dv - du) / (R * cosl)


# ----------------------------------------------------------------------------- categories
def category_from_wind_kt(v_kt):
    v = np.asarray(v_kt, float)
    return np.where(np.isnan(v), 0, np.digitize(np.nan_to_num(v, nan=0.0), SS_WIND_KT))


def category_from_pressure_hpa(p_hpa):
    p = np.asarray(p_hpa, float)
    return np.sum([np.where(np.isnan(p), False, p < thr) for thr in SS_PRES_HPA], axis=0).astype(int)


def combine_categories(cat_wind, cat_pres, mode):
    cw, cp = np.asarray(cat_wind), np.asarray(cat_pres)
    if mode == "wind":
        return cw
    if mode == "pressure":
        return cp
    if mode == "either":
        return np.maximum(cw, cp)
    if mode == "both":
        return np.minimum(cw, cp)
    raise ValueError(f"unknown category_mode {mode!r}")


# ----------------------------------------------------------------------------- detection
def detect_candidates(fields, grid, time, cfg=DEFAULT_CFG):
    """
    fields: dict of 2-D arrays (lat, lon) on `grid` with keys
        mslp (hPa), u10, v10 (m/s), u850, v850 (m/s), z300, z500 (m2/s2, geopotential)
    The grid should extend >= warm_core_radius_deg beyond lat_band so ring tests are not truncated.
    Returns a DataFrame: time, lat, lon, mslp_hpa, vmax_ms, vort850, dphi_warm.
    """
    mslp = fields["mslp"]
    wind10 = np.hypot(fields["u10"], fields["v10"])
    vort = relative_vorticity(fields["u850"], fields["v850"], grid) * np.sign(grid.lat)[:, None]
    thick = fields["z300"] - fields["z500"]

    k_lat = int(round(cfg["min_filter_deg"] / abs(grid.dlat))) | 1
    k_lon = int(round(cfg["min_filter_deg"] / grid.dlon)) | 1
    mn = ndimage.minimum_filter(mslp, size=(k_lat, k_lon), mode=("nearest", "wrap"))
    band = (np.abs(grid.lat) <= cfg["lat_band"])[:, None]
    iys, ixs = np.nonzero((mslp == mn) & (mslp < cfg["mslp_max_hpa"]) & band)

    rows = []
    for iy, ix in zip(iys, ixs):
        la, lo, p0 = grid.lat[iy], grid.lon[ix], mslp[iy, ix]
        ring = ring_values(mslp, grid, la, lo, cfg["closed_contour_radius_deg"])
        if len(ring) < 8 or np.mean(ring >= p0 + cfg["closed_contour_hpa"]) < cfg["closed_contour_frac"]:
            continue
        vmax = box_values(wind10, grid, la, lo, cfg["wind_radius_deg"]).max()
        if vmax < cfg["cand_wind_min_ms"]:
            continue
        zeta = box_values(vort, grid, la, lo, cfg["vort_radius_deg"]).max()
        if zeta < cfg["vort_min"]:
            continue
        dphi = np.nan
        if cfg["warm_core"]:
            core = box_values(thick, grid, la, lo, 1.0).max()
            rv = ring_values(thick, grid, la, lo, cfg["warm_core_radius_deg"])
            if len(rv) < 8:
                continue
            dphi = core - rv.mean()
            if dphi < cfg["warm_core_dphi"]:
                continue
        rows.append(dict(time=time, lat=float(la), lon=float((lo + 180) % 360 - 180), mslp_hpa=float(p0),
                         vmax_ms=float(vmax), vort850=float(zeta), dphi_warm=float(dphi)))
    out = pd.DataFrame(rows, columns=["time", "lat", "lon", "mslp_hpa", "vmax_ms", "vort850", "dphi_warm"])
    return _dedupe(out, cfg["min_filter_deg"] * KM_PER_DEG)


def _dedupe(df, min_sep_km):
    """Keep the deepest centre among any that lie within min_sep_km (equal-pressure plateau cells)."""
    if len(df) < 2:
        return df
    keep = []
    for i in df.sort_values("mslp_hpa").index:
        if all(haversine_km(df.at[i, "lat"], df.at[i, "lon"], df.at[j, "lat"], df.at[j, "lon"]) > min_sep_km
               for j in keep):
            keep.append(i)
    return df.loc[sorted(keep)].reset_index(drop=True)


# ----------------------------------------------------------------------------- tracking
def link_tracks(cands, cfg=DEFAULT_CFG):
    """Greedy nearest-neighbour linking. Returns cands with an integer `track_id` column."""
    if cands.empty:
        return cands.assign(track_id=pd.Series(dtype=int))
    cands = cands.sort_values("time").reset_index(drop=True)
    step = pd.Timedelta(hours=cfg["step_hours"])
    active, tids, next_id = {}, np.full(len(cands), -1, int), 0
    for t, grp in cands.groupby("time", sort=True):
        for tid in [k for k, (tt, _, _) in active.items() if (t - tt) / step > cfg["max_gap_steps"] + 1]:
            del active[tid]
        pairs = []
        for ci in grp.index:
            for tid, (tt, la, lo) in active.items():
                gap = (t - tt) / step
                d = haversine_km(cands.at[ci, "lat"], cands.at[ci, "lon"], la, lo)
                if gap > 0 and d <= cfg["link_km"] * gap:
                    pairs.append((d, ci, tid))
        used_c, used_t, updates = set(), set(), {}
        for d, ci, tid in sorted(pairs):
            if ci in used_c or tid in used_t:
                continue
            used_c.add(ci)
            used_t.add(tid)
            tids[ci] = tid
        for ci in grp.index:
            if tids[ci] < 0:
                tids[ci] = next_id
                next_id += 1
            updates[tids[ci]] = (t, cands.at[ci, "lat"], cands.at[ci, "lon"])
        active.update(updates)
    cands["track_id"] = tids
    return cands


def summarize_tracks(tracks, cfg=DEFAULT_CFG):
    """
    Apply lifetime filters, attach ERA5-native categories, return (point_df, storm_df).
    point_df: all points of retained tracks, plus per-point category and wind_kt.
    storm_df: one row per retained track with lifetime-max intensity and the three category modes.
    """
    pts, rows = [], []
    sh = cfg["step_hours"]
    for tid, g in tracks.groupby("track_id"):
        g = g.sort_values("time").copy()
        span_h = (g["time"].iloc[-1] - g["time"].iloc[0]).total_seconds() / 3600.0
        v_ms = g["vmax_ms"] * cfg["wind_scale"]
        if span_h < cfg["min_track_hours"] or (v_ms >= cfg["ts_wind_ms"]).sum() * sh < cfg["min_ts_hours"]:
            continue
        g["wind_kt"] = v_ms * MS_TO_KT
        g["cat_wind"] = category_from_wind_kt(g["wind_kt"])
        g["cat_pressure"] = category_from_pressure_hpa(g["mslp_hpa"])
        g["era5_cat_point"] = combine_categories(g["cat_wind"], g["cat_pressure"], cfg["category_mode"])
        pts.append(g)
        ip = g["wind_kt"].idxmax()
        vkt = g["wind_kt"].max()
        pmin = g["mslp_hpa"].min()
        cw, cp = int(category_from_wind_kt(vkt)), int(category_from_pressure_hpa(pmin))
        rows.append(dict(
            track_id=tid, genesis_time=g["time"].iloc[0], lysis_time=g["time"].iloc[-1], hours=span_h,
            genesis_lat=g["lat"].iloc[0], genesis_lon=g["lon"].iloc[0],
            peak_time=g.loc[ip, "time"], peak_lat=g.loc[ip, "lat"], peak_lon=g.loc[ip, "lon"],
            era5_vmax_kt=vkt, era5_min_mslp_hpa=pmin,
            era5_ace=1e-4 * float((g["wind_kt"][g["wind_kt"] >= 34] ** 2).sum()),
            cat_wind=cw, cat_pressure=cp,
            era5_category=int(combine_categories(cw, cp, cfg["category_mode"])),
        ))
    pt_df = pd.concat(pts, ignore_index=True) if pts else pd.DataFrame()
    return pt_df, pd.DataFrame(rows)


def category_diagnostic(storms):
    """Printable table: how many ERA5-tracked storms land in each category under each mode."""
    cw, cp = storms["cat_wind"].to_numpy(), storms["cat_pressure"].to_numpy()
    lines = ["ERA5-native category counts by definition (storms; Cat0 = tropical storm / below Cat1):",
             f"{'mode':<10}" + "".join(f"{'Cat'+str(c):>7}" for c in range(6)) + f"{'Cat>=3':>9}"]
    for mode in ["wind", "pressure", "either", "both"]:
        c = combine_categories(cw, cp, mode)
        counts = [int((c == k).sum()) for k in range(6)]
        lines.append(f"{mode:<10}" + "".join(f"{n:>7}" for n in counts) + f"{int((c >= 3).sum()):>9}")
    lines.append(f"max ERA5 wind {storms['era5_vmax_kt'].max():.0f} kt, min ERA5 MSLP {storms['era5_min_mslp_hpa'].min():.0f} hPa")
    return "\n".join(lines)
