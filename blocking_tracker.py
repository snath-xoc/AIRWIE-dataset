"""
ERA5 atmospheric-blocking detection (Z500 persistent-anomaly criterion) and TC steering-stall
detection (steering-flow criterion), plus the logic that combines them into a "block-compounded
TC" flag. Requested definition: combine (1) Z500 blocking with (3) steering-flow stall.

(1) Z500 BLOCKING  -- daily (12 UTC) Z500 on a coarse ~2.5-degree grid
    * anomaly vs. a smoothed day-of-year climatology (31-day circular window), then the 20-80 deg
      band-mean anomaly is removed separately in each hemisphere on each day. This strips the
      secular warming-driven rise in Z500 (the attached Hassanzadeh et al. 2020 paper does the same:
      "a domain-averaged increase ... is removed from geopotential height at 500 mb") so block counts
      are not biased towards recent years.
    * standardised by the day-of-year standard deviation of that anomaly
    * flagged where standardised anomaly >= sigma (default 1.5) and 25 <= |lat| <= 80
    * flagged cells are connected in (time, lat, lon) -- connectivity across days enforces that the
      anomaly persists in overlapping places, i.e. it is the same blocking event, not a recurring
      blob -- with the longitude seam merged
    * an event must have area >= min_area_km2 (default 1.5e6) for >= min_days (default 5)
      consecutive days; only those days/cells count as "active block".

(3) STEERING STALL -- at the TC location (TC-specific, uses 6-hourly track points)
    * steering wind = 0.8*(850 hPa wind) + 0.2*(200 hPa wind), the weighting used by Hassanzadeh
      et al. (2020, Eq. 1-2, after Lee et al. 2018), averaged over a 5-degree-radius disc around the
      centre (a symmetric vortex averages to ~zero over the disc, leaving the environmental flow)
    * a stall = steering speed <= stall_steer_ms (2 m/s) for >= stall_min_hours (48 h)

COMPOUND (the combination): a TC step is "compounded" when the stall is active AND an active
Z500 block lies within block_radius_km (2000 km) of the TC centre on that day. A TC is flagged when
it has >= min_compound_steps such steps. The individual ingredients (block-only overlap steps,
stall-only hours, buffered +/-5-day overlap) are all reported so any one criterion can be relaxed
without rerunning the ERA5 extraction.
"""

import numpy as np
import pandas as pd
from scipy import ndimage

from TC_tracker import R_EARTH_KM, Grid, box_values, haversine_km

DEFAULT_BLOCK_CFG = dict(
    sigma=1.5,
    lat_min=25.0,
    lat_max=80.0,
    band_lat=(20.0, 80.0),        # band used for the hemispheric-mean removal
    min_days=5,
    min_area_km2=1.5e6,
    smooth_days=31,
    block_radius_km=2000.0,
    steer_radius_deg=5.0,
    steer_w850=0.8,
    steer_w200=0.2,
    stall_steer_ms=2.0,
    stall_min_hours=48,
    min_compound_steps=4,         # 4 x 6 h = 24 h of simultaneous stall + nearby block
    buffer_days=5,                # AIRWIE removal buffer
)


# ----------------------------------------------------------------------------- Z500 anomaly
def remove_band_mean(anom, lat, band=(20.0, 80.0)):
    """Subtract, per day and per hemisphere, the cos-weighted band-mean anomaly (all rows of that hemisphere)."""
    out = anom.copy()
    w = np.cos(np.radians(lat))
    for sign in (+1, -1):
        hemi = sign * lat > 0
        inband = (sign * lat >= band[0]) & (sign * lat <= band[1])
        wb = w[inband][None, :, None]
        m = (anom[:, inband, :] * wb).sum(axis=(1, 2)) / (wb.sum() * anom.shape[2])
        out[:, hemi, :] -= m[:, None, None]
    return out


def _circ_smooth(a, n):
    return ndimage.uniform_filter1d(a, size=n, axis=0, mode="wrap")


def build_climatology(z, times, lat, cfg=DEFAULT_BLOCK_CFG):
    """
    z: (t, lat, lon) daily Z500 over the climatology period; times: DatetimeIndex.
    Returns dict(mean=(366,lat,lon), std=(366,lat,lon)) -- std is of the band-mean-removed anomaly.
    """
    doy = pd.DatetimeIndex(times).dayofyear.to_numpy()
    mean = np.full((366,) + z.shape[1:], np.nan, np.float32)
    for d in range(1, 367):
        sel = doy == d
        if sel.any():
            mean[d - 1] = z[sel].mean(axis=0)
    mean = _fill_missing_doy(mean)
    mean = _circ_smooth(mean, cfg["smooth_days"])
    anom = remove_band_mean(z - mean[doy - 1], lat, cfg["band_lat"])
    std = np.full_like(mean, np.nan)
    for d in range(1, 367):
        sel = doy == d
        if sel.any():
            std[d - 1] = anom[sel].std(axis=0)
    std = _circ_smooth(_fill_missing_doy(std), cfg["smooth_days"])
    return dict(mean=mean, std=np.maximum(std, 1e-3))


def _fill_missing_doy(a):
    ok = ~np.isnan(a).all(axis=(1, 2))
    if ok.all():
        return a
    idx = np.arange(a.shape[0])
    for k in np.nonzero(~ok)[0]:
        lo = idx[ok][np.argmin(np.abs(((idx[ok] - k + 183) % 366) - 183))]
        a[k] = a[lo]
    return a


def standardised_anomaly(z, times, lat, clim, cfg=DEFAULT_BLOCK_CFG):
    doy = pd.DatetimeIndex(times).dayofyear.to_numpy()
    anom = remove_band_mean(z - clim["mean"][doy - 1], lat, cfg["band_lat"])
    return (anom / clim["std"][doy - 1]).astype(np.float32)


# ----------------------------------------------------------------------------- block events
def _merge_lon_seam(labels):
    n = labels.max()
    left, right = labels[:, :, 0], labels[:, :, -1]
    both = (left > 0) & (right > 0) & (left != right)
    if not both.any():
        return labels
    parent = np.arange(n + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in {tuple(sorted(p)) for p in zip(left[both], right[both])}:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    lut = np.array([find(i) for i in range(n + 1)])
    return lut[labels]


def _longest_run(t_idx):
    """Longest run of consecutive integers in sorted array; returns (start_pos, length)."""
    if len(t_idx) == 0:
        return 0, 0
    breaks = np.nonzero(np.diff(t_idx) != 1)[0] + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(t_idx)]
    k = np.argmax(ends - starts)
    return starts[k], ends[k] - starts[k]


def detect_blocks(zscore, times, lat, lon, cfg=DEFAULT_BLOCK_CFG):
    """
    zscore: (t, lat, lon) standardised Z500 anomaly. Returns (events_df, block_ids)
    block_ids: int32 (t, lat, lon); >0 only on cells/days of qualifying (persistent, large) events.
    """
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    lat_ok = (np.abs(lat) >= cfg["lat_min"]) & (np.abs(lat) <= cfg["lat_max"])
    flags = (zscore >= cfg["sigma"]) & lat_ok[None, :, None]
    labels, _ = ndimage.label(flags, structure=ndimage.generate_binary_structure(3, 1))
    labels = _merge_lon_seam(labels)

    dlat, dlon = abs(lat[1] - lat[0]), 360.0 / len(lon)
    area = (R_EARTH_KM * np.radians(dlat)) * (R_EARTH_KM * np.radians(dlon) * np.cos(np.radians(lat)))
    area_full = np.repeat(area[:, None], len(lon), axis=1).ravel()

    nmax = int(labels.max())
    recs = []
    for t in range(labels.shape[0]):
        bc = np.bincount(labels[t].ravel(), weights=area_full, minlength=nmax + 1)
        big = np.nonzero(bc >= cfg["min_area_km2"])[0]       # only days where the label is large enough
        for lab in big[big > 0]:
            recs.append((lab, t, bc[lab]))
    block_ids = np.zeros(labels.shape, np.int32)
    if not recs:
        return pd.DataFrame(), block_ids
    df = pd.DataFrame(recs, columns=["label", "t", "area_km2"])
    times = pd.DatetimeIndex(times)

    events, active = [], {}
    for lab, g in df.groupby("label"):
        g = g.sort_values("t")
        s, n = _longest_run(g["t"].to_numpy())
        if n < cfg["min_days"]:
            continue
        run = g.iloc[s:s + n]
        ev_id = len(events) + 1
        peak_t = int(run.loc[run["area_km2"].idxmax(), "t"])
        cells = np.argwhere(labels[peak_t] == lab)
        wlat = lat[cells[:, 0]]
        lon_r = np.radians(lon[cells[:, 1]])
        events.append(dict(
            block_id=ev_id, start=times[int(run["t"].iloc[0])], end=times[int(run["t"].iloc[-1])],
            duration_days=int(n), peak_area_km2=float(run["area_km2"].max()),
            centroid_lat=float(wlat.mean()),
            centroid_lon=float(np.degrees(np.arctan2(np.sin(lon_r).mean(), np.cos(lon_r).mean()))),
        ))
        for t in run["t"]:
            active.setdefault(int(t), []).append((lab, ev_id))
    for t, pairs in active.items():
        for lab, ev_id in pairs:
            block_ids[t][labels[t] == lab] = ev_id
    return pd.DataFrame(events), block_ids


def block_proximity(block_ids_t, lat, lon, tc_lat, tc_lon):
    """(min distance km from TC to any active block cell on this day, that block's id)."""
    ys, xs = np.nonzero(block_ids_t)
    if len(ys) == 0:
        return np.inf, 0
    d = haversine_km(tc_lat, tc_lon, np.asarray(lat)[ys], np.asarray(lon)[xs])
    k = int(np.argmin(d))
    return float(d[k]), int(block_ids_t[ys[k], xs[k]])


# ----------------------------------------------------------------------------- steering stall
def steering_from_fields(u850, v850, u200, v200, grid, lat0, lon0, cfg=DEFAULT_BLOCK_CFG):
    """Disc-mean steering wind (u, v) at (lat0, lon0). Inputs are 2-D (lat, lon) arrays on `grid`."""
    r = cfg["steer_radius_deg"]
    u = cfg["steer_w850"] * box_values(u850, grid, lat0, lon0, r) + cfg["steer_w200"] * box_values(u200, grid, lat0, lon0, r)
    v = cfg["steer_w850"] * box_values(v850, grid, lat0, lon0, r) + cfg["steer_w200"] * box_values(v200, grid, lat0, lon0, r)
    return float(u.mean()), float(v.mean())


def _runs_at_least(flag, min_len):
    """Boolean mask of positions belonging to runs of True of length >= min_len."""
    out = np.zeros(len(flag), bool)
    i = 0
    while i < len(flag):
        if flag[i]:
            j = i
            while j < len(flag) and flag[j]:
                j += 1
            if j - i >= min_len:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def assess_compound(points, block_ids, day_times, lat, lon, step_hours, cfg=DEFAULT_BLOCK_CFG):
    """
    points: one TC's track points (time, lat, lon, steer_speed_ms), time-sorted.
    block_ids / day_times / lat / lon: output of detect_blocks and its grid (daily).
    Returns a dict of flags/metrics for the storm.
    """
    day_times = pd.DatetimeIndex(day_times)
    pts = points.sort_values("time").reset_index(drop=True)
    day_idx = day_times.get_indexer(pts["time"], method="nearest")
    dist, bid = np.full(len(pts), np.inf), np.zeros(len(pts), int)
    for i, (di, la, lo) in enumerate(zip(day_idx, pts["lat"], pts["lon"])):
        dist[i], bid[i] = block_proximity(block_ids[di], lat, lon, la, lo)
    near = dist <= cfg["block_radius_km"]
    stall_raw = (pts["steer_speed_ms"].to_numpy() <= cfg["stall_steer_ms"])
    stall = _runs_at_least(stall_raw, int(np.ceil(cfg["stall_min_hours"] / step_hours)))
    compound = near & stall

    # buffered (+/- buffer_days) daily overlap: TC position held at nearest-in-time track point
    d0 = pts["time"].iloc[0].normalize() - pd.Timedelta(days=cfg["buffer_days"])
    d1 = pts["time"].iloc[-1].normalize() + pd.Timedelta(days=cfg["buffer_days"])
    buffered = 0
    t_ns = pts["time"].astype("int64").to_numpy()
    for d in pd.date_range(d0, d1, freq="D"):
        di = day_times.get_indexer([d], method="nearest")[0]
        if abs(day_times[di] - d) > pd.Timedelta(days=1):
            continue
        k = int(np.argmin(np.abs(t_ns - (d + pd.Timedelta(hours=12)).value)))
        if block_proximity(block_ids[di], lat, lon, pts["lat"][k], pts["lon"][k])[0] <= cfg["block_radius_km"]:
            buffered += 1
    nb = bid[near]
    return dict(
        n_points=len(pts),
        block_overlap_steps=int(near.sum()),
        min_block_dist_km=float(dist.min()) if np.isfinite(dist.min()) else np.nan,
        nearest_block_id=int(bid[np.argmin(dist)]) if np.isfinite(dist.min()) else 0,
        stall_steps=int(stall.sum()),
        stall_hours=int(stall.sum()) * step_hours,
        compound_steps=int(compound.sum()),
        compound_block_ids=",".join(str(x) for x in sorted(set(bid[compound]))) if compound.any() else "",
        buffered_block_days=int(buffered),
        block_only=bool(near.sum() >= cfg["min_compound_steps"]),
        stall_only=bool(stall.sum() >= cfg["min_compound_steps"]),
        compound=bool(compound.sum() >= cfg["min_compound_steps"]),
    )
