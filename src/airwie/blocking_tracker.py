# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
ERA5 atmospheric-blocking detection -- the persistent positive-Z500-anomaly criterion.

Z500 BLOCKING  -- daily (12 UTC) Z500 on a coarse ~2.5-degree grid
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

SCIENTIFIC CAVEAT (preserved from the original and reinforced by the AIRWIE plan, Phase 3): a
persistent positive Z500 anomaly is a useful proxy for a large-scale ridge but does NOT by itself
establish atmospheric *blocking*. An independent gradient-reversal (Tibaldi-Molteni-type) diagnostic
is to be added in airwie.blocking_index (Checkpoint 3) and used for validation/comparison rather than
replacing this object-based method. Do not treat "Z500 anomaly object" and "block" as interchangeable.

The steering-flow stall diagnostic and the block/stall compound logic that used to live beside this
code now live in airwie.steering and airwie.compound_events respectively; DEFAULT_BLOCK_CFG below is
still the single shared config dict for all three concerns (its keys are split across the blocking/
steering/compound sections of configs/default.yaml -- see airwie.config.block_cfg_from).
"""

import numpy as np
import pandas as pd
from scipy import ndimage

from airwie.tc_tracker import R_EARTH_KM, haversine_km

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

    NOTE (Phase 3.1 audit item): connectivity uses a 6-neighbour (face-only) 3-D structuring element.
    A physically continuous block whose daily footprint only touches diagonally between consecutive
    days can in principle be split by this; `scripts/`/tests explore 18-/26-neighbour alternatives.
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
            max_zscore=float(zscore[run["t"].to_numpy()][labels[run["t"].to_numpy()] == lab].max())
            if (labels[run["t"].to_numpy()] == lab).any() else np.nan,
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
