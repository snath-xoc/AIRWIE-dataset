# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT
"""
AIRWIE exceptional-genesis-environment pathway (testable core).

A SECOND, independent selection pathway alongside the existing blocking-interaction pathway: tropical
cyclones that developed under an unusually rare large-scale ENVIRONMENT, even when no atmospheric block
was involved. This module holds only the deterministic, unit-testable science; the ERA5 reads and the
per-genesis climatology sampling live in scripts/airwie_genesis_environment.py (which must run where
GCS/ARCO-ERA5 is reachable).

Design decisions (matching the milestone):
  * Environmental deep-layer shear = magnitude of the vector difference between the ANNULUS-MEAN 200 and
    850 hPa winds, averaged over a 200-800 km ring so the inner storm circulation is excluded (not a disc
    mean). Evaluated at genesis and over the preceding 48 h; we report mean, minimum and the persistence
    (elapsed hours) of LOW shear.
  * Shear rarity is an EMPIRICAL percentile against a shear climatology built at comparable locations and
    seasons (constructed in the driver from ERA5 -- NOT the TC-conditioned steering climatology), and also
    against the distribution of shear across other historical TC genesis environments. Sample sizes and a
    binomial percentile uncertainty are always reported.
  * Genesis-location rarity is basin-specific and spatially smoothed from IBTrACS genesis points. A basin
    with too few reference storms (e.g. South Atlantic, n=3) is marked `insufficient_reference`; it is
    NEVER assigned an extreme percentile from a handful of storms.
  * Provisional candidates require an unusual COMBINATION across several continuous diagnostics; a single
    rare-basin flag is never sufficient, and no ML rarity model is introduced. Every continuous value and
    percentile is retained.

Nothing here decides final selection or touches the exclusion catalogue.
"""
import numpy as np
import pandas as pd

from airwie.tc_tracker import haversine_km

KM_PER_DEG = 111.0
BASINS = ["NA", "EP", "WP", "NI", "SI", "SP", "SA"]

# ----------------------------------------------------------------------------- annulus field reductions


def _meshgrid_dist(grid, lat0, lon0):
    """Great-circle distance (km) from (lat0, lon0) to every cell of a WindowGrid -> (nlat, nlon)."""
    LAT, LON = np.meshgrid(np.asarray(grid.lat, float), np.asarray(grid.lon, float), indexing="ij")
    return haversine_km(lat0, lon0, LAT, LON)


def annulus_mean(field, grid, lat0, lon0, r_inner_km=200.0, r_outer_km=800.0):
    """Mean of a 2-D field over the [r_inner, r_outer] km ring about (lat0, lon0); NaN cells (e.g. SST
    over land) are ignored. Returns NaN when the ring is empty or all-NaN (never silently 0)."""
    d = _meshgrid_dist(grid, lat0, lon0)
    m = (d >= r_inner_km) & (d <= r_outer_km)
    vals = np.asarray(field, float)[m]
    vals = vals[np.isfinite(vals)]
    return float(vals.mean()) if vals.size else np.nan


def annulus_mean_wind(u, v, grid, lat0, lon0, r_inner_km=200.0, r_outer_km=800.0):
    return (annulus_mean(u, grid, lat0, lon0, r_inner_km, r_outer_km),
            annulus_mean(v, grid, lat0, lon0, r_inner_km, r_outer_km))


def environmental_shear(u850, v850, u200, v200, grid, lat0, lon0,
                        r_inner_km=200.0, r_outer_km=800.0):
    """Deep-layer (200-850 hPa) environmental vertical wind shear magnitude (m/s): |V200 - V850| of the
    ANNULUS-MEAN winds, inner core excluded. Returns (shear_ms, components dict)."""
    u8, v8 = annulus_mean_wind(u850, v850, grid, lat0, lon0, r_inner_km, r_outer_km)
    u2, v2 = annulus_mean_wind(u200, v200, grid, lat0, lon0, r_inner_km, r_outer_km)
    du, dv = u2 - u8, v2 - v8
    shear = float(np.hypot(du, dv)) if np.isfinite(du) and np.isfinite(dv) else np.nan
    return shear, dict(env_u850=u8, env_v850=v8, env_u200=u2, env_v200=v2, shear_u=du, shear_v=dv)


# ----------------------------------------------------------------------------- gradient diagnostics


def _spacing_m(grid, lat0):
    dy = float(grid.dlat) * KM_PER_DEG * 1000.0                             # signed (descending lat < 0)
    dx = float(grid.dlon) * KM_PER_DEG * max(np.cos(np.radians(lat0)), 0.05) * 1000.0
    return dy, dx


def relative_vorticity(u, v, grid, lat0):
    """Relative vorticity zeta = dv/dx - du/dy (1/s) on the window grid (axis 0 = lat, axis 1 = lon)."""
    dy, dx = _spacing_m(grid, lat0)
    dudy = np.gradient(np.asarray(u, float), axis=0) / dy
    dvdx = np.gradient(np.asarray(v, float), axis=1) / dx
    return dvdx - dudy


def divergence(u, v, grid, lat0):
    """Horizontal divergence du/dx + dv/dy (1/s)."""
    dy, dx = _spacing_m(grid, lat0)
    dudx = np.gradient(np.asarray(u, float), axis=1) / dx
    dvdy = np.gradient(np.asarray(v, float), axis=0) / dy
    return dudx + dvdy


def relative_humidity_from_qt(q, t, pressure_hpa=600.0):
    """Relative humidity (%) from specific humidity q (kg/kg) and temperature t (K) at pressure (hPa).
    e = q p / (0.622 + 0.378 q); saturation es (over water, Bolton 1980); RH = 100 e/es, clipped 0-100."""
    q = np.asarray(q, float); t = np.asarray(t, float)
    e = q * pressure_hpa / (0.622 + 0.378 * q)
    es = 6.112 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    return np.clip(100.0 * e / es, 0.0, 100.0)


def environmental_descriptors(fields, grid, lat0, lon0, r_inner_km=200.0, r_outer_km=800.0):
    """Annulus-mean environmental descriptors from a dict of 2-D ERA5 fields at one time. Recognised
    keys: u850,v850,u200,v200 (-> shear, 850 vorticity, 200 divergence & vorticity), rh600, sst.
    Hemisphere-signed vorticity: multiplied by sign(lat0) so 'cyclonic' is positive in both hemispheres.
    Returns a flat dict of floats (NaN where the field is absent)."""
    out = {}
    if all(k in fields for k in ("u850", "v850", "u200", "v200")):
        sh, comp = environmental_shear(fields["u850"], fields["v850"], fields["u200"], fields["v200"],
                                       grid, lat0, lon0, r_inner_km, r_outer_km)
        out["shear_ms"] = sh
        out.update(comp)
        hemi = 1.0 if lat0 >= 0 else -1.0
        z850 = relative_vorticity(fields["u850"], fields["v850"], grid, lat0) * hemi
        out["vort850_env"] = annulus_mean(z850, grid, lat0, lon0, r_inner_km, r_outer_km)
        out["vort850_core"] = annulus_mean(z850, grid, lat0, lon0, 0.0, r_inner_km)
        out["div200_env"] = annulus_mean(divergence(fields["u200"], fields["v200"], grid, lat0),
                                         grid, lat0, lon0, r_inner_km, r_outer_km)
        z200 = relative_vorticity(fields["u200"], fields["v200"], grid, lat0) * hemi
        out["vort200_env"] = annulus_mean(z200, grid, lat0, lon0, r_inner_km, r_outer_km)
    if "rh600" in fields:
        out["rh600_env"] = annulus_mean(fields["rh600"], grid, lat0, lon0, r_inner_km, r_outer_km)
    if "sst" in fields:
        out["sst_env"] = annulus_mean(fields["sst"], grid, lat0, lon0, r_inner_km, r_outer_km)
    return out


# ----------------------------------------------------------------------------- shear time-series stats


def _median_step_h(times):
    t = pd.DatetimeIndex(times).values
    if len(t) < 2:
        return np.nan
    dt = np.diff(np.sort(t)) / np.timedelta64(1, "h")
    pos = dt[dt > 0]
    return float(np.nanmedian(pos)) if pos.size else np.nan


def low_shear_persistence(shear, times, low_threshold_ms, max_gap_factor=1.5):
    """Longest continuous span (HOURS, by timestamp) over which shear <= low_threshold_ms. Gap-aware:
    a run breaks when the step to the next low point exceeds max_gap_factor x the median sampling step."""
    t = pd.DatetimeIndex(times)
    s = np.asarray(shear, float)
    order = np.argsort(t.values)
    t, s = t[order], s[order]
    if len(t) < 2:
        return float("nan") if len(t) == 0 else (0.0 if not (s[0] <= low_threshold_ms) else 0.0)
    step = _median_step_h(t)
    tv = t.values
    hr = np.timedelta64(1, "h")
    low = s <= low_threshold_ms
    best = 0.0
    i, n = 0, len(t)
    while i < n:
        if not low[i] or not np.isfinite(s[i]):
            i += 1
            continue
        j = i
        while (j + 1 < n and low[j + 1] and np.isfinite(s[j + 1])
               and (tv[j + 1] - tv[j]) / hr <= max_gap_factor * step):
            j += 1
        best = max(best, float((tv[j] - tv[i]) / hr))
        i = j + 1
    return best


def shear_window_stats(shear, times, genesis_time, lead_hours=48.0, low_threshold_ms=10.0):
    """Mean / minimum shear and low-shear persistence over [genesis - lead_hours, genesis]."""
    t = pd.DatetimeIndex(times)
    s = np.asarray(shear, float)
    g = pd.Timestamp(genesis_time)
    win = (t >= g - pd.Timedelta(hours=lead_hours)) & (t <= g)
    sv = s[win]
    tv = t[win]
    fin = np.isfinite(sv)
    return dict(
        shear_mean_ms=float(np.nanmean(sv)) if fin.any() else np.nan,
        shear_min_ms=float(np.nanmin(sv)) if fin.any() else np.nan,
        shear_at_genesis_ms=float(s[np.argmin(np.abs((t - g).values))]) if len(t) else np.nan,
        low_shear_hours=low_shear_persistence(sv, tv, low_threshold_ms) if fin.any() else np.nan,
        n_window_steps=int(fin.sum()),
    )


# ----------------------------------------------------------------------------- empirical percentiles


def empirical_percentile(value, reference, side="low"):
    """Empirical percentile of `value` within `reference` (missing reference ignored). side='low' returns
    the fraction of the reference at or below value (so a LOW shear gets a LOW percentile = rare-favorable);
    side='high' returns the fraction at or above. Returns (percentile, n, stderr) where stderr is the
    binomial standard error sqrt(p(1-p)/n). NaN value or empty reference -> (nan, n, nan)."""
    ref = np.asarray(reference, float)
    ref = ref[np.isfinite(ref)]
    n = int(ref.size)
    if n == 0 or not np.isfinite(value):
        return np.nan, n, np.nan
    if side == "high":
        p = float(np.mean(ref >= value))
    else:
        p = float(np.mean(ref <= value))
    se = float(np.sqrt(max(p * (1.0 - p), 0.0) / n))
    return round(p, 4), n, round(se, 4)


# ----------------------------------------------------------------------------- genesis-location rarity


def genesis_points(ibtracs_tracks):
    """First (earliest-time) point of every storm -> genesis table (sid, basin, season, lat, lon)."""
    g = ibtracs_tracks.sort_values(["sid", "time"]).groupby("sid", as_index=False).first()
    return g[["sid", "basin", "season", "lat", "lon"]]


def _smoothed_density(points_latlon, query_latlon, bandwidth_km=500.0):
    """Gaussian-kernel genesis density (storms per 10^6 km^2-ish, unnormalised relative measure) at each
    query point, summing exp(-0.5 (d/bw)^2) over all genesis points. Leave-one-out safe when query is the
    same set (the self term exp(0)=1 is subtracted)."""
    plat = np.asarray(points_latlon[0], float); plon = np.asarray(points_latlon[1], float)
    qlat = np.asarray(query_latlon[0], float); qlon = np.asarray(query_latlon[1], float)
    out = np.empty(len(qlat))
    for i in range(len(qlat)):
        d = haversine_km(qlat[i], qlon[i], plat, plon)
        out[i] = float(np.sum(np.exp(-0.5 * (d / bandwidth_km) ** 2)))
    return out


def genesis_rarity(ibtracs_tracks, min_storms=30, bandwidth_km=500.0):
    """Per-storm genesis-location rarity within its basin, spatially smoothed and leave-one-out.

    Returns a DataFrame (sid, basin, season, lat, lon, genesis_density, genesis_density_pct,
    genesis_rarity_pct, n_basin, status). genesis_density_pct is the percentile of the storm's local
    genesis density within its basin (LOW density = unusual location); genesis_rarity_pct = 1 -
    density_pct (HIGH = more unusual) for convenience. A basin with < min_storms reference storms is
    `insufficient_reference` with NaN percentiles -- never an extreme percentile from a few storms."""
    gp = genesis_points(ibtracs_tracks).copy()
    rows = []
    for basin, sub in gp.groupby("basin"):
        lat = sub["lat"].to_numpy(float); lon = sub["lon"].to_numpy(float)
        n = len(sub)
        if n < min_storms:
            for _, r in sub.iterrows():
                rows.append(dict(r, genesis_density=np.nan, genesis_density_pct=np.nan,
                                 genesis_rarity_pct=np.nan, n_basin=n, status="insufficient_reference"))
            continue
        dens = _smoothed_density((lat, lon), (lat, lon), bandwidth_km) - 1.0      # LOO: drop self term
        order = dens.argsort()
        pct = np.empty(n)
        pct[order] = (np.arange(1, n + 1)) / n                                    # empirical CDF rank
        for k, (_, r) in enumerate(sub.reset_index(drop=True).iterrows()):
            rows.append(dict(r, genesis_density=round(float(dens[k]), 4),
                             genesis_density_pct=round(float(pct[k]), 4),
                             genesis_rarity_pct=round(float(1.0 - pct[k]), 4),
                             n_basin=n, status="ok"))
    return pd.DataFrame(rows)


def genesis_rarity_by_basin(rarity_df):
    """Per-basin summary of the genesis-rarity table: sample size, density quantiles, status."""
    out = []
    for basin, sub in rarity_df.groupby("basin"):
        ok = sub[sub["status"] == "ok"]
        out.append(dict(
            basin=basin, n_storms=int(len(sub)), status=sub["status"].iloc[0],
            density_p10=round(float(ok["genesis_density"].quantile(0.10)), 4) if len(ok) else np.nan,
            density_median=round(float(ok["genesis_density"].median()), 4) if len(ok) else np.nan,
            density_p90=round(float(ok["genesis_density"].quantile(0.90)), 4) if len(ok) else np.nan,
        ))
    return pd.DataFrame(out).sort_values("basin").reset_index(drop=True)


# ----------------------------------------------------------------------------- candidate combination


# Each axis: (feature column, which tail is "exceptional", human label). Shear/location rarities are
# already percentiles; raw environmental descriptors are percentile-ranked across genesis events first.
EXCEPTIONAL_AXES = [
    ("shear_climo_pct", "low", "anomalously_low_shear"),
    ("rh600_pct", "high", "anomalously_moist"),
    ("sst_pct", "high", "anomalously_warm_sst"),
    ("vort850_env_pct", "high", "strong_background_vorticity"),
    ("div200_env_pct", "high", "strong_upper_divergence"),
    ("genesis_rarity_pct", "high", "unusual_genesis_location"),
]


def combine_exceptional(df, axes=EXCEPTIONAL_AXES, tail=0.10, min_axes=3):
    """Flag provisional exceptional-genesis candidates from an UNUSUAL COMBINATION of continuous axes.

    For each axis present, a storm is 'extreme on that axis' when its percentile is within `tail` of the
    exceptional tail. `n_exceptional_axes` counts them; `exceptional_combo_score` is the mean tail-depth
    over the AVAILABLE axes (coverage-aware, missing axes ignored -- never counted as 0). A storm is a
    provisional candidate when it is extreme on at least `min_axes` axes AND those axes span more than one
    diagnostic family (shear/thermo/dynamic/location) -- so no single rare-basin flag can qualify a storm.
    All continuous inputs are retained; this only adds columns."""
    e = df.copy()
    present = [(c, side, lab) for (c, side, lab) in axes if c in e.columns]
    depth_cols, hit_cols, fams = [], [], []
    family = {"shear_climo_pct": "shear", "rh600_pct": "thermo", "sst_pct": "thermo",
              "vort850_env_pct": "dynamic", "div200_env_pct": "dynamic", "genesis_rarity_pct": "location"}
    fam_of = []
    for c, side, lab in present:
        p = pd.to_numeric(e[c], errors="coerce")
        depth = (1.0 - p) if side == "high" else p            # 0 at the exceptional extreme
        d = f"_depth_{lab}"; h = f"ex_{lab}"
        e[d] = depth
        e[h] = (depth <= tail)
        depth_cols.append(d); hit_cols.append(h); fam_of.append(family.get(c, c))
    if not present:
        e["n_exceptional_axes"] = 0
        e["exceptional_combo_score"] = np.nan
        e["exceptional_families"] = ""
        e["exceptional_genesis_candidate"] = False
        return e
    e["n_exceptional_axes"] = e[hit_cols].sum(axis=1).astype(int)
    with np.errstate(invalid="ignore"):
        e["exceptional_combo_score"] = np.round(1.0 - np.nanmean(e[depth_cols].to_numpy(float), axis=1), 4)

    def fams_hit(row):
        return sorted({fam_of[k] for k, h in enumerate(hit_cols) if bool(row[h])})
    famlists = e.apply(fams_hit, axis=1)
    e["exceptional_families"] = famlists.map(lambda L: ";".join(L))
    e["exceptional_genesis_candidate"] = (e["n_exceptional_axes"] >= min_axes) & (famlists.map(len) >= 2)
    return e


# ----------------------------------------------------------------------------- selection pathways

BLOCKING = "blocking_interaction"
GENESIS = "exceptional_genesis_environment"


def assign_selection_pathway(storms, blocking_col="blocking_pathway", genesis_col="exceptional_genesis_candidate"):
    """Tag every storm's selection_pathway from the two INDEPENDENT pathways. A storm may qualify through
    BOTH; this never alters the blocking pathway, it only records which pathway(s) a storm meets.

    `storms` must have `sid` plus the two boolean columns (missing -> treated False). Returns the frame
    with added columns: blocking_interaction, exceptional_genesis_environment (bool) and selection_pathway
    (a ';'-joined label, '' when neither). The two pathways are reported separately -- callers that want a
    union do their own OR; nothing here is merged into the exclusion catalogue."""
    e = storms.copy()
    def _b(col):
        if col not in e:
            return pd.Series(False, index=e.index)
        return e[col].astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"])
    blk, gen = _b(blocking_col), _b(genesis_col)
    e[BLOCKING] = blk
    e[GENESIS] = gen
    e["selection_pathway"] = [";".join([p for p, f in ((BLOCKING, b), (GENESIS, g)) if f])
                              for b, g in zip(blk, gen)]
    return e
