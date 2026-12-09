# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
OPTIONAL validation of the ERA5-native TC detector against IBTrACS. IBTrACS is used here ONLY to
(a) report how many real storms the ERA5 detector recovers, and (b) quantify ERA5's intensity bias so
you can decide on cfg["category_mode"] / cfg["wind_scale"]. It never assigns a storm's category.

  python validate_era5_vs_ibtracs.py era5_out/era5_tc_tracks.csv era5_out/era5_tc_storm_summary.csv \
         IBTrACS.since1980.v04r01.nc

Outputs (printed + era5_out/validation_*.csv):
  * recall of IBTrACS storms (all >=34 kt, and Cat>=3 / Cat5 separately)
  * ERA5-vs-IBTrACS lifetime-max wind and min-pressure comparison over matched storms, with the
    median ratio -- a defensible starting point for cfg["wind_scale"].
"""

import sys

import numpy as np
import pandas as pd

from airwie.tc_tracker import MS_TO_KT, category_from_wind_kt, haversine_km

MATCH_KM = 300.0
MIN_MATCH_FRAC = 0.5


def load_ibtracs_points(nc_path):
    """Minimal loader (same wmo-first / usa-fallback convention as load_real_ibtracs.py)."""
    import xarray as xr
    ds = xr.open_dataset(nc_path)
    tt = np.char.strip(ds["track_type"].values.astype(str))
    m = np.isin(tt, ["main", "PROVISIONAL", "US-PROVISIONAL"])

    def merged(a, b):
        x = ds[a].values[m].copy()
        f = ds[b].values[m]
        x[np.isnan(x)] = f[np.isnan(x)]
        return x

    sid = np.char.strip(ds["sid"].values.astype(str))[m]
    n_dt = ds["time"].shape[1]
    df = pd.DataFrame(dict(
        sid=np.repeat(sid, n_dt),
        name=np.repeat(np.char.strip(ds["name"].values.astype(str))[m], n_dt),
        time=ds["time"].values[m].ravel(),
        lat=ds["lat"].values[m].ravel(), lon=ds["lon"].values[m].ravel(),
        wind_kt=merged("wmo_wind", "usa_wind").ravel(), mslp_hpa=merged("wmo_pres", "usa_pres").ravel()))
    df = df.dropna(subset=["time", "lat", "lon"])
    df["lon"] = (df["lon"] + 180) % 360 - 180
    return df


def match_storms(era5_pts, ref_pts):
    """
    era5_pts: track_id, time, lat, lon.  ref_pts: sid, time, lat, lon.
    A pair matches when >= MIN_MATCH_FRAC of the ERA5 track's points have the IBTrACS storm within
    MATCH_KM at the same time. Returns DataFrame (track_id, sid, frac, n).
    """
    m = era5_pts[["track_id", "time", "lat", "lon"]].merge(
        ref_pts[["sid", "time", "lat", "lon"]], on="time", suffixes=("", "_ref"))
    m["hit"] = haversine_km(m["lat"], m["lon"], m["lat_ref"], m["lon_ref"]) <= MATCH_KM
    n_pts = era5_pts.groupby("track_id").size().rename("n")
    hits = m[m["hit"]].groupby(["track_id", "sid"]).size().rename("hits").reset_index()
    hits = hits.merge(n_pts, left_on="track_id", right_index=True)
    hits["frac"] = hits["hits"] / hits["n"]
    best = hits.sort_values("frac", ascending=False).drop_duplicates("track_id")
    return best[best["frac"] >= MIN_MATCH_FRAC][["track_id", "sid", "frac", "n"]]


def validate(era5_pts, era5_storms, ref_pts, out_prefix=None):
    t0, t1 = era5_pts["time"].min(), era5_pts["time"].max()
    ref = ref_pts[(ref_pts["time"] >= t0) & (ref_pts["time"] <= t1) & (ref_pts["time"].dt.hour % 6 == 0)]
    matches = match_storms(era5_pts, ref)

    life = ref.groupby("sid").agg(ref_vmax_kt=("wind_kt", "max"), ref_min_mslp=("mslp_hpa", "min")).dropna(subset=["ref_vmax_kt"])
    life["ref_cat"] = category_from_wind_kt(life["ref_vmax_kt"])
    life["detected"] = life.index.isin(matches["sid"])
    recall = pd.DataFrame({
        "all_ts(>=34kt)": [life[life.ref_vmax_kt >= 34]["detected"].mean(), int((life.ref_vmax_kt >= 34).sum())],
        "cat>=3": [life[life.ref_cat >= 3]["detected"].mean(), int((life.ref_cat >= 3).sum())],
        "cat5": [life[life.ref_cat >= 5]["detected"].mean(), int((life.ref_cat >= 5).sum())],
    }, index=["recall", "n_ibtracs"])
    print("Recall of IBTrACS storms by the ERA5 detector (matched on track position):\n", recall.round(3).to_string())

    cmp_ = matches.merge(era5_storms[["track_id", "era5_vmax_kt", "era5_min_mslp_hpa", "era5_category"]], on="track_id") \
                  .merge(life, left_on="sid", right_index=True)
    strong = cmp_[cmp_["ref_cat"] >= 3]
    if len(strong):
        ratio = (strong["ref_vmax_kt"] / strong["era5_vmax_kt"]).median()
        print(f"\nMatched storms: {len(cmp_)} (of which IBTrACS Cat>=3: {len(strong)})")
        print(f"ERA5 lifetime-max wind vs IBTrACS (Cat>=3 matches): median ERA5/IBTrACS = "
              f"{(strong.era5_vmax_kt / strong.ref_vmax_kt).median():.2f}; "
              f"median pressure bias (ERA5 - IBTrACS) = {(strong.era5_min_mslp_hpa - strong.ref_min_mslp).median():+.1f} hPa")
        print(f"=> candidate cfg['wind_scale'] to correct ERA5 towards best-track = {ratio:.2f} "
              f"(1.0 = leave literal). Apply it deliberately; it is NOT applied automatically.")
    print("\nIBTrACS Cat vs ERA5-native category (matched storms):")
    print(pd.crosstab(cmp_["ref_cat"], cmp_["era5_category"]).to_string())
    if out_prefix:
        recall.to_csv(f"{out_prefix}_recall.csv")
        cmp_.to_csv(f"{out_prefix}_matched_storms.csv", index=False)
    return recall, cmp_


if __name__ == "__main__":
    pts = pd.read_csv(sys.argv[1], parse_dates=["time"])
    storms = pd.read_csv(sys.argv[2])
    ref = load_ibtracs_points(sys.argv[3])
    validate(pts, storms, ref, out_prefix="era5_out/validation")
