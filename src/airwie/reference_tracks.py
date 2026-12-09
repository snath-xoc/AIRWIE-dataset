# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Reference best tracks for the four AIRWIE development storms (AIRWIE plan Phase 2.1).

Each storm is specified by its IBTrACS SID and ATCF id (documented identifiers), plus a documented
best-track summary used only to (a) locate the storm in an IBTrACS file and (b) fill the "documented"
columns of the baseline table when an IBTrACS file is not supplied. Exact track positions/times come
from IBTrACS at run time -- nothing here fabricates positions.

IMPORTANT (plan Phase 2.1): for Sandy the FULL track through extratropical transition is retained --
`load_reference_track` does not truncate when the tropical warm-core classification ceases to hold,
because Sandy's blocking-associated deflection and landfall occur during/after that transition.
"""

import numpy as np
import pandas as pd

# Documented identifiers + summaries (sources: NHC Tropical Cyclone Reports; IBTrACS v04r01).
REFERENCE_STORMS = {
    "harvey": dict(
        name="HARVEY", season=2017, sid="2017228N14314", atcf="AL092017", basin="NA",
        summary="TX landfall 2017-08-25 ~Cat4 (~115 kt, ~937 hPa); stalled ~4-5 days over SE Texas; "
                "catastrophic Houston rainfall. Canonical blocking-associated STALL case.",
        expected="blocking_associated_stall"),
    "sandy": dict(
        name="SANDY", season=2012, sid="2012296N14283", atcf="AL182012", basin="NA",
        summary="Peak ~Cat3 (~100-115 kt, ~940 hPa) in the Caribbean; anomalous NW turn into NJ, "
                "landfall near Brigantine 2012-10-29/30 as a post-tropical cyclone. Canonical "
                "blocking-associated DEFLECTION case (N Atlantic/Greenland block). Retain post-tropical track.",
        expected="blocking_associated_deflection"),
    "allison": dict(
        name="ALLISON", season=2001, sid="2001157N27269", atcf="AL012001", basin="NA",
        summary="Tropical Storm (peak ~50 kt), June 2001; catastrophic Houston flooding; slow-moving. "
                "Never a hurricane -- a contrasting slow-mover to test the stall mechanism.",
        expected="blocking_associated_stall"),
    "ike": dict(
        name="IKE", season=2008, sid="2008245N17323", atcf="AL092008", basin="NA",
        summary="Peak ~Cat4 (~115 kt) in the Atlantic; Galveston TX landfall 2008-09-13 ~Cat2 (~95 kt); "
                "very large wind field; relatively FAST-moving at midlatitudes. Contrasting steering regime.",
        expected="contrast_fast_mover"),
}

# Nominal search windows (inclusive) for the IBTrACS match / ERA5 read. Padded generously; the actual
# storm extent comes from IBTrACS. buffer_days in the config adds the AIRWIE +/-5-day removal buffer.
SEARCH_WINDOWS = {
    "harvey": ("2017-08-16", "2017-09-03"),
    "sandy": ("2012-10-21", "2012-11-02"),
    "allison": ("2001-06-04", "2001-06-18"),
    "ike": ("2008-09-01", "2008-09-15"),
}


def load_reference_track(nc_path, key, keep_post_tropical=True):
    """
    Extract one storm's full best track from an IBTrACS netCDF.

    nc_path : path to IBTrACS.since1980.v04r01.nc (or similar).
    key     : one of REFERENCE_STORMS.
    Returns a DataFrame: time, lat, lon, wind_kt, mslp_hpa, nature, sid, name  (time-sorted, deduped),
    matched by SID first, else by (name, season). Raises if the storm cannot be found.
    """
    import xarray as xr

    spec = REFERENCE_STORMS[key]
    ds = xr.open_dataset(nc_path)
    sid_all = np.char.strip(ds["sid"].values.astype(str))
    name_all = np.char.strip(ds["name"].values.astype(str))
    season_all = ds["season"].values

    idx = np.nonzero(sid_all == spec["sid"])[0]
    how = "sid"
    if len(idx) == 0:
        idx = np.nonzero((name_all == spec["name"]) & (season_all == spec["season"]))[0]
        how = "name+season"
    if len(idx) == 0:
        raise ValueError(f"{key}: not found in {nc_path} by SID {spec['sid']} or name {spec['name']} {spec['season']}")
    i = int(idx[0])

    def var(primary, fallback):
        p = ds[primary].values[i].astype(float)
        f = ds[fallback].values[i].astype(float)
        p[np.isnan(p)] = f[np.isnan(p)]
        return p

    time = ds["time"].values[i]
    lat = ds["lat"].values[i].astype(float)
    lon = ds["lon"].values[i].astype(float)
    wind = var("wmo_wind", "usa_wind")
    pres = var("wmo_pres", "usa_pres")
    nature = np.char.strip(ds["nature"].values[i].astype(str)) if "nature" in ds else np.array([""] * len(lat))

    df = pd.DataFrame(dict(time=time, lat=lat, lon=lon, wind_kt=wind, mslp_hpa=pres, nature=nature))
    df = df.dropna(subset=["lat", "lon"]).copy()
    df["lon"] = (df["lon"] + 180) % 360 - 180
    df["sid"] = sid_all[i]
    df["name"] = name_all[i]
    if not keep_post_tropical:
        df = df[df["nature"].isin(["TS", "SS"])]            # tropical/subtropical only (NOT default)
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    df.attrs["match_how"] = how
    return df


def reference_summary_frame():
    """The documented-identifier table (no ERA5/IBTrACS needed) for the baseline report."""
    rows = []
    for key, s in REFERENCE_STORMS.items():
        w = SEARCH_WINDOWS[key]
        rows.append(dict(key=key, name=s["name"], season=s["season"], sid=s["sid"], atcf=s["atcf"],
                         basin=s["basin"], search_start=w[0], search_end=w[1],
                         expected_signature=s["expected"], documented_summary=s["summary"]))
    return pd.DataFrame(rows)
