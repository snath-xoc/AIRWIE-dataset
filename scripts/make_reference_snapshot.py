# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Make a development snapshot of the steering-reference table containing ONLY verified-complete years,
WITHOUT touching the live file (which may still be appended to by the running generator).

  python scripts/make_reference_snapshot.py --live results/tc_steering_reference_all.csv \
      --out results/airwie/reference_snapshot.csv --drop-last-year

--drop-last-year excludes the maximum season (which may be mid-write in the live run). Reading the live
CSV is read-only; the snapshot is written atomically to a separate path.
"""

import argparse
from pathlib import Path

import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser(description="Snapshot verified-complete years of the reference table")
    ap.add_argument("--live", required=True, help="the live/partial reference CSV (read-only)")
    ap.add_argument("--out", default="results/airwie/reference_snapshot.csv")
    ap.add_argument("--drop-last-year", action="store_true", help="exclude the max season (possibly mid-write)")
    a = ap.parse_args(argv)
    # keep_default_na=False preserves the North-Atlantic IBTrACS basin code "NA", which pandas would
    # otherwise read as a missing value -- the bug that stripped the basin from Atlantic storms
    # (Harvey, Sandy, Allison, Ike) in the earlier snapshot and made them look like insufficient_data.
    df = pd.read_csv(a.live, keep_default_na=False,            # read-only
                     na_values=["", "NaN", "nan", "NULL", "null", "#N/A"])
    if df["basin"].isna().any():
        raise SystemExit(f"[snapshot] {int(df['basin'].isna().sum())} rows have no basin in the live file; "
                         "the upstream reference is missing IBTrACS basin labels -- fix that first.")
    years = sorted(int(y) for y in df["season"].unique())
    if a.drop_last_year and len(years) > 1:
        keep = years[:-1]
    else:
        keep = years
    snap = df[df["season"].isin(keep)].copy()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out) + ".tmp"
    snap.to_csv(tmp, index=False)
    Path(tmp).replace(out)
    print(f"[snapshot] {len(snap)} rows, years {keep[0]}-{keep[-1]} ({len(keep)} complete years) -> {out} "
          f"(live file untouched)")


if __name__ == "__main__":
    main()
