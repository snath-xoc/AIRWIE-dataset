# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Basin-relative motion reference: nearest-rank percentile, sparse-basin handling, zero/tied stall,
missing deflection, leave-one-out percentiles, and classification."""

import numpy as np
import pandas as pd

from airwie import basin_motion as bm


def _df(rows):
    return pd.DataFrame(rows, columns=["sid", "basin", "stall_hours", "deflection_deg"])


def test_nearest_rank_convention():
    # 20 values 0..19; nearest-rank 95th = value at rank ceil(0.95*20)=19 -> the 19th (1-indexed) = 18
    assert bm.nearest_rank(list(range(20)), 95) == 18.0
    assert np.isnan(bm.nearest_rank([], 95))
    assert bm.nearest_rank([5.0], 95) == 5.0            # single value


def test_sparse_basin_is_insufficient_not_global():
    rows = [("a", "NA", h, 10) for h in range(40)] + [("s1", "SA", 5, 5), ("s2", "SA", 200, 170)]
    t = bm.build_thresholds(_df(rows), min_storms=30)
    na = t[t["basin"] == "NA"].iloc[0]
    sa = t[t["basin"] == "SA"].iloc[0]
    assert na["status"] == "ok" and np.isfinite(na["q95_stall_hours"])
    assert sa["status"] == "insufficient_reference"
    assert np.isnan(sa["q95_stall_hours"]) and np.isnan(sa["q95_deflection_deg"])
    # a sparse-basin storm classifies as None/insufficient, never forced to a global threshold
    passed, status = bm.classify_basin_motion(200.0, 170.0, "SA", t)
    assert passed is None and status == "insufficient_reference"


def test_zero_inflated_and_tied_stall():
    # 34 storms, 30 with stall 0 (zero-inflated), 4 long; Q95 must fall in the tail, not be 0
    rows = [(f"z{i}", "WP", 0.0, 20.0) for i in range(30)] + \
           [("l1", "WP", 60.0, 20), ("l2", "WP", 60.0, 20), ("l3", "WP", 72.0, 20), ("l4", "WP", 90.0, 20)]
    t = bm.build_thresholds(_df(rows), min_storms=30)
    wp = t[t["basin"] == "WP"].iloc[0]
    assert wp["q95_stall_hours"] >= 60.0                 # tail, not dragged to 0 by the zeros
    # ties at the threshold count as passing (>=)
    passed, _ = bm.classify_basin_motion(60.0, 20.0, "WP", t)
    assert passed is True


def test_missing_deflection_preserved():
    rows = [(f"a{i}", "EP", float(i), (np.nan if i % 2 else float(i * 3))) for i in range(40)]
    d = _df(rows)
    t = bm.build_thresholds(d, min_storms=30)
    assert np.isfinite(t[t["basin"] == "EP"].iloc[0]["q95_deflection_deg"])   # NaNs ignored, not zeroed
    loo = bm.leave_one_out_percentile(d, "deflection_deg")
    # storms with missing deflection get NaN percentile (missing, not low)
    assert loo[d["deflection_deg"].isna()].isna().all()


def test_leave_one_out_percentile_excludes_self():
    rows = [(f"a{i}", "SI", float(i), 10.0) for i in range(10)]
    d = _df(rows)
    loo = bm.leave_one_out_percentile(d, "stall_hours")
    # the max storm (value 9): all 9 others are <= 9 -> percentile 1.0 (self excluded, 9/9)
    assert loo.iloc[9] == 1.0
    # the min storm (value 0): 0 of the other 9 are <= 0 (strictly, others are 1..9) -> 0.0
    assert loo.iloc[0] == 0.0


def test_classify_matches_thresholds():
    rows = [(f"a{i}", "NA", float(i * 2), float(i * 4)) for i in range(50)]
    t = bm.build_thresholds(_df(rows), min_storms=30)
    q_s = t[t["basin"] == "NA"].iloc[0]["q95_stall_hours"]
    assert bm.classify_basin_motion(q_s, 0.0, "NA", t)[0] is True        # stall at threshold passes
    assert bm.classify_basin_motion(q_s - 1, 0.0, "NA", t)[0] is False   # below both fails


def test_driver_end_to_end(tmp_path):
    import datetime as dt
    import importlib.util
    import sys
    from pathlib import Path

    # synthetic IBTrACS-format CSV: 2 header rows, several NA storms + one sparse SA storm
    hdr = ["SID", "SEASON", "NUMBER", "BASIN", "SUBBASIN", "NAME", "ISO_TIME", "NATURE", "LAT", "LON"]
    rows = [hdr, ["", "Year", "", "", "", "", "", "", "degrees_north", "degrees_east"]]
    def storm(sid, basin, season, lat0, lon0, dlat, dlon, n=8):
        t0 = dt.datetime(season, 8, 1)
        for i in range(n):
            t = t0 + dt.timedelta(hours=6 * i)
            rows.append([sid, str(season), "1", basin, "MM", "TEST", t.strftime("%Y-%m-%d %H:%M:%S"),
                         "TS", f"{lat0+dlat*i:.1f}", f"{lon0+dlon*i:.1f}"])
    for k in range(5):                                    # 5 NA storms, varied motion
        storm(f"19902{k:02d}N10300", "NA", 1990, 20.0, -60.0, 0.1 * k, 0.5 - 0.2 * k)
    storm("2004086S29318", "SA", 2004, -28.0, -42.0, 0.0, -0.5)   # sparse-basin (Catarina-like)
    csv = tmp_path / "ibtracs.csv"
    csv.write_text("\n".join(",".join(r) for r in rows) + "\n")

    spec = importlib.util.spec_from_file_location("drv", Path(__file__).resolve().parents[1] / "scripts" / "airwie_basin_thresholds.py")
    drv = importlib.util.module_from_spec(spec); sys.modules["drv"] = drv; spec.loader.exec_module(drv)
    drv.main(["--ibtracs", str(csv), "--out", str(tmp_path), "--period", "1980", "2022", "--min-storms", "3"])

    RNA = dict(keep_default_na=False, na_values=["", "NaN", "nan"])   # keep the "NA" basin code a string
    th = pd.read_csv(tmp_path / "basin_motion_thresholds.csv", **RNA)
    assert {"NA", "SA"}.issubset(set(th["basin"]))
    assert th[th["basin"] == "NA"].iloc[0]["status"] == "ok"
    assert th[th["basin"] == "SA"].iloc[0]["status"] == "insufficient_reference"
    cat = pd.read_csv(tmp_path / "airwie_candidates_basin_percentiles.csv", **RNA)
    sa = cat[cat["sid"] == "2004086S29318"].iloc[0]
    assert sa["motion_reference_status"] == "insufficient_reference"
    assert not bool(sa["blocking_evaluated"])            # never evaluated (no ERA5 join)
