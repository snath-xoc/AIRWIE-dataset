# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""Phase 3-8 stubs raise clearly; the implemented catalogue schema and exclusion math work."""

import pandas as pd
import pytest

from airwie import analogues, blocking_index, event_features, rarity, tc_motion
from airwie.catalogue import (EventRecord, load_catalogue, save_catalogue,
                              to_dataframe)
from airwie.exclusion import (build_windows, excluded_day_span,
                              fraction_of_training_examples, merge_intervals)


@pytest.mark.parametrize("fn", [
    blocking_index.tibaldi_molteni_index,
    tc_motion.translation_velocity,
    tc_motion.track_deflection,
    event_features.build_feature_vector,
    rarity.mahalanobis_rarity,
    rarity.nearest_neighbour_distance,
    analogues.nearest_analogues,
    fraction_of_training_examples,
])
def test_stub_raises_notimplemented(fn):
    with pytest.raises(NotImplementedError):
        fn()


def test_catalogue_roundtrip(tmp_path):
    rec = EventRecord(event_id="harvey-2017", storm_name="HARVEY", year=2017,
                      event_type="blocking_associated_stall", selection_reason="baseline demo",
                      curation_status="candidate").validate()
    p = tmp_path / "cat.json"
    save_catalogue([rec], p)
    back = load_catalogue(p)
    assert len(back) == 1 and back[0].storm_name == "HARVEY"
    assert list(to_dataframe(back).columns)[:3] == ["event_id", "storm_name", "year"]


def test_catalogue_validates_enums():
    with pytest.raises(ValueError):
        EventRecord(event_id="x", storm_name="X", year=2000, event_type="not_a_type").validate()
    with pytest.raises(ValueError):
        EventRecord(event_id="x", storm_name="X", year=2000, event_type="", curation_status="bogus").validate()


def test_exclusion_windows_merge_and_span():
    intervals = [(pd.Timestamp("2017-08-25"), pd.Timestamp("2017-08-29")),
                 (pd.Timestamp("2017-08-28"), pd.Timestamp("2017-08-30"))]   # overlap after buffering
    windows = build_windows(intervals, buffer_days=5)
    merged = merge_intervals(windows)
    assert len(merged) == 1                                                  # overlapping -> merged
    # span = (2017-08-30 + 5d) - (2017-08-25 - 5d) = 15 days
    assert abs(excluded_day_span(merged) - 15.0) < 1e-6


def test_exclusion_fraction_is_not_faked():
    with pytest.raises(NotImplementedError):
        fraction_of_training_examples(excluded_days=100, total_days=10000)
