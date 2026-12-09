# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Exclusion-window calculator (AIRWIE plan Phase 8) -- PREPARATORY, NOT AIFS-READY.

What this module DOES do now: given accepted event intervals, build +/- buffer_days exclusion windows,
merge overlaps, and report the total excluded calendar span. This is the "preliminary exclusion-window
calculator using five-day buffers" the plan asks for.

What this module deliberately does NOT do (AIRWIE scientific principle: do not equate excluded calendar
dates with removed training examples): it does not compute the fraction of AIFS training EXAMPLES
removed. That requires the actual AIFS sample construction -- input/target timestamp pairs,
autoregressive rollout windows, preprocessing/normalisation, and the UNION of all removed samples --
and must be evaluated against the real training manifest. `fraction_of_training_examples` therefore
raises NotImplementedError until that manifest is wired in. The <=5% budget constraint is
    N_removed_training_examples / N_original_training_examples <= 0.05
NOT (excluded_days / total_days).
"""

import pandas as pd

BUFFER_DAYS = 5
MAX_FRACTION_REMOVED = 0.05


def build_windows(intervals, buffer_days=BUFFER_DAYS):
    """
    intervals: iterable of (start, end) timestamps (an event's interaction interval).
    Returns a DataFrame of [win_start, win_end] with +/- buffer_days applied (not yet merged).
    """
    buf = pd.Timedelta(days=buffer_days)
    rows = [(pd.Timestamp(s) - buf, pd.Timestamp(e) + buf) for s, e in intervals]
    return pd.DataFrame(rows, columns=["win_start", "win_end"])


def merge_intervals(windows):
    """Merge overlapping/adjacent [win_start, win_end] rows. Returns a sorted, merged DataFrame."""
    if len(windows) == 0:
        return windows.copy()
    w = windows.sort_values("win_start").reset_index(drop=True)
    merged = [[w.loc[0, "win_start"], w.loc[0, "win_end"]]]
    for _, r in w.iloc[1:].iterrows():
        if r["win_start"] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], r["win_end"])
        else:
            merged.append([r["win_start"], r["win_end"]])
    return pd.DataFrame(merged, columns=["win_start", "win_end"])


def excluded_day_span(merged):
    """Total excluded calendar days across merged windows (a DIAGNOSTIC, not the training-example fraction)."""
    if len(merged) == 0:
        return 0.0
    return float(sum((r["win_end"] - r["win_start"]).total_seconds() for _, r in merged.iterrows()) / 86400.0)


def fraction_of_training_examples(*args, **kwargs):
    raise NotImplementedError(
        "Removed-training-example fraction requires the real AIFS sample manifest (input/target "
        "timestamps, autoregressive windows, preprocessing, and the union of removed samples). "
        "Phase 8 / later work -- do NOT substitute excluded_days/total_days for this.")
