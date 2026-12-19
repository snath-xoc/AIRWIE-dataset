# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Event-catalogue schema (AIRWIE plan Phase 8). A simple, stable record for each curated event that can
later support training-data exclusion. This is the SCHEMA and (de)serialisation only -- it does not
itself decide curation; populating `physical_features` / `joint_rarity` depends on the Checkpoint-5
diagnostics.
"""

from dataclasses import asdict, dataclass, field

import pandas as pd

EVENT_TYPES = ("blocking_associated_stall", "blocking_associated_deflection", "blocking_associated_both")
# `provisionally_selected`: automatically selected by the pipeline but NOT yet reviewed -- it must not be
# reported as a scientifically `accepted` event until the physical interaction has been checked.
CURATION_STATUS = ("candidate", "provisionally_selected", "accepted", "rejected", "needs_review")


@dataclass
class EventRecord:
    event_id: str
    storm_name: str
    year: int
    event_type: str                         # one of EVENT_TYPES (or "" if not yet classified)
    storm_start: str | None = None       # ISO8601
    storm_end: str | None = None
    interaction_start: str | None = None
    interaction_end: str | None = None
    blocking_start: str | None = None
    blocking_end: str | None = None
    selection_reason: str = ""
    physical_features: dict = field(default_factory=dict)
    joint_rarity: float | None = None
    reference_sources: list = field(default_factory=list)
    curation_status: str = "candidate"      # one of CURATION_STATUS

    def validate(self):
        if self.event_type and self.event_type not in EVENT_TYPES:
            raise ValueError(f"event_type {self.event_type!r} not in {EVENT_TYPES}")
        if self.curation_status not in CURATION_STATUS:
            raise ValueError(f"curation_status {self.curation_status!r} not in {CURATION_STATUS}")
        return self


def to_dataframe(records):
    return pd.DataFrame([asdict(r) for r in records])


def save_catalogue(records, path):
    import json

    with open(path, "w") as fh:
        json.dump([asdict(r) for r in records], fh, indent=2, default=str)
    return path


def load_catalogue(path):
    import json

    with open(path) as fh:
        return [EventRecord(**d).validate() for d in json.load(fh)]
