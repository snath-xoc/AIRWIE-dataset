# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Independent blocking diagnostic: a Tibaldi-Molteni-type meridional Z500-gradient-reversal index,
to be RETAINED ALONGSIDE the airwie.blocking_tracker anomaly-object method (not replacing it) and
used initially for validation/comparison (AIRWIE plan Phase 3.2).

A positive Z500 anomaly is not the same thing as a block; this module supplies the dynamical
gradient-reversal check. To be implemented at Checkpoint 3 using a published formulation (latitude
bands, gradient conventions and persistence requirements documented explicitly, not silently
substituted).
"""

_CP = "Checkpoint 3 (Phase 3.2): independent gradient-reversal blocking index not yet implemented."


def tibaldi_molteni_index(*args, **kwargs):
    raise NotImplementedError(_CP)
