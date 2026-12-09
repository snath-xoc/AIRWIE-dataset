# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Physically interpretable event feature vector (AIRWIE plan Phase 6.1): max standardised Z500 anomaly,
blocking area, blocking duration, gradient-reversal strength, steering-anomaly magnitude, steering-
anomaly direction relative to TC motion, minimum sustained TC translation speed, stall duration, max
track deflection, TC-block separation, interaction duration.

To be implemented at Checkpoint 5, once the Checkpoint-3/4 diagnostics that populate these fields
exist.
"""

_CP = "Checkpoint 5 (Phase 6.1): event feature extraction not yet implemented."


def build_feature_vector(*args, **kwargs):
    raise NotImplementedError(_CP)
