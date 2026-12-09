# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Joint multivariate physical rarity (AIRWIE plan Phase 6.3): robust Mahalanobis distance where
covariance estimation is reliable, plus nearest-neighbour distances as an independent diagnostic.
Do NOT assume Gaussian features; do NOT convert distances to tail probabilities unless calibration
supports it; report uncertainty and sensitivity to feature/reference choices. Rarity is NOT the same
as OOD (principle 5).

To be implemented at Checkpoint 5, against a documented reference distribution that includes both
block-interacting and non-interacting TC environments.
"""

_CP = "Checkpoint 5 (Phase 6.3): joint-rarity analysis not yet implemented."


def mahalanobis_rarity(*args, **kwargs):
    raise NotImplementedError(_CP)


def nearest_neighbour_distance(*args, **kwargs):
    raise NotImplementedError(_CP)
