# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
TC motion diagnostics: actual translation velocity (great-circle, from timestamps) and anomalous
track deflection -- kept SEPARATE from environmental steering (airwie.steering). AIRWIE scientific
principle 3: do not equate steering speed with TC translation speed; compute and report both.

To be implemented at Checkpoint 3 (Phase 4.3-4.4): translation speed/direction with time-based
smoothing; duration below 2/5/8 km/h thresholds (sensitivity, not a universal stall definition);
bearing change over configurable windows; motion relative to climatological and pre-interaction
steering; circular-angle deflection. Two distinct response classes (blocking-associated STALL vs
blocking-associated DEFLECTION) are built on these.
"""

_CP = "Checkpoint 3 (Phase 4): TC translation/deflection diagnostics not yet implemented."


def translation_velocity(*args, **kwargs):
    raise NotImplementedError(_CP)


def track_deflection(*args, **kwargs):
    raise NotImplementedError(_CP)
