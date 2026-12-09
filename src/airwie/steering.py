# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Environmental steering-flow diagnostics.

Hassanzadeh-style pressure-weighted steering flow (Hassanzadeh et al. 2020, Eq. 1-2, after Lee et
al. 2018):

    u_s = 0.8 * u850 + 0.2 * u200
    v_s = 0.8 * v850 + 0.2 * v200

averaged over a disc of radius steer_radius_deg (default 5 deg) around the TC centre. Averaging a
(roughly) axisymmetric vortex over a disc cancels its own rotational wind to leading order, leaving
the environmental flow that steers it.

NOTE (Phase 4.1 audit item): `box_values` (airwie.tc_tracker) selects grid points by great-circle
distance <= radius, i.e. a genuine spherical *disc*, not an unweighted lat/lon rectangle, and is
dateline-safe. The disc mean here is an unweighted mean over those points; an area/cos-lat weighting
is a possible refinement but is not applied, to preserve the original behaviour exactly.

Steering *anomalies* (event steering minus a day-of-year steering climatology) and the separation of
steering from actual TC translation are Checkpoint-3 work and live in airwie.tc_motion; this module
provides only the instantaneous environmental steering vector that both the original stall criterion
and the later anomaly diagnostics build on.
"""

import numpy as np

from airwie.blocking_tracker import DEFAULT_BLOCK_CFG
from airwie.tc_tracker import box_values


def steering_from_fields(u850, v850, u200, v200, grid, lat0, lon0, cfg=DEFAULT_BLOCK_CFG):
    """Disc-mean steering wind (u, v) at (lat0, lon0). Inputs are 2-D (lat, lon) arrays on `grid`."""
    r = cfg["steer_radius_deg"]
    u = cfg["steer_w850"] * box_values(u850, grid, lat0, lon0, r) + cfg["steer_w200"] * box_values(u200, grid, lat0, lon0, r)
    v = cfg["steer_w850"] * box_values(v850, grid, lat0, lon0, r) + cfg["steer_w200"] * box_values(v200, grid, lat0, lon0, r)
    return float(u.mean()), float(v.mean())


def steering_speed_direction(u, v):
    """(speed m/s, meteorological direction the flow is heading TOWARDS, degrees from north)."""
    speed = float(np.hypot(u, v))
    bearing = float((np.degrees(np.arctan2(u, v))) % 360.0)   # atan2(east, north)
    return speed, bearing
