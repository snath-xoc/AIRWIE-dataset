# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""
Coastline / land diagnostics for the AIRWIE diversity layer.

Uses an ACTUAL coastline (the `global_land_mask` package, a ~1 km land/ocean mask derived from Natural
Earth that ships with the package and needs no network at runtime) -- NOT a rectangular geographic box.
From that mask we build, once, a global set of coastline points (land cells adjacent to ocean at a
configurable coarse spacing) and index them in a KD-tree on the unit sphere, so nearest-coastline
distance for a TC position is a fast great-circle query. `is_land` is the mask's own point lookup.

The package is an OPTIONAL dependency: if it is not installed, CoastlineIndex.available() is False and
the diversity script reports what is missing rather than silently substituting a crude approximation.
"""

import numpy as np

R_EARTH_KM = 6371.0


def _have_mask():
    try:
        import global_land_mask  # noqa: F401
        return True
    except ImportError:
        return False


def _xyz(lat, lon):
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


class CoastlineIndex:
    """Global coastline index. Build once (optionally cached to an .npz) and reuse for all storms."""

    def __init__(self, coast_lat, coast_lon, resolution_deg):
        from scipy.spatial import cKDTree
        self.coast_lat = np.asarray(coast_lat, float)
        self.coast_lon = np.asarray(coast_lon, float)
        self.resolution_deg = float(resolution_deg)
        self._tree = cKDTree(_xyz(self.coast_lat, self.coast_lon))

    @staticmethod
    def available():
        return _have_mask()

    @classmethod
    def build(cls, resolution_deg=0.1, cache=None):
        """Build (or load from `cache`) the global coastline point set at `resolution_deg` spacing."""
        from pathlib import Path
        if cache is not None and Path(cache).exists():
            d = np.load(cache)
            if float(d["resolution_deg"]) == float(resolution_deg):
                return cls(d["lat"], d["lon"], resolution_deg)
        if not _have_mask():
            raise RuntimeError("global_land_mask is not installed; cannot build an actual coastline. "
                               "Install it (pip install global-land-mask) or pass a coastline cache.")
        from global_land_mask import globe
        res = float(resolution_deg)
        lats = np.arange(-90 + res / 2, 90, res)
        lons = np.arange(-180 + res / 2, 180, res)
        lon_g, lat_g = np.meshgrid(lons, lats)
        land = globe.is_land(lat_g, lon_g)
        # a coastline cell is one that differs from a 4-neighbour (land next to ocean)
        edge = np.zeros_like(land)
        edge[:-1, :] |= land[1:, :] != land[:-1, :]; edge[1:, :] |= land[1:, :] != land[:-1, :]
        edge[:, :-1] |= land[:, 1:] != land[:, :-1]; edge[:, 1:] |= land[:, 1:] != land[:, :-1]
        clat, clon = lat_g[edge], lon_g[edge]
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, lat=clat, lon=clon, resolution_deg=res)
        return cls(clat, clon, res)

    def distance_km(self, lat, lon):
        """Great-circle distance (km) from each (lat, lon) to the nearest coastline point. Vectorised."""
        d_chord, _ = self._tree.query(_xyz(np.atleast_1d(lat), np.atleast_1d(lon)))
        gc = 2.0 * R_EARTH_KM * np.arcsin(np.clip(d_chord / 2.0, 0.0, 1.0))
        return gc if np.ndim(lat) else float(gc[0])

    def nearest_coast(self, lat, lon):
        """(lat, lon) of the nearest coastline point to one position -- used for the landward-motion test."""
        _, i = self._tree.query(_xyz(np.atleast_1d(lat), np.atleast_1d(lon)))
        i = int(np.atleast_1d(i)[0])
        return float(self.coast_lat[i]), float(self.coast_lon[i])

    @staticmethod
    def is_land(lat, lon):
        from global_land_mask import globe
        return globe.is_land(np.asarray(lat, float), np.asarray(lon, float))
