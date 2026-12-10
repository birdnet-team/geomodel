"""Open ocean: which places are far from land, and which species live there.

The student is fitted on a pool of cells. Without help it interpolates freely
across the sea, so land species near a coast spill hundreds of kilometers
offshore. ``distill.py`` (unless ``--no-ocean``) adds open-ocean cells to the pool and sets every
species to zero there except the marine ones: species with repeated records in
open-ocean training cells.

Land is the 1 km mask of ``global_land_mask``. A point is open ocean when the mask
has no land within ``buffer_km`` (tested on a filled disc of points), and a cell with
habitat data always counts as land, so small islands and coasts keep their species.

Antarctica is treated like the sea. The habitat layers end south of 57°S, so the
pool has no Antarctic land and the student would extend its fit there freely (a
swift at the South Pole). ``antarctic_cells`` adds the land south of 60°S to the
pool, and there too only marine species keep their rates: the birds and seals of
Antarctica all feed at sea, and the envelope removes them far from their records.

Ice caps get the same rule. Most of the Greenland ice sheet has no habitat data, and
the cells that do (permanent snow and ice, ``ICE_SHARE``) read as sea-level ice
because the elevation layer has no values there; either way the student put summer
birds and whales on the ice cap. ``ice_cap_cells`` adds the land between 59°N and
78.5°N without habitat data to the pool, and ``ice_mask`` marks it, the Antarctic land and
the habitat cells covered by ice. On ice, marine species keep
their rates within ``INLAND_KM`` of the sea; farther inland every species is set to 0.
"""

from __future__ import annotations

import math

import numpy as np

EARTH_RADIUS_KM = 6371.0
ANTARCTIC = -60.0  # latitude south of which land counts as sea
ARCTIC = (59.0, 78.5)  # latitudes between which land without habitat data counts as ice (the layers end at 78.8°N)
ICE_SHARE = 0.9    # share of permanent snow and ice (land cover class 15) from which a habitat cell counts as ice
INLAND_KM = 50.0   # farther than this from the sea, nothing keeps a rate on the ice


def _ring(lat: np.ndarray, lng: np.ndarray, radius_km: float, bearings: int) -> tuple[np.ndarray, np.ndarray]:
    """Points on a geodesic circle around each coordinate, ``[n, bearings]``."""
    angle = radius_km / EARTH_RADIUS_KM
    lat1, lng1 = np.radians(lat)[:, None], np.radians(lng)[:, None]
    bearing = np.linspace(0.0, 2.0 * np.pi, bearings, endpoint=False)[None]
    lat2 = np.arcsin(np.sin(lat1) * np.cos(angle) + np.cos(lat1) * np.sin(angle) * np.cos(bearing))
    lng2 = lng1 + np.arctan2(np.sin(bearing) * np.sin(angle) * np.cos(lat1),
                             np.cos(angle) - np.sin(lat1) * np.sin(lat2))
    return np.degrees(lat2), (np.degrees(lng2) + 180.0) % 360.0 - 180.0


def open_ocean(lat, lng, buffer_km: float = 25.0, rings: int = 5, bearings: int = 16) -> np.ndarray:
    """True where no land lies within ``buffer_km``.

    Tested on the center and on ``rings`` circles evenly spaced out to ``buffer_km``
    (16 points each, at most about 10 km apart on the outer circle), so islands a
    few kilometers across are found.
    """
    from global_land_mask import globe

    lat = np.clip(np.asarray(lat, np.float64).ravel(), -89.99, 89.99)
    lng = np.asarray(lng, np.float64).ravel()
    land = np.asarray(globe.is_land(lat, lng), bool)
    for k in range(1, rings + 1) if buffer_km > 0 else ():
        ring_lat, ring_lng = _ring(lat, lng, buffer_km * k / rings, bearings)
        ring_lat = np.clip(ring_lat, -89.99, 89.99)
        land |= np.asarray(globe.is_land(ring_lat.ravel(), ring_lng.ravel()), bool).reshape(len(lat), -1).any(1)
    return ~land


def ocean_cells(res: int = 3, buffer_km: float = 25.0) -> tuple[np.ndarray, np.ndarray]:
    """Centers of open-ocean H3 cells at ``res`` (resolution 3: ~12,000 km² each)."""
    import h3

    cells = [c for base in h3.get_res0_cells() for c in h3.cell_to_children(base, res)]
    centers = np.array([h3.cell_to_latlng(c) for c in cells])
    keep = open_ocean(centers[:, 0], centers[:, 1], buffer_km)
    return centers[keep, 0].astype(np.float32), centers[keep, 1].astype(np.float32)


def antarctic_cells(res: int = 4, south: float = ANTARCTIC, buffer_km: float = 25.0,
                    pole_res: int = 6, pole_lat: float = -88.5) -> tuple[np.ndarray, np.ndarray]:
    """Centers of H3 cells at ``res`` south of ``south`` that are not open ocean (resolution 4: ~1,800 km² each).

    Within ``pole_lat`` of the pole the cells are finer (``pole_res``, ~36 km² at 6). Longitude
    changes fast there, and with the coarse cells alone the few points on each circle around
    the pole leave the coordinate encoding free in between (Black-legged Kittiwake 0.84 at
    89.5°S in one test).
    """
    import h3

    cells = [c for base in h3.get_res0_cells() for c in h3.cell_to_children(base, res)]
    centers = np.array([h3.cell_to_latlng(c) for c in cells])
    centers = centers[(centers[:, 0] < south) & (centers[:, 0] >= pole_lat)]
    spacing_km = math.sqrt(2 * h3.average_hexagon_area(pole_res, unit='km^2') / math.sqrt(3))  # between centers
    k = int(math.ceil(1.2 * (90 + pole_lat) * 111.2 / spacing_km))
    pole = np.array([h3.cell_to_latlng(c) for c in h3.grid_disk(h3.latlng_to_cell(-90.0, 0.0, pole_res), k)])
    centers = np.concatenate([centers, pole[pole[:, 0] < pole_lat]])
    keep = ~open_ocean(centers[:, 0], centers[:, 1], buffer_km)
    return centers[keep, 0].astype(np.float32), centers[keep, 1].astype(np.float32)


def ice_cap_cells(habitat_cells: set, res: int = 4, band: tuple[float, float] = ARCTIC,
                  buffer_km: float = 25.0) -> tuple[np.ndarray, np.ndarray]:
    """Centers of H3 cells at ``res`` within the latitude ``band`` on land whose resolution-5 cell has no habitat data."""
    import h3

    cells = [c for base in h3.get_res0_cells() for c in h3.cell_to_children(base, res)]
    centers = np.array([h3.cell_to_latlng(c) for c in cells])
    centers = centers[(centers[:, 0] > band[0]) & (centers[:, 0] < band[1])]
    from global_land_mask import globe

    on_land = np.asarray(globe.is_land(centers[:, 0], centers[:, 1]), bool)
    uncovered = np.array([h3.latlng_to_cell(a, b, 5) not in habitat_cells for a, b in centers])
    keep = on_land & uncovered & ~open_ocean(centers[:, 0], centers[:, 1], buffer_km)
    return centers[keep, 0].astype(np.float32), centers[keep, 1].astype(np.float32)


def near_sea(lat, lng, km: float = INLAND_KM, rings: int = 5, bearings: int = 16) -> np.ndarray:
    """True where the land mask has water at the point or on circles out to ``km``."""
    from global_land_mask import globe

    lat = np.clip(np.asarray(lat, np.float64).ravel(), -89.99, 89.99)
    lng = np.asarray(lng, np.float64).ravel()
    water = ~np.asarray(globe.is_land(lat, lng), bool)
    for k in range(1, rings + 1):
        ring_lat, ring_lng = _ring(lat, lng, km * k / rings, bearings)
        ring_lat = np.clip(ring_lat, -89.99, 89.99)
        water |= ~np.asarray(globe.is_land(ring_lat.ravel(), ring_lng.ravel()), bool).reshape(len(lat), -1).all(1)
    return water


def ice_mask(lat, lng, has_habitat: np.ndarray, ice_share: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(ice, inland)`` per pool cell: on ice (Antarctic land, land in the ``ARCTIC`` band without
    habitat data, or habitat cells with at least ``ICE_SHARE`` permanent ice), and on ice farther
    than ``INLAND_KM`` from the sea."""
    from global_land_mask import globe

    lat = np.asarray(lat, np.float64)
    lng = np.asarray(lng, np.float64)
    on_land = np.asarray(globe.is_land(np.clip(lat, -89.99, 89.99), lng), bool)
    bare = ~has_habitat & on_land & ((lat < ANTARCTIC) | ((lat > ARCTIC[0]) & (lat < ARCTIC[1])))
    ice = bare | (has_habitat & (ice_share >= ICE_SHARE))
    inland = np.zeros_like(ice)
    if ice.any():
        inland[ice] = ~near_sea(lat[ice], lng[ice])
    return ice, inland


def marine_species(data, buffer_km: float = 25.0, min_rows: int = 5,
                   skip_cells: np.ndarray | None = None) -> np.ndarray:
    """Boolean per species: recorded in at least ``min_rows`` open-ocean training rows.

    Cells with habitat data are land, whatever the land mask says. ``skip_cells``
    (boolean per cell) leaves cells out, e.g. those held out near benchmark cells.
    """
    return sea_counts(data, buffer_km, skip_cells)[0] >= min_rows


def sea_share(data, buffer_km: float = 25.0, skip_cells: np.ndarray | None = None) -> np.ndarray:
    """Per species: share of its training rows in open-ocean cells (storm petrels 0.6, terns 0.03-0.07)."""
    sea, total = sea_counts(data, buffer_km, skip_cells)
    return sea / np.maximum(total, 1)


def sea_counts(data, buffer_km: float = 25.0, skip_cells: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per species: training rows in open-ocean cells and in all cells."""
    sea_cell = open_ocean(data.cell_lat, data.cell_lng, buffer_km) & ~data.cell_has_habitat
    keep = np.ones(len(sea_cell), bool) if skip_cells is None else ~skip_cells
    entries = np.repeat((sea_cell & keep)[data.row_cell], np.diff(data.ptr))
    sea = np.bincount(data.col[entries], minlength=data.n_species)
    total = np.bincount(data.col if skip_cells is None else data.col[np.repeat(keep[data.row_cell], np.diff(data.ptr))],
                        minlength=data.n_species)
    return sea, total
