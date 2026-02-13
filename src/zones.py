# --- Построение зон ---

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, cast

import numpy as np

try:
    from shapely.geometry import MultiPoint, MultiPolygon, Point, Polygon
    from shapely.ops import unary_union
except ImportError as e:
    raise ImportError(
        "Missing dependency 'shapely'. Install it: pip install shapely"
    ) from e

Geometry = Polygon | MultiPolygon


@dataclass(frozen=True)
class ZonesResult:
    polygons_by_cluster: Dict[int, Geometry]


def _unique_clusters(labels: np.ndarray) -> np.ndarray:
    uniq = np.unique(labels.astype(int))
    uniq = uniq[uniq >= 0]
    return np.sort(uniq)


def _cluster_points_xy(xy: np.ndarray, labels: np.ndarray, cid: int) -> np.ndarray:
    return xy[labels == cid]


def _build_raw_zone_buffered_union(
    points_xy: np.ndarray, point_buffer_m: float
) -> Geometry:
    if points_xy.shape[0] == 1:
        x, y = points_xy[0]
        return Point(float(x), float(y)).buffer(float(point_buffer_m))

    geoms = [
        Point(float(x), float(y)).buffer(float(point_buffer_m)) for x, y in points_xy
    ]
    return cast(Geometry, unary_union(geoms))


def _build_raw_zone_convex_hull(
    points_xy: np.ndarray, hull_buffer_m: float
) -> Geometry:
    if points_xy.shape[0] == 1:
        x, y = points_xy[0]
        return Point(float(x), float(y)).buffer(float(hull_buffer_m))

    mp = MultiPoint([(float(x), float(y)) for x, y in points_xy])
    hull = mp.convex_hull
    return cast(Geometry, hull.buffer(float(hull_buffer_m)))


def _fix(g: Geometry) -> Geometry:
    return cast(Geometry, g.buffer(0))


def _iter_polygons(g: Geometry) -> Iterable[Polygon]:
    if isinstance(g, Polygon):
        yield g
    elif isinstance(g, MultiPolygon):
        yield from g.geoms


def _drop_small_parts(g: Geometry, min_area_m2: float) -> Geometry:
    if min_area_m2 <= 0:
        return g
    polys = [p for p in _iter_polygons(g) if float(p.area) >= float(min_area_m2)]
    if not polys:
        return cast(Geometry, unary_union([]))
    return cast(Geometry, unary_union(polys))


def _close_small_holes(poly: Polygon, min_hole_area_m2: float) -> Polygon:
    if min_hole_area_m2 <= 0:
        return poly

    keep = []
    for ring in poly.interiors:
        hole = Polygon(ring)
        if float(hole.area) >= float(min_hole_area_m2):
            keep.append(ring)

    return Polygon(poly.exterior, keep)


def _close_holes(g: Geometry, min_hole_area_m2: float) -> Geometry:
    if min_hole_area_m2 <= 0:
        return g
    polys = [_close_small_holes(p, min_hole_area_m2) for p in _iter_polygons(g)]
    return cast(Geometry, unary_union(polys))


def _smooth(g: Geometry, smooth_m: float) -> Geometry:
    if smooth_m <= 0:
        return g
    d = float(smooth_m)
    return _fix(cast(Geometry, g.buffer(d).buffer(-d)))


def _simplify(g: Geometry, simplify_m: float) -> Geometry:
    if simplify_m <= 0:
        return g
    return _fix(cast(Geometry, g.simplify(float(simplify_m), preserve_topology=True)))


def _keep_largest_component(g: Geometry) -> Geometry:
    if isinstance(g, Polygon):
        return g
    if isinstance(g, MultiPolygon):
        polys = list(g.geoms)
        if not polys:
            return cast(Geometry, unary_union([]))
        return max(polys, key=lambda p: float(p.area))
    return g


def _resolve_overlaps_by_priority(
    zones: Dict[int, Geometry], priority: Dict[int, int]
) -> Dict[int, Geometry]:
    ordered = sorted(
        zones.keys(), key=lambda cid: int(priority.get(cid, 0)), reverse=True
    )

    occupied: Optional[Geometry] = None
    out: Dict[int, Geometry] = {}

    for cid in ordered:
        g = zones[cid]

        if occupied is not None and (not occupied.is_empty):
            g = _fix(cast(Geometry, g.difference(occupied)))

        if g.is_empty:
            continue

        out[cid] = g
        occupied = g if occupied is None else _fix(cast(Geometry, occupied.union(g)))

    return out


def build_zones_from_points_xy(
    xy: np.ndarray,
    labels: np.ndarray,
    *,
    method: str,
    point_buffer_m: float = 180.0,
    hull_buffer_m: float = 400.0,
    smooth_m: float = 120.0,
    outer_buffer_m: float = 400.0,
    simplify_m: float = 60.0,
    min_part_area_m2: float = 200_000.0,
    min_hole_area_m2: float = 50_000.0,
    keep_largest_component: bool = False,
    resolve_overlaps: bool = True,
) -> ZonesResult:
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("xy must be shape (N,2)")
    if labels.shape[0] != xy.shape[0]:
        raise ValueError("labels length must match xy length")

    clusters = _unique_clusters(labels)
    if clusters.size == 0:
        raise ValueError(
            "No clusters found (all labels are -1). Adjust clustering params."
        )

    zones: Dict[int, Geometry] = {}
    sizes: Dict[int, int] = {}

    for cid in clusters.tolist():
        cid = int(cid)
        pts = _cluster_points_xy(xy, labels, cid)
        if pts.shape[0] == 0:
            continue

        sizes[cid] = int(pts.shape[0])

        if method == "buffered_union":
            g = _build_raw_zone_buffered_union(pts, float(point_buffer_m))
        elif method == "convex_hull":
            g = _build_raw_zone_convex_hull(pts, float(hull_buffer_m))
        else:
            raise ValueError(f"Unknown zones method: {method}")

        g = _fix(g)
        if g.is_empty:
            continue

        g = _drop_small_parts(g, float(min_part_area_m2))
        if g.is_empty:
            continue

        g = _close_holes(g, float(min_hole_area_m2))
        g = _fix(g)

        g = _smooth(g, float(smooth_m))

        if float(outer_buffer_m) > 0:
            g = _fix(cast(Geometry, g.buffer(float(outer_buffer_m))))

        g = _simplify(g, float(simplify_m))

        if keep_largest_component:
            g = _fix(_keep_largest_component(g))

        if g.is_empty:
            continue

        zones[cid] = g

    if resolve_overlaps:
        zones = _resolve_overlaps_by_priority(zones, sizes)

    return ZonesResult(polygons_by_cluster=zones)
