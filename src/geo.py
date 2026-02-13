# --- Проекция ---

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from pyproj import Transformer
except ImportError as e:
    raise ImportError(
        "Missing dependency 'pyproj'. Install it: pip install pyproj"
    ) from e

try:
    from shapely.ops import transform as shapely_transform
except ImportError as e:
    raise ImportError(
        "Missing dependency 'shapely'. Install it: pip install shapely"
    ) from e

@dataclass(frozen=True)
class Projection:
    src_crs: str
    dst_crs: str
    to_dst: Transformer
    to_src: Transformer


def build_projection(
    dst_crs: str = "EPSG:3857", src_crs: str = "EPSG:4326"
) -> Projection:
    to_dst = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    to_src = Transformer.from_crs(dst_crs, src_crs, always_xy=True)
    return Projection(src_crs=src_crs, dst_crs=dst_crs, to_dst=to_dst, to_src=to_src)


def project_points_latlon_to_xy(
    lat: np.ndarray, lon: np.ndarray, proj: Projection
) -> np.ndarray:
    x, y = proj.to_dst.transform(lon, lat)
    return np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])


def geometry_to_wgs84(geom, proj: Projection):
    return shapely_transform(lambda x, y, z=None: proj.to_src.transform(x, y), geom)
