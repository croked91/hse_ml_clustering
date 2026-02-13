# --- Экспорт GeoJSON ---

from __future__ import annotations

from typing import Any, Dict

try:
    from shapely.geometry import mapping
except ImportError as e:
    raise ImportError(
        "Missing dependency 'shapely'. Install it: pip install shapely"
    ) from e

from .geo import Projection, geometry_to_wgs84
from .zones import ZonesResult


def zones_to_feature_collection(
    zones_xy: ZonesResult,
    proj: Projection,
    cluster_orders_count: Dict[int, int],
) -> Dict[str, Any]:
    features = []
    for cid, geom_xy in zones_xy.polygons_by_cluster.items():
        geom_wgs84 = geometry_to_wgs84(geom_xy, proj)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "cluster_id": int(cid),
                    "orders_count": int(cluster_orders_count.get(int(cid), 0)),
                },
                "geometry": mapping(geom_wgs84),
            }
        )

    return {"type": "FeatureCollection", "features": features}
