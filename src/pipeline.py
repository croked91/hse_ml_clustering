# --- Пайплайн ---

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from .clustering import cluster_id_counts, cluster_points_xy
from .config import AppConfig
from .geo import build_projection, project_points_latlon_to_xy
from .geojson_export import zones_to_feature_collection
from .zones import ZonesResult, build_zones_from_points_xy


def run_pipeline_from_points(
    cfg: AppConfig,
    *,
    lat: np.ndarray,
    lon: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, Any], ZonesResult, np.ndarray, np.ndarray, np.ndarray]:
    proj = build_projection(dst_crs=cfg.geo.projection)

    xy = project_points_latlon_to_xy(
        lat=lat.astype(float), lon=lon.astype(float), proj=proj
    )

    cluster_res = cluster_points_xy(xy, cfg.clustering)
    labels = cluster_res.labels.astype(int)

    counts = cluster_id_counts(labels)

    zones_xy = build_zones_from_points_xy(
        xy=xy,
        labels=labels,
        method=cfg.zones.method,
        point_buffer_m=cfg.zones.point_buffer_m,
        hull_buffer_m=cfg.zones.hull_buffer_m,
        smooth_m=cfg.zones.smooth_m,
        outer_buffer_m=cfg.zones.outer_buffer_m,
        simplify_m=cfg.zones.simplify_m,
        min_part_area_m2=cfg.zones.min_part_area_m2,
        min_hole_area_m2=cfg.zones.min_hole_area_m2,
        keep_largest_component=cfg.zones.keep_largest_component,
        resolve_overlaps=cfg.zones.resolve_overlaps,
    )

    zones_geojson = zones_to_feature_collection(zones_xy, proj, counts)

    summary = {
        "num_points": int(lat.shape[0]),
        "projection": cfg.geo.projection,
        "clustering": {
            "method": cfg.clustering.method,
            "noise_policy": cfg.clustering.noise_policy,
            "random_seed": int(cfg.clustering.random_seed),
        },
        "zones": {
            "method": cfg.zones.method,
        },
        "clusters": {
            "num_clusters": int(cluster_res.num_clusters),
            "noise_count": int(cluster_res.noise_count),
        },
    }

    return zones_geojson, summary, zones_xy, labels, lat, lon
