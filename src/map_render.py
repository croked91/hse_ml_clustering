# --- Генерация folium-карты ---

from __future__ import annotations

import colorsys
from typing import Any, Dict

import numpy as np

try:
    import folium  # type: ignore[import-untyped]
except ImportError as e:
    raise ImportError(
        "Missing dependency 'folium'. Install it: pip install folium"
    ) from e

from .config import MAX_POINTS_ON_MAP, SHOW_POINTS


def generate_colors(n: int) -> list[str]:
    colors = []
    for i in range(n):
        hue = i / n
        saturation = 0.7 + (i % 3) * 0.1
        value = 0.8 + (i % 2) * 0.15
        rgb = colorsys.hsv_to_rgb(hue, saturation, value)
        hex_color = f"#{int(rgb[0]*255):02x}{int(rgb[1]*255):02x}{int(rgb[2]*255):02x}"
        colors.append(hex_color)
    return colors


def create_folium_map(
    zones_geojson: Dict[str, Any],
    lat: np.ndarray,
    lon: np.ndarray,
    labels: np.ndarray,
    cluster_counts: Dict[int, int],
    output_path: str = "map.html",
) -> None:
    center_lat = float(np.mean(lat))
    center_lon = float(np.mean(lon))

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=11,
        tiles="OpenStreetMap",
    )

    unique_clusters = sorted(cluster_counts.keys())
    colors = generate_colors(len(unique_clusters))
    cluster_colors = {
        cid: colors[i % len(colors)] for i, cid in enumerate(unique_clusters)
    }

    zones_group = folium.FeatureGroup(name="Zones")

    for feature in zones_geojson["features"]:
        cluster_id = feature["properties"]["cluster_id"]
        orders_count = feature["properties"]["orders_count"]
        color = cluster_colors.get(cluster_id, "#808080")

        folium.GeoJson(
            feature,
            style_function=lambda f, c=color: {
                "fillColor": c,
                "color": c,
                "weight": 2,
                "fillOpacity": 0.6,
            },
            tooltip=folium.Tooltip(
                f"Cluster ID: {cluster_id}<br>Orders: {orders_count}",
                sticky=True,
            ),
        ).add_to(zones_group)

    zones_group.add_to(m)

    if SHOW_POINTS:
        points_group = folium.FeatureGroup(name="Orders (points)")

        # Лимит числа точек — иначе рендер карты тормозит
        n_points = min(len(lat), MAX_POINTS_ON_MAP)
        if n_points < len(lat):
            indices = np.random.choice(len(lat), n_points, replace=False)
        else:
            indices = np.arange(len(lat))

        for idx in indices:
            point_lat = float(lat[idx])
            point_lon = float(lon[idx])
            cluster_id = int(labels[idx])

            if cluster_id >= 0:
                color = cluster_colors.get(cluster_id, "#808080")
            else:
                color = "#000000"  # Точки шума (HDBSCAN) рисуем чёрным

            folium.CircleMarker(
                location=[point_lat, point_lon],
                radius=2,
                popup=f"Cluster: {cluster_id}",
                color=color,
                fillColor=color,
                fillOpacity=0.85,
                weight=1,
            ).add_to(points_group)

        points_group.add_to(m)

    folium.LayerControl(collapsed=False, position="topright").add_to(m)

    m.save(output_path)
    print(f"Карта сохранена: {output_path}")
