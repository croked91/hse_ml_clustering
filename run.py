#!/usr/bin/env python3
"""
Standalone clustering sandbox — генерация синтетических данных, кластеризация и визуализация на карте.

Использование:
    python run.py

Результат: map.html — интерактивная карта с зонами и точками заказов.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Импорт без точки — чтобы работали и python run.py, и python -m run из этой папки
from src.config import (
    CLUSTERING_METHOD,
    HDBSCAN_MIN_CLUSTER_SIZE,
    HDBSCAN_MIN_SAMPLES,
    NUM_POINTS,
    OUTER_BUFFER_M,
    POINT_BUFFER_M,
    SIMPLIFY_M,
    SMOOTH_M,
    USE_SYNTHETIC,
    ZONES_METHOD,
    AppConfig,
)
from src.clustering import cluster_id_counts
from src.data import generate_synthetic_orders
from src.map_render import create_folium_map
from src.pipeline import run_pipeline_from_points


def main():
    print("=" * 80)
    print("Standalone Clustering Sandbox")
    print("=" * 80)

    if USE_SYNTHETIC:
        print(f"\n[1/5] Генерация {NUM_POINTS} синтетических точек...")
        lat, lon = generate_synthetic_orders(n=NUM_POINTS)
        print(f"✓ Сгенерировано {len(lat)} точек")
    else:
        print("\n[1/5] Загрузка данных из orders.csv...")
        csv_path = Path(__file__).parent / "orders.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Файл {csv_path} не найден. Установите USE_SYNTHETIC=True или создайте orders.csv"
            )

        df = pd.read_csv(csv_path)
        if "lat" not in df.columns or "lon" not in df.columns:
            raise ValueError("CSV должен содержать колонки 'lat' и 'lon'")

        lat = np.asarray(df["lat"], dtype=float)
        lon = np.asarray(df["lon"], dtype=float)
        print(f"✓ Загружено {len(lat)} точек")

    print("\n[2/5] Настройка конфигурации...")
    cfg = AppConfig()
    cfg.clustering.method = CLUSTERING_METHOD
    cfg.clustering.hdbscan.min_cluster_size = HDBSCAN_MIN_CLUSTER_SIZE
    cfg.clustering.hdbscan.min_samples = HDBSCAN_MIN_SAMPLES
    cfg.zones.method = ZONES_METHOD
    cfg.zones.point_buffer_m = POINT_BUFFER_M
    cfg.zones.smooth_m = SMOOTH_M
    cfg.zones.outer_buffer_m = OUTER_BUFFER_M
    cfg.zones.simplify_m = SIMPLIFY_M
    print(f"✓ Метод кластеризации: {cfg.clustering.method}")
    print(f"✓ Метод зон: {cfg.zones.method}")

    print("\n[3/5] Запуск пайплайна кластеризации...")
    zones_geojson, summary, zones_xy, labels, lat_out, lon_out = (
        run_pipeline_from_points(cfg, lat=lat, lon=lon)
    )

    cluster_counts = cluster_id_counts(labels)
    print(f"✓ Найдено кластеров: {summary['clusters']['num_clusters']}")
    print(f"✓ Точки шума: {summary['clusters']['noise_count']}")
    print(f"✓ Построено зон: {len(zones_xy.polygons_by_cluster)}")

    print("\n[4/5] Генерация интерактивной карты...")
    output_path = Path(__file__).parent / "map.html"
    create_folium_map(
        zones_geojson=zones_geojson,
        lat=lat_out,
        lon=lon_out,
        labels=labels,
        cluster_counts=cluster_counts,
        output_path=str(output_path),
    )

    print("\n[5/5] Готово!")
    print("=" * 80)
    print("Откройте map.html в браузере для просмотра результатов.")


if __name__ == "__main__":
    main()
