# --- Генерация синтетических данных ---

from __future__ import annotations

from typing import Tuple

import numpy as np


def generate_synthetic_orders(
    n: int = 50_000, random_seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Синтетические координаты заказов в пределах Москвы.
    Смесь гауссовых распределений по «горячим точкам» для реалистичных кластеров.
    """
    np.random.seed(random_seed)

    lat_min, lat_max = 55.55, 55.95
    lon_min, lon_max = 37.30, 37.90

    n_centers = 20

    centers_lat = np.array(
        [
            55.7558, 55.7512, 55.7520, 55.7400, 55.7800,
            55.7200, 55.7900, 55.7000, 55.8500, 55.6500,
            55.8000, 55.7600, 55.7300, 55.6800, 55.8200,
            55.7100, 55.7700, 55.7500, 55.6900, 55.8100,
        ]
    )

    centers_lon = np.array(
        [
            37.6173, 37.6300, 37.6000, 37.6200, 37.6000,
            37.5500, 37.5500, 37.6500, 37.6000, 37.7000,
            37.6500, 37.7000, 37.5000, 37.7500, 37.6500,
            37.5000, 37.7500, 37.5800, 37.7000, 37.6000,
        ]
    )

    # Центр и популярные районы получают больший вес заказов
    weights = np.array(
        [
            0.15, 0.10, 0.08, 0.06, 0.06, 0.05, 0.05, 0.04, 0.04, 0.04,
            0.04, 0.04, 0.04, 0.03, 0.03, 0.03, 0.03, 0.03, 0.02, 0.02,
        ]
    )
    weights = weights / weights.sum()

    stds_lat = np.random.uniform(0.01, 0.03, n_centers)
    stds_lon = np.random.uniform(0.01, 0.03, n_centers)

    lat_list = []
    lon_list = []

    for _ in range(n):
        center_idx = np.random.choice(n_centers, p=weights)
        lat_center = centers_lat[center_idx]
        lon_center = centers_lon[center_idx]
        std_lat = stds_lat[center_idx]
        std_lon = stds_lon[center_idx]

        lat = np.random.normal(lat_center, std_lat)
        lon = np.random.normal(lon_center, std_lon)

        lat = np.clip(lat, lat_min, lat_max)
        lon = np.clip(lon, lon_min, lon_max)

        lat_list.append(lat)
        lon_list.append(lon)

    return np.array(lat_list), np.array(lon_list)
