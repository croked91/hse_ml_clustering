# --- Кластеризация ---

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

try:
    import hdbscan
except ImportError:
    hdbscan = None

try:
    from sklearn.cluster import DBSCAN, KMeans
except ImportError as e:
    raise ImportError(
        "Missing dependency 'scikit-learn'. Install it: pip install scikit-learn"
    ) from e

from .config import ClusteringConfig


@dataclass(frozen=True)
class ClusterResult:
    labels: np.ndarray
    num_clusters: int
    noise_count: int


def _assign_noise_to_nearest_cluster(xy: np.ndarray, labels: np.ndarray) -> np.ndarray:
    labels = labels.astype(int)
    noise_idx = np.where(labels < 0)[0]
    if noise_idx.size == 0:
        return labels

    cluster_ids = np.unique(labels[labels >= 0])
    if cluster_ids.size == 0:
        return labels

    centroids = {}
    for cid in cluster_ids.tolist():
        pts = xy[labels == cid]
        centroids[int(cid)] = pts.mean(axis=0)

    cids = np.array(list(centroids.keys()), dtype=int)
    c = np.stack([centroids[int(cid)] for cid in cids], axis=0)

    n = xy[noise_idx]
    d2 = ((n[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argmin(d2, axis=1)
    labels[noise_idx] = cids[nearest]
    return labels


def cluster_points_xy(xy: np.ndarray, cfg: ClusteringConfig) -> ClusterResult:
    method = cfg.method

    if method == "hdbscan":
        if hdbscan is None:
            raise ImportError(
                "Missing dependency 'hdbscan'. Install it: pip install hdbscan"
            )

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=int(cfg.hdbscan.min_cluster_size),
            min_samples=int(cfg.hdbscan.min_samples),
        )
        labels = clusterer.fit_predict(xy)

    elif method == "dbscan":
        clusterer = DBSCAN(
            eps=float(cfg.dbscan.eps_meters),
            min_samples=int(cfg.dbscan.min_samples),
        )
        labels = clusterer.fit_predict(xy)

    elif method == "kmeans":
        clusterer = KMeans(
            n_clusters=int(cfg.kmeans.k),
            n_init=int(cfg.kmeans.n_init),  # type: ignore[arg-type]
            max_iter=int(cfg.kmeans.max_iter),
            random_state=int(cfg.random_seed),
        )
        labels = clusterer.fit_predict(xy)

    else:
        raise ValueError(f"Unknown clustering method: {method}")

    labels = labels.astype(int)
    noise_count = int(np.sum(labels < 0))

    if noise_count > 0 and cfg.noise_policy == "assign_to_nearest":
        labels = _assign_noise_to_nearest_cluster(xy, labels)
        noise_count = int(np.sum(labels < 0))

    uniq = np.unique(labels[labels >= 0])
    num_clusters = int(uniq.size)

    return ClusterResult(
        labels=labels, num_clusters=num_clusters, noise_count=noise_count
    )


def cluster_id_counts(labels: np.ndarray) -> Dict[int, int]:
    labels = labels.astype(int)
    out: Dict[int, int] = {}
    for cid in np.unique(labels[labels >= 0]).tolist():
        cid = int(cid)
        out[cid] = int(np.sum(labels == cid))
    return out
