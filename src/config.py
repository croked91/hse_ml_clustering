# --- Конфигурация ---

USE_SYNTHETIC = True  # False — загрузка из orders.csv
NUM_POINTS = 50_000

CLUSTERING_METHOD = "hdbscan"
HDBSCAN_MIN_CLUSTER_SIZE = 40
HDBSCAN_MIN_SAMPLES = 5

ZONES_METHOD = "buffered_union"
POINT_BUFFER_M = 120.0
SMOOTH_M = 80.0
OUTER_BUFFER_M = 250.0
SIMPLIFY_M = 40.0

MAX_POINTS_ON_MAP = 5000
SHOW_POINTS = True


# --- Конфигурационные классы ---


class GeoConfig:
    projection: str = "EPSG:3857"


class HDBSCANConfig:
    min_cluster_size: int = 200
    min_samples: int = 30


class DBSCANConfig:
    eps_meters: float = 600.0
    min_samples: int = 20


class KMeansConfig:
    k: int = 30
    n_init: int = 10
    max_iter: int = 300


class ClusteringConfig:
    method: str = "hdbscan"
    noise_policy: str = "assign_to_nearest"
    random_seed: int = 42
    hdbscan: HDBSCANConfig = HDBSCANConfig()
    dbscan: DBSCANConfig = DBSCANConfig()
    kmeans: KMeansConfig = KMeansConfig()


class ZonesConfig:
    method: str = "buffered_union"
    point_buffer_m: float = 180.0
    hull_buffer_m: float = 400.0
    smooth_m: float = 120.0
    outer_buffer_m: float = 400.0
    simplify_m: float = 60.0
    min_part_area_m2: float = 200_000.0
    min_hole_area_m2: float = 50_000.0
    keep_largest_component: bool = False
    resolve_overlaps: bool = True


class AppConfig:
    geo: GeoConfig = GeoConfig()
    clustering: ClusteringConfig = ClusteringConfig()
    zones: ZonesConfig = ZonesConfig()
