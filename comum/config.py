import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DADOS_ROOT = PROJECT_ROOT / "dados"
DATASETS_ROOT = DADOS_ROOT / "brutos"
ANON_DATASETS_ROOT = DADOS_ROOT / "anonimizados"
GABARITO_ROOT = DADOS_ROOT / "gabarito"
CACHE_ROOT = DADOS_ROOT / "cache"
DOWNLOADS_ROOT = DADOS_ROOT / "downloads"
RESULTS_ROOT = PROJECT_ROOT / "resultados"

TRAJECTGUARD_VENDOR_DIR = PROJECT_ROOT / "vendor" / "TrajectGuard"

# conhecimentos_m_risco: valores de m (paradas conhecidas) do LocationRisk calculados no TCC
DATASETS: dict[str, dict] = {
    "sumo": {
        "raw_trajectories": "raw_trajectories_sumo.parquet",
        "trip": "traj_id",
        "metric_crs": "EPSG:32632",
        "conhecimentos_m_risco": [1, 2],
    },
    "nyc_matbuilder": {
        "raw_trajectories": "raw_trajectories_nyc_matbuilder.parquet",
        "trip": "traj_id",
        "metric_crs": "EPSG:32618",
        "conhecimentos_m_risco": [1, 2],
    },
    "foursquare_nyc": {
        "raw_trajectories": "checkins_nyc.parquet",
        "trip": None,
        "metric_crs": "EPSG:32618",
        "conhecimentos_m_risco": [1, 2],
    },
    "porto_taxi": {
        "raw_trajectories": "raw_trajectories_porto_taxi.parquet",
        "trip": "traj_id",
        "metric_crs": "EPSG:32629",
        "conhecimentos_m_risco": [1],
    },
}
DEFAULT_DATASET = "porto_taxi"
GRID_SIZES_M = [50, 100, 200, 500, 1000]

INPUT_CRS = "EPSG:4326"
METRIC_CRS: str | None = None

GRID_ORIGIN_X_M = 0.0
GRID_ORIGIN_Y_M = 0.0

SEMENTE = 20260827


def grid_sizes(dataset: str | None = None) -> list[int]:
    return list(GRID_SIZES_M)


def offset_variant(grid_size_m: int) -> str:
    return f"grade_{int(grid_size_m):05d}m_deslocada"


def offset_variants(dataset: str | None = None) -> list[str]:
    return [offset_variant(s) for s in grid_sizes(dataset)]


def grid_size_of(variant: str) -> int:
    return int(variant.split("_")[1].rstrip("m"))


def ensure_trajectguard_on_path() -> None:
    if not TRAJECTGUARD_VENDOR_DIR.exists():
        raise FileNotFoundError(
            f"{TRAJECTGUARD_VENDOR_DIR} nao existe -- rode "
            "`python -m vendor.fetch_trajectguard` primeiro."
        )
    path_str = str(TRAJECTGUARD_VENDOR_DIR)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


CURRENT_DATASET: str | None = None
RAW_TRAJECTORIES_PATH: Path | None = None
OUTPUT_ANON_DIR: Path | None = None
OUTPUT_ANON_PERUSER_DIR: Path | None = None
PSEUDONIMOS_PATH: Path | None = None
TRUE_OFFSET_PATH: Path | None = None
TRUE_OFFSET_PERUSER_PATH: Path | None = None
REPORT_DIR: Path | None = None
CACHE_DIR: Path | None = None


def select_dataset(name: str) -> None:
    global CURRENT_DATASET, RAW_TRAJECTORIES_PATH, METRIC_CRS, OUTPUT_ANON_DIR, OUTPUT_ANON_PERUSER_DIR
    global PSEUDONIMOS_PATH, TRUE_OFFSET_PATH, TRUE_OFFSET_PERUSER_PATH, REPORT_DIR, CACHE_DIR

    if name not in DATASETS:
        raise ValueError(f"dataset desconhecido: {name!r}. Opcoes: {sorted(DATASETS)}")
    spec = DATASETS[name]

    CURRENT_DATASET = name
    METRIC_CRS = spec["metric_crs"]
    RAW_TRAJECTORIES_PATH = DATASETS_ROOT / name / spec["raw_trajectories"]

    OUTPUT_ANON_DIR = ANON_DATASETS_ROOT / name / "global"
    OUTPUT_ANON_PERUSER_DIR = ANON_DATASETS_ROOT / name / "por_usuario"
    PSEUDONIMOS_PATH = GABARITO_ROOT / name / "pseudonimos.parquet"
    TRUE_OFFSET_PATH = GABARITO_ROOT / name / "deslocamentos_global.parquet"
    TRUE_OFFSET_PERUSER_PATH = GABARITO_ROOT / name / "deslocamentos_por_usuario.parquet"

    REPORT_DIR = RESULTS_ROOT / name
    CACHE_DIR = CACHE_ROOT / name

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
