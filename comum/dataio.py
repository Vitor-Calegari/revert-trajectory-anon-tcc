from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from comum import config

_connection: duckdb.DuckDBPyConnection | None = None

DUCKDB_MEMORY_LIMIT = "14GB"


def connect() -> duckdb.DuckDBPyConnection:
    global _connection
    if _connection is None:
        _connection = duckdb.connect()
        _connection.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}'")
        _connection.execute("SET enable_progress_bar=false")
        temp_dir = config.CACHE_DIR / "duckdb_tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        _connection.execute(f"SET temp_directory='{temp_dir}'")
    return _connection


def variant_path(name: str, peruser: bool = False) -> Path:
    root = config.OUTPUT_ANON_PERUSER_DIR if peruser else config.OUTPUT_ANON_DIR
    path = root / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"variante nao encontrada: {path} -- rode `python -m pipeline.anonimizar` primeiro")
    return path


_all_true_users_cache: dict[str, list] = {}


def all_true_users() -> list:
    dataset = config.CURRENT_DATASET
    if dataset not in _all_true_users_cache:
        df = connect().execute(
            f"SELECT DISTINCT user FROM read_parquet('{config.RAW_TRAJECTORIES_PATH}')"
        ).df()
        _all_true_users_cache[dataset] = sorted(df["user"].tolist())
    return _all_true_users_cache[dataset]


def pseudonimos(users: list) -> pd.Series:
    """Pseudônimo publicado de cada usuário original (gabarito usado só para avaliar o ataque por usuário)."""
    mapa = pd.read_parquet(config.PSEUDONIMOS_PATH).set_index("user")["pseudonimo"]
    return mapa[mapa.index.isin(users)]


def add_dataset_arg(parser) -> None:
    parser.add_argument(
        "--dataset", choices=sorted(config.DATASETS), default=config.DEFAULT_DATASET,
        help=f"dataset (padrao: {config.DEFAULT_DATASET}).",
    )
