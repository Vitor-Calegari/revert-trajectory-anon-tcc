from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import Transformer

from comum import config

LOTE_PROJECAO = 2_000_000


def projetado(origem: Path, nome: str) -> Path:
    destino = config.CACHE_DIR / "projetado" / f"{nome}.parquet"
    if destino.exists() and destino.stat().st_mtime >= origem.stat().st_mtime:
        return destino
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporario = destino.with_suffix(".tmp")
    transformador = Transformer.from_crs(config.INPUT_CRS, config.METRIC_CRS, always_xy=True)
    arquivo = pq.ParquetFile(origem)
    writer = None
    try:
        for lote in arquivo.iter_batches(batch_size=LOTE_PROJECAO, columns=["user", "time", "lon", "lat"]):
            x, y = transformador.transform(lote.column("lon").to_numpy(), lote.column("lat").to_numpy())
            tabela = pa.table({
                "user": lote.column("user"), "time": lote.column("time"),
                "x": pa.array(np.asarray(x, dtype=np.float64)), "y": pa.array(np.asarray(y, dtype=np.float64)),
            })
            if writer is None:
                writer = pq.ParquetWriter(temporario, tabela.schema, compression="zstd")
            writer.write_table(tabela)
    finally:
        if writer is not None:
            writer.close()
    os.replace(temporario, destino)
    return destino


def bruto_projetado() -> Path:
    return projetado(config.RAW_TRAJECTORIES_PATH, "raw")
