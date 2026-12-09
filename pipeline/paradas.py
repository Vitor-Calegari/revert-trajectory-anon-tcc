"""Paradas na grade: pontos consecutivos de um usuário na mesma célula viram uma visita, que só é parada se o
tempo até a chegada à próxima célula for de pelo menos 30 s."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from pipeline.anonimizar import sql_celula, sql_centro
from comum import config, dataio
from comum.projecao import bruto_projetado

PERMANENCIA_MINIMA_S = 30.0


def arquivo(dataset: str, grade_m: int) -> Path:
    return config.CACHE_ROOT / dataset / "paradas" / f"paradas_g{grade_m}.parquet"


def _sql_pontos(grade_m: int) -> str:
    return f"""
        SELECT CAST("user" AS VARCHAR) AS uid, time,
               {sql_centro("x", "x", grade_m)} AS x, {sql_centro("y", "y", grade_m)} AS y,
               {sql_celula("x", "x", grade_m)} AS ix, {sql_celula("y", "y", grade_m)} AS iy
        FROM read_parquet('{bruto_projetado()}')
    """


def _sql_paradas(fonte: str) -> str:
    min_us = int(PERMANENCIA_MINIMA_S * 1_000_000)
    return f"""
        WITH p AS ({fonte}),
        fim AS (SELECT uid, max(time) AS t_fim FROM p GROUP BY uid),
        o AS (
            SELECT *, lag(ix) OVER w AS pix, lag(iy) OVER w AS piy
            FROM p WINDOW w AS (PARTITION BY uid ORDER BY time, ix, iy)
        ),
        d AS (SELECT uid, time, ix, iy, x, y FROM o WHERE pix IS NULL OR pix <> ix OR piy <> iy),
        e AS (SELECT *, lead(time) OVER (PARTITION BY uid ORDER BY time, ix, iy) AS prox FROM d),
        s AS (
            SELECT e.uid, e.time, e.ix, e.iy, e.x, e.y
            FROM e JOIN fim USING (uid)
            WHERE date_diff('microsecond', e.time, coalesce(e.prox, fim.t_fim)) >= {min_us}
        )
        SELECT uid, time, ix, iy, x, y FROM s ORDER BY uid, time
    """


def gravar(grade_m: int, force: bool = False) -> Path:
    destino = arquivo(config.CURRENT_DATASET, grade_m)
    if destino.exists() and not force:
        return destino
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporario = destino.with_suffix(".tmp")
    dataio.connect().execute(f"COPY ({_sql_paradas(_sql_pontos(grade_m))}) TO '{temporario}' "
                             "(FORMAT PARQUET, COMPRESSION ZSTD)")
    os.replace(temporario, destino)
    return destino


def ler(dataset: str, grade_m: int, colunas: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_parquet(arquivo(dataset, grade_m), columns=colunas or ["uid", "time", "ix", "iy"])
    return df.assign(uid=df["uid"].astype(str))
