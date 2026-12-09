"""Características espaço-temporais dos datasets (tabelas da seção de datasets e discussão por dataset)."""
from __future__ import annotations

import duckdb
import pandas as pd

from comum import config
from comum.projecao import bruto_projetado
from pipeline import paradas

GRADE_FINA_M = 50
GRADE_AREA_M = 1000
JANELA_TEMPORAL_S = 3600
SAIDA = config.RESULTS_ROOT / "caracterizacao_datasets.csv"
SAIDA_CELULAS = config.RESULTS_ROOT / "usuarios_por_celula.csv"


def _conexao() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET memory_limit='14GB'")
    con.execute("SET enable_progress_bar=false")
    con.execute("SET TimeZone='UTC'")
    return con


def _celula(eixo: str, tamanho: int) -> str:
    return f"CAST(floor({eixo} / {tamanho}) AS BIGINT)"


def medir(con: duckdb.DuckDBPyConnection, dataset: str) -> dict:
    config.select_dataset(dataset)
    bruto, proj = config.RAW_TRAJECTORIES_PATH, bruto_projetado()
    con.execute(f"""CREATE OR REPLACE TEMP VIEW p AS
        SELECT CAST("user" AS VARCHAR) AS uid, time, x, y FROM read_parquet('{proj}')""")
    linha = {"dataset": dataset}

    usuarios, pontos, inicio, fim = con.execute(
        "SELECT count(DISTINCT uid), count(*), min(time), max(time) FROM p").fetchone()
    linha.update(usuarios=usuarios, pontos=pontos, inicio=inicio.date(), fim=fim.date(),
                 duracao_dias=(fim - inicio).total_seconds() / 86400)

    linha["intervalo_mediano_s"] = con.execute("""
        SELECT median(d) FROM (
            SELECT date_diff('millisecond', lag(time) OVER (PARTITION BY uid ORDER BY time), time) / 1000.0 AS d FROM p
        ) WHERE d IS NOT NULL""").fetchone()[0]

    area_km2 = con.execute(f"""SELECT count(*) FROM (SELECT DISTINCT {_celula('x', GRADE_AREA_M)},
        {_celula('y', GRADE_AREA_M)} FROM p)""").fetchone()[0] * (GRADE_AREA_M / 1000) ** 2
    linha.update(area_km2=area_km2, pontos_por_km2=pontos / area_km2, usuarios_por_km2=usuarios / area_km2)

    for g in (GRADE_FINA_M, GRADE_AREA_M):
        linha[f"celulas_por_usuario_{g}m"] = con.execute(f"""SELECT median(n) FROM (
            SELECT uid, count(DISTINCT ({_celula('x', g)}, {_celula('y', g)})) AS n FROM p GROUP BY uid)""").fetchone()[0]

    g = GRADE_FINA_M
    linha["celulas_compartilhadas_50m"] = con.execute(f"""SELECT avg(CASE WHEN n > 1 THEN 1.0 ELSE 0.0 END) FROM (
        SELECT {_celula('x', g)} AS ix, {_celula('y', g)} AS iy, count(DISTINCT uid) AS n FROM p GROUP BY ix, iy)""").fetchone()[0]
    linha["celulas_hora_compartilhadas_50m"] = con.execute(f"""SELECT avg(CASE WHEN n > 1 THEN 1.0 ELSE 0.0 END) FROM (
        SELECT {_celula('x', g)} AS ix, {_celula('y', g)} AS iy,
               CAST(floor(epoch(time) / {JANELA_TEMPORAL_S}) AS BIGINT) AS t, count(DISTINCT uid) AS n
        FROM p GROUP BY ix, iy, t)""").fetchone()[0]

    linha["pontos_coordenada_compartilhada"] = con.execute(f"""
        WITH c AS (SELECT lon, lat, count(DISTINCT "user") AS n FROM read_parquet('{bruto}') GROUP BY lon, lat)
        SELECT sum(CASE WHEN c.n > 1 THEN 1 ELSE 0 END) * 1.0 / count(*)
        FROM read_parquet('{bruto}') r JOIN c USING (lon, lat)""").fetchone()[0]

    viagem = config.DATASETS[dataset]["trip"]
    if viagem:
        por_usuario, duracao = con.execute(f"""
            WITH v AS (SELECT "user" AS uid, {viagem} AS viagem, min(time) AS t0, max(time) AS t1
                       FROM read_parquet('{bruto}') GROUP BY uid, viagem)
            SELECT (SELECT avg(n) FROM (SELECT uid, count(*) AS n FROM v GROUP BY uid)),
                   median(date_diff('second', t0, t1)) / 60.0 FROM v""").fetchone()
        linha.update(trajetorias_por_usuario=por_usuario, duracao_trajetoria_min=duracao)
    else:
        linha.update(trajetorias_por_usuario=None, duracao_trajetoria_min=None)
    return linha


def usuarios_por_celula(con: duckdb.DuckDBPyConnection, dataset: str) -> list[dict]:
    # Paradas na grade, as mesmas usadas nos resultados de risco
    linhas = []
    for g in config.grid_sizes():
        arquivo = paradas.arquivo(dataset, g)
        usuarios, media, exclusivas, paradas_media, por_dia = con.execute(f"""
            WITH s AS (SELECT * FROM read_parquet('{arquivo}')),
                 c AS (SELECT ix, iy, count(DISTINCT uid) AS n FROM s GROUP BY ix, iy)
            SELECT (SELECT count(DISTINCT uid) FROM s), avg(n), avg(CASE WHEN n = 1 THEN 1.0 ELSE 0.0 END),
                   (SELECT avg(k) FROM (SELECT uid, count(*) AS k FROM s GROUP BY uid)),
                   (SELECT median(k) FROM (SELECT CAST(time AS DATE) AS dia, count(DISTINCT uid) AS k FROM s GROUP BY dia))
            FROM c""").fetchone()
        linhas.append({"dataset": dataset, "grade_m": g, "usuarios_com_paradas": usuarios,
                       "usuarios_por_celula_media": media, "celulas_exclusivas": exclusivas,
                       "paradas_media_por_usuario": paradas_media, "usuarios_por_dia_mediana": por_dia})
    return linhas


def main() -> None:
    con = _conexao()
    gerais, celulas = [], []
    for dataset in config.DATASETS:
        gerais.append(medir(con, dataset))
        celulas += usuarios_por_celula(con, dataset)
        print(gerais[-1], flush=True)
    pd.DataFrame(gerais).to_csv(SAIDA, index=False)
    pd.DataFrame(celulas).to_csv(SAIDA_CELULAS, index=False)
    print(f"-> {SAIDA}\n-> {SAIDA_CELULAS}")


if __name__ == "__main__":
    main()
