"""Técnica de anonimização avaliada, conforme descrita no TCC.

1. Discretização: cada coordenada, projetada no CRS métrico do dataset, é levada ao centro da sua célula numa
   grade de origem fixa e tamanho g.
2. Deslocamento: as coordenadas discretizadas são subtraídas do primeiro ponto (em ordem de tempo) do resultado
   da consulta. No deslocamento global, a consulta é o dataset inteiro; no por usuário, cada usuário é uma consulta.
3. Pseudonimização: o identificador do usuário é trocado por um índice incremental, na ordem em que cada usuário
   aparece pela primeira vez.

Saídas, por grade:
- dados/anonimizados/<ds>/global/grade_<g>m_deslocada.parquet e .../por_usuario/... (user, time, x_m, y_m);
- dados/gabarito/<ds>/: pseudônimos e deslocamentos verdadeiros, usados só para avaliar os ataques.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from comum import config, dataio
from comum.projecao import bruto_projetado


def sql_celula(expr: str, eixo: str, grade_m: float) -> str:
    origem = config.GRID_ORIGIN_X_M if eixo == "x" else config.GRID_ORIGIN_Y_M
    return f"CAST(floor(({expr} - {origem}) / {float(grade_m)}) AS BIGINT)"


def sql_centro(expr: str, eixo: str, grade_m: float) -> str:
    origem = config.GRID_ORIGIN_X_M if eixo == "x" else config.GRID_ORIGIN_Y_M
    return f"({sql_celula(expr, eixo, grade_m)} * {float(grade_m)} + {origem} + {float(grade_m) / 2})"


def _gravar(con, sql: str, destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporario = destino.with_suffix(".tmp")
    con.execute(f"COPY ({sql}) TO '{temporario}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    os.replace(temporario, destino)


def primeiros_pontos(con) -> pd.DataFrame:
    """Primeiro ponto de cada usuário e o seu pseudônimo, na ordem da primeira aparição."""
    return con.execute(f"""
        WITH p AS (
            SELECT "user", time, x, y FROM read_parquet('{bruto_projetado()}')
            QUALIFY row_number() OVER (PARTITION BY "user" ORDER BY time, x, y) = 1
        )
        SELECT "user", time, x, y, row_number() OVER (ORDER BY time, "user") - 1 AS pseudonimo FROM p
    """).df()


def anonimizar(force: bool = False) -> None:
    con = dataio.connect()
    finais = [config.PSEUDONIMOS_PATH, config.TRUE_OFFSET_PATH, config.TRUE_OFFSET_PERUSER_PATH]
    variantes = [(config.OUTPUT_ANON_DIR / f"{v}.parquet", config.OUTPUT_ANON_PERUSER_DIR / f"{v}.parquet")
                 for v in config.offset_variants()]
    if not force and all(p.exists() for p in finais) and all(p.exists() for par in variantes for p in par):
        print(f"[{config.CURRENT_DATASET}] dados anonimizados ja presentes -- pulando. Use --force para refazer.")
        return

    primeiros = primeiros_pontos(con)
    config.PSEUDONIMOS_PATH.parent.mkdir(parents=True, exist_ok=True)
    primeiros[["user", "pseudonimo"]].to_parquet(config.PSEUDONIMOS_PATH, index=False)
    con.register("primeiros", primeiros)

    globais, por_usuario = [], []
    for g, (destino_global, destino_usuario) in zip(config.grid_sizes(), variantes):
        variante = config.offset_variant(g)
        # O deslocamento de cada consulta é o seu primeiro ponto, já discretizado
        deslocamentos = con.execute(f"""
            SELECT '{variante}' AS variant, "user", pseudonimo, {sql_centro("x", "x", g)} AS true_dx,
                   {sql_centro("y", "y", g)} AS true_dy
            FROM primeiros ORDER BY pseudonimo""").df()
        dx, dy = float(deslocamentos["true_dx"].iloc[0]), float(deslocamentos["true_dy"].iloc[0])
        globais.append({"variant": variante, "true_dx": dx, "true_dy": dy})
        por_usuario.append(deslocamentos[["variant", "user", "true_dx", "true_dy"]])
        con.register("deslocamentos", deslocamentos)

        cx, cy = sql_centro("p.x", "x", g), sql_centro("p.y", "y", g)
        fonte = f"read_parquet('{bruto_projetado()}') p JOIN deslocamentos d USING (\"user\")"
        _gravar(con, f"""SELECT d.pseudonimo AS "user", p.time, {cx} - {dx} AS x_m, {cy} - {dy} AS y_m
                         FROM {fonte}""", destino_global)
        _gravar(con, f"""SELECT d.pseudonimo AS "user", p.time, {cx} - d.true_dx AS x_m, {cy} - d.true_dy AS y_m
                         FROM {fonte}""", destino_usuario)
        con.unregister("deslocamentos")
        print(f"[{config.CURRENT_DATASET}] grade {g} m anonimizada", flush=True)
    con.unregister("primeiros")

    pd.DataFrame(globais).to_parquet(config.TRUE_OFFSET_PATH, index=False)
    pd.concat(por_usuario, ignore_index=True).to_parquet(config.TRUE_OFFSET_PERUSER_PATH, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    dataio.add_dataset_arg(parser)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config.select_dataset(args.dataset)
    anonimizar(args.force)
