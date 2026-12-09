"""Números da seção de reversão do deslocamento.

1. Erro de recuperação do deslocamento global, em metros, por dataset e grade.
2. Acerto do ataque por usuário no NYC MAT-Builder (grade de 50 m, usuários com 50 a 99 células) dentro e fora da
   região central de Manhattan, onde as ruas formam uma grade retangular.
"""
from __future__ import annotations

import pandas as pd

from comum import config, dataio
from pipeline import ataque_global as ag
from pipeline import ataque_por_usuario as apu

SAIDA_GLOBAL = config.RESULTS_ROOT / "reversao_global.csv"
SAIDA_MANHATTAN = config.RESULTS_ROOT / "reversao_manhattan.csv"
# (lat mín, lat máx, lon mín, lon máx); um usuário é da região se a mediana das suas coordenadas cai nela
REGIAO_CENTRAL = (40.745, 40.800, -73.995, -73.955)
FAIXA_CELULAS = (50, 100)
GRADE_MANHATTAN_M = 50


def erro_global() -> pd.DataFrame:
    partes = [pd.read_parquet(config.RESULTS_ROOT / d / ag.RESULTS_FILENAME) for d in config.DATASETS]
    df = pd.concat(partes, ignore_index=True)
    tabela = df.pivot(index="dataset", columns="grid_m", values="erro_m").reindex(list(config.DATASETS))
    tabela.to_csv(SAIDA_GLOBAL)
    return tabela


def acerto_manhattan() -> pd.DataFrame:
    config.select_dataset("nyc_matbuilder")
    posicao = dataio.connect().execute(f"""
        SELECT "user", median(lat) AS lat, median(lon) AS lon
        FROM read_parquet('{config.RAW_TRAJECTORIES_PATH}') GROUP BY "user"
    """).df()
    df = apu.load_results()
    df = df[df["grid_m"] == GRADE_MANHATTAN_M][["user", "n_celulas", "correct_janela"]]
    df = df.astype({"user": str}).merge(posicao.astype({"user": str}), on="user")
    lat0, lat1, lon0, lon1 = REGIAO_CENTRAL
    df["regiao_central"] = df["lat"].between(lat0, lat1) & df["lon"].between(lon0, lon1)
    df = df[df["n_celulas"].between(FAIXA_CELULAS[0], FAIXA_CELULAS[1] - 1)]
    tabela = df.groupby("regiao_central").agg(usuarios=("user", "size"), acerto=("correct_janela", "mean"))
    tabela.to_csv(SAIDA_MANHATTAN)
    return tabela


if __name__ == "__main__":
    print(erro_global().round(1).to_string())
    print(acerto_manhattan().round(3).to_string())
