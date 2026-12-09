"""Experimentos controlados da análise por dataset.

1. Número de usuários: subamostra os usuários do NYC MAT-Builder e recalcula a unicidade (m = 1) e o número médio
   de usuários nas células com paradas.
2. Período de observação: restringe o Porto Taxi ao primeiro dia, semana e mês de dados e recalcula, na grade de
   50 m, os táxis com paradas, as paradas e as células por táxi e a unicidade (m = 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.anonimizar import sql_celula
from comum import config, dataio
from comum.projecao import bruto_projetado
from pipeline import paradas, risco

TAMANHOS_AMOSTRA = (32, 100, 1_000, 10_000)
REPETICOES = 20
GRADES_USUARIOS = (50, 1000)
PERIODOS_DIAS = {"1 dia": 1, "1 semana": 7, "1 mês": 30, "1 ano": None}
GRADE_PERIODO = 50
SAIDA_USUARIOS = config.RESULTS_ROOT / "experimento_usuarios.csv"
SAIDA_PERIODO = config.RESULTS_ROOT / "experimento_periodo.csv"


def unicidade(df: pd.DataFrame) -> float:
    return risco.unicidade(risco.location_risk_worker(df[["uid", "ix", "iy"]], 1, ["ix", "iy"], "unicidade")["risk"])


def usuarios_por_celula(df: pd.DataFrame) -> float:
    return float(df.groupby(["ix", "iy"])["uid"].nunique().mean())


def experimento_usuarios(dataset: str = "nyc_matbuilder") -> pd.DataFrame:
    executor = risco.get_executor()
    futuros = []
    for grade in GRADES_USUARIOS:
        df = paradas.ler(dataset, grade, ["uid", "ix", "iy"])
        usuarios = df["uid"].unique()
        rng = np.random.default_rng(config.SEMENTE)
        for n in (*TAMANHOS_AMOSTRA, len(usuarios)):
            repeticoes = 1 if n >= len(usuarios) else REPETICOES
            amostras = [df[df["uid"].isin(rng.choice(usuarios, n, replace=False))] for _ in range(repeticoes)]
            futuros.append((grade, n, repeticoes, [executor.submit(unicidade, amostra) for amostra in amostras],
                            [usuarios_por_celula(amostra) for amostra in amostras]))
    linhas = []
    for grade, n, repeticoes, pendentes, por_celula in futuros:
        valores = [futuro.result() for futuro in pendentes]
        linhas.append({"dataset": dataset, "grade_m": grade, "usuarios": n, "repeticoes": repeticoes,
                       "unicidade_media": float(np.mean(valores)), "unicidade_desvio": float(np.std(valores)),
                       "usuarios_por_celula_media": float(np.mean(por_celula))})
        print(linhas[-1], flush=True)
    resultado = pd.DataFrame(linhas)
    resultado.to_csv(SAIDA_USUARIOS, index=False)
    return resultado


def _celulas_por_usuario(ate: pd.Timestamp | None) -> float:
    filtro = f"WHERE time < TIMESTAMPTZ '{ate.isoformat()}'" if ate is not None else ""
    return float(dataio.connect().execute(f"""
        SELECT median(n) FROM (
            SELECT "user", count(DISTINCT ({sql_celula('x', 'x', GRADE_PERIODO)}, {sql_celula('y', 'y', GRADE_PERIODO)})) AS n
            FROM read_parquet('{bruto_projetado()}') {filtro} GROUP BY "user")""").fetchone()[0])


def experimento_periodo(dataset: str = "porto_taxi") -> pd.DataFrame:
    config.select_dataset(dataset)
    base = paradas.ler(dataset, GRADE_PERIODO)
    # O início é o primeiro dia com paradas
    inicio = pd.to_datetime(base["time"], utc=True).min().normalize()
    limites = {rotulo: None if dias is None else inicio + pd.Timedelta(days=dias) for rotulo, dias in PERIODOS_DIAS.items()}
    recortes = {rotulo: base if ate is None else base[pd.to_datetime(base["time"], utc=True) < ate]
                for rotulo, ate in limites.items()}
    # O LocationRisk leva horas no período completo; os períodos rodam em paralelo
    unicidades = {rotulo: risco.get_executor().submit(unicidade, recorte) for rotulo, recorte in recortes.items()}
    linhas = []
    for rotulo, ate in limites.items():
        recorte = recortes[rotulo]
        taxis = recorte["uid"].nunique()
        linhas.append({"dataset": dataset, "grade_m": GRADE_PERIODO, "periodo": rotulo, "taxis_com_paradas": taxis,
                       "paradas_media": len(recorte) / max(taxis, 1), "celulas_mediana": _celulas_por_usuario(ate),
                       "unicidade": unicidades[rotulo].result()})
        print(linhas[-1], flush=True)
    resultado = pd.DataFrame(linhas)
    resultado.to_csv(SAIDA_PERIODO, index=False)
    return resultado


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("experimento", choices=["usuarios", "periodo"])
    if parser.parse_args().experimento == "usuarios":
        config.select_dataset("nyc_matbuilder")
        experimento_usuarios()
    else:
        experimento_periodo()
