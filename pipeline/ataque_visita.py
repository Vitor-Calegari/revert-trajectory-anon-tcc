"""Ataque de visita: o adversário conhece uma parada do alvo (m = 1) e o dia em que ela ocorreu.

É o mesmo LocationRisk do risco principal, com o dia da parada acrescentado às colunas da célula.
"""
from __future__ import annotations

import concurrent.futures

import pandas as pd

from comum import config
from pipeline import paradas, risco

DATASETS = list(config.DATASETS)
SEGUNDOS_POR_DIA = 86_400
SAIDA_RISCOS = config.RESULTS_ROOT / "ataque_visita_dia.parquet"


def _cache(dataset: str, grade: int):
    return config.CACHE_ROOT / dataset / "risco" / f"visita_dia_g{grade}_m1.parquet"


def com_dia(df: pd.DataFrame) -> pd.DataFrame:
    # Os horários vêm em microssegundos; a divisão por Timedelta independe da unidade
    segundos = (pd.to_datetime(df["time"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    return df.assign(t=(segundos // SEGUNDOS_POR_DIA).astype("int64"))


def run(workers: int | None = None) -> pd.DataFrame:
    calculados: dict[tuple, pd.Series] = {}
    pendentes: dict[concurrent.futures.Future, tuple] = {}
    for dataset in DATASETS:
        for grade in config.grid_sizes():
            arquivo = _cache(dataset, grade)
            if arquivo.exists():
                calculados[(dataset, grade)] = pd.read_parquet(arquivo).set_index("uid")["risk"]
                continue
            df = com_dia(paradas.ler(dataset, grade))
            futuro = risco.get_executor(workers).submit(risco.location_risk_timed, df[["uid", "ix", "iy", "t"]], 1,
                                                        ["ix", "iy", "t"], f"visita {dataset} g{grade}")
            pendentes[futuro] = (dataset, grade)
    for futuro in concurrent.futures.as_completed(pendentes):
        dataset, grade = pendentes[futuro]
        resultado, segundos = futuro.result()
        resultado = resultado.astype({"uid": str, "risk": float}).assign(segundos=segundos)
        _cache(dataset, grade).parent.mkdir(parents=True, exist_ok=True)
        resultado.to_parquet(_cache(dataset, grade), index=False)
        calculados[(dataset, grade)] = resultado.set_index("uid")["risk"]
        print(f"{dataset} g{grade}: {len(resultado)} usuarios ({segundos / 60:.0f} min)", flush=True)

    partes = []
    for (dataset, grade), valores in sorted(calculados.items()):
        partes.append(valores.rename("risk").reset_index().assign(dataset=dataset, grade_m=grade))
        print({"dataset": dataset, "grade_m": grade, "usuarios": len(valores),
               "unicidade": risco.unicidade(valores)}, flush=True)
    resultado = pd.concat(partes, ignore_index=True)[["dataset", "grade_m", "uid", "risk"]]
    resultado.to_parquet(SAIDA_RISCOS, index=False)
    print(f"-> {SAIDA_RISCOS}")
    return resultado


if __name__ == "__main__":
    run()
