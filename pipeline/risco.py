"""Risco de reidentificação (LocationRisk do TrajectGuard) e unicidade sobre as paradas na grade.

O adversário conhece m paradas do alvo e a ordem em que foram visitadas; o risco de um usuário é a maior
probabilidade de reidentificação entre as suas instâncias, e a unicidade é a fração de usuários com risco 1.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import io
import multiprocessing
import os
import time
from pathlib import Path

import pandas as pd

from comum import config, dataio
from pipeline import paradas

RESULTADO = "risco.csv"


def arquivo(dataset: str, grade_m: int, m: int) -> Path:
    return config.CACHE_ROOT / dataset / "risco" / f"risco_g{grade_m}_m{m}.parquet"


def location_risk_worker(dataset: pd.DataFrame, knowledge: int, columns: list[str], title: str) -> pd.DataFrame:
    config.ensure_trajectguard_on_path()
    from risk.riskassesment import LocationRisk

    lr = LocationRisk(knowledge=knowledge, dataset=dataset, columns=columns, operation="combinations", title=title)
    with contextlib.redirect_stdout(io.StringIO()):
        lr.create_user_location()
        lr.create_counts()
        lr.evaluate_error()
    return lr.risk


def location_risk_timed(dataset: pd.DataFrame, knowledge: int, columns: list[str], title: str) -> tuple[pd.DataFrame, float]:
    inicio = time.perf_counter()
    risco = location_risk_worker(dataset, knowledge, columns, title)
    return risco, time.perf_counter() - inicio


def unicidade(risco: pd.Series) -> float:
    return float((risco.astype(float) == 1.0).mean())


_executor: concurrent.futures.ProcessPoolExecutor | None = None


def get_executor(workers: int | None = None) -> concurrent.futures.ProcessPoolExecutor:
    global _executor
    if _executor is None:
        _executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=workers or max(1, (os.cpu_count() or 2) - 1), mp_context=multiprocessing.get_context("spawn"))
    return _executor


def run(workers: int | None = None, conhecimentos: tuple[int, ...] | None = None) -> pd.DataFrame:
    dataset = config.CURRENT_DATASET
    conhecimentos = conhecimentos or tuple(config.DATASETS[dataset]["conhecimentos_m_risco"])
    pendentes = {}
    for g in config.grid_sizes():
        paradas.gravar(g)
        for m in conhecimentos:
            destino = arquivo(dataset, g, m)
            if destino.exists():
                continue
            destino.parent.mkdir(parents=True, exist_ok=True)
            futuro = get_executor(workers).submit(location_risk_timed, paradas.ler(dataset, g, ["uid", "ix", "iy"]),
                                                  m, ["ix", "iy"], f"{dataset} g{g} m{m}")
            pendentes[futuro] = (g, m, destino)
    for futuro in concurrent.futures.as_completed(pendentes):
        g, m, destino = pendentes[futuro]
        risco, segundos = futuro.result()
        risco.astype({"uid": str, "risk": float}).assign(segundos=segundos).to_parquet(destino, index=False)
        print(f"[{dataset}] risco g{g} m{m}: {len(risco)} usuarios ({segundos:.0f}s)", flush=True)

    linhas = []
    for g in config.grid_sizes():
        for m in conhecimentos:
            risco = pd.read_parquet(arquivo(dataset, g, m), columns=["risk"])["risk"]
            linhas.append({"dataset": dataset, "grade_m": g, "conhecimento_m": m, "usuarios": len(risco),
                           "risco_medio": float(risco.mean()), "unicidade": unicidade(risco)})
    resultado = pd.DataFrame(linhas)
    resultado.to_csv(config.REPORT_DIR / RESULTADO, index=False)
    return resultado


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    dataio.add_dataset_arg(parser)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    config.select_dataset(args.dataset)
    print(run(args.workers).to_string(index=False))
