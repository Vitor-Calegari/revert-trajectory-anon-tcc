"""Roda, para um dataset já baixado, a anonimização, os dois ataques e o cálculo do risco."""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import pandas as pd

from comum import config, dataio


def _etapa(nome: str):
    print(f"\n===== [{config.CURRENT_DATASET}] {nome} =====", flush=True)
    return time.perf_counter()


def _fim(nome: str, inicio: float, tempos: dict) -> None:
    tempos[nome] = time.perf_counter() - inicio
    print(f"===== [{config.CURRENT_DATASET}] {nome}: {tempos[nome]:.0f}s =====", flush=True)


def _resultado_completo(caminho: Path) -> bool:
    if not caminho.exists():
        return False
    df = pd.read_parquet(caminho, columns=["variant"])
    return set(config.offset_variants()) <= set(df["variant"])


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    dataio.add_dataset_arg(parser)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="refaz a anonimizacao, os ataques e o risco")
    args = parser.parse_args()
    config.select_dataset(args.dataset)
    tempos: dict[str, float] = {}

    from pipeline import anonimizar
    from pipeline import ataque_global as ag
    from pipeline import ataque_por_usuario as apu
    from pipeline import risco

    if args.force:
        for pasta in ("paradas", "risco"):
            shutil.rmtree(config.CACHE_DIR / pasta, ignore_errors=True)
        for nome in (ag.RESULTS_FILENAME, apu.RESULTS_FILENAME, risco.RESULTADO):
            (config.REPORT_DIR / nome).unlink(missing_ok=True)

    inicio = _etapa("anonimizacao")
    anonimizar.anonimizar(args.force)
    _fim("anonimizacao", inicio, tempos)

    for nome, modulo in (("ataque global", ag), ("ataque por usuario", apu)):
        inicio = _etapa(nome)
        if _resultado_completo(config.REPORT_DIR / modulo.RESULTS_FILENAME):
            print(f"{nome} ja completo", flush=True)
        else:
            modulo.run()
        _fim(nome, inicio, tempos)

    inicio = _etapa("risco")
    risco.run(args.workers)
    _fim("risco", inicio, tempos)

    pd.DataFrame([{"etapa": k, "segundos": v} for k, v in tempos.items()]).to_csv(
        config.REPORT_DIR / "pipeline_tempos.csv", index=False
    )
    print(f"\n[{config.CURRENT_DATASET}] pipeline concluido: {sum(tempos.values()) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
