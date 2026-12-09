from __future__ import annotations

import concurrent.futures
import multiprocessing
import os
import time

import numpy as np
import pandas as pd

from comum import config, dataio
from pipeline import ataque_global as ag

PROCESSOS = max(1, (os.cpu_count() or 3) // 3)
USUARIOS_POR_TAREFA = 16
FRACAO_CONFIAVEIS = 0.25
QUANTIL_JANELA = 0.01
PROGRESSO_A_CADA = 2_000
RESULTS_FILENAME = "ataque_por_usuario.parquet"
CHUNK_SIZE = 1000


def true_offsets(users: list, variant: str) -> pd.DataFrame:
    df = pd.read_parquet(config.TRUE_OFFSET_PERUSER_PATH)
    df = df[(df["variant"] == variant) & df["user"].isin(users)]
    return df.assign(true_dx=df["true_dx"].round().astype("int64"),
                     true_dy=df["true_dy"].round().astype("int64"))[["user", "true_dx", "true_dy"]]


def load_distinct_cells(variant: str, pseudonyms: list, seed: int) -> pd.DataFrame:
    con = dataio.connect()
    path = dataio.variant_path(variant, peruser=True)
    frames = []
    for i in range(0, len(pseudonyms), CHUNK_SIZE):
        chunk = pseudonyms[i:i + CHUNK_SIZE]
        placeholders = ", ".join(["?"] * len(chunk))
        frames.append(con.execute(
            f"""
            SELECT user, x_m, y_m, rn FROM (
                SELECT user, x_m, y_m,
                       ROW_NUMBER() OVER (PARTITION BY user ORDER BY hash(user, x_m, y_m, {int(seed)})) AS rn
                FROM (SELECT DISTINCT user, x_m, y_m FROM read_parquet('{path}') WHERE user IN ({placeholders}))
            )
            ORDER BY user, rn
            """,
            list(chunk),
        ).df())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["user", "x_m", "y_m", "rn"])


def grade_inferida(cells: pd.DataFrame) -> int:
    xy = cells[["x_m", "y_m"]].to_numpy(dtype=np.float64)
    primeiro = cells.groupby("user")[["x_m", "y_m"]].transform("first").to_numpy(dtype=np.float64)
    diferencas = np.rint(np.abs(xy - primeiro)).astype(np.int64).ravel()
    return int(np.gcd.reduce(diferencas[diferencas > 0]))


def busca_na_janela(xy: np.ndarray, raster: np.ndarray, x0: float, y0: float, passo: int, g: int,
                    janela: tuple[np.ndarray, np.ndarray]) -> list[np.ndarray]:
    base, pontuacao, u0 = ag.correlacao(xy, raster, passo)
    lo = np.maximum(np.ceil((janela[0] + base - [x0, y0]) / passo).astype(np.int64) - u0, 0)
    hi = np.minimum(np.floor((janela[1] + base - [x0, y0]) / passo).astype(np.int64) - u0 + 1, pontuacao.shape)
    if (hi <= lo).any():
        return []
    return [p - base for p in ag._picos(pontuacao[lo[0]:hi[0], lo[1]:hi[1]], u0 + lo, x0, y0, passo, g)]


_estado: dict = {}


def _iniciar_processo(estado: dict) -> None:
    config.select_dataset(estado["dataset"])
    _estado.update(estado)
    _estado["tree"] = ag.malha_da_cidade()


def _linha(u, xy: np.ndarray, candidatos: list[np.ndarray], t0: float, sufixo: str) -> dict:
    e = _estado
    T, melhor, margem = ag.escolher(e["tree"], xy, candidatos, e["passo"], e["sigma"], 1)
    return {"user": u, f"recovered_dx{sufixo}": int(round(T[0])), f"recovered_dy{sufixo}": int(round(T[1])),
            f"nota{sufixo}": melhor, f"margin_ratio{sufixo}": margem, f"tempo{sufixo}_s": time.perf_counter() - t0}


def _primeira_passada(lote: list[tuple]) -> list[dict]:
    e = _estado
    linhas = []
    for u, xy in lote:
        t0 = time.perf_counter()
        candidatos = ag.busca_grossa(xy, e["raster"], e["x0"], e["y0"], e["passo"], e["g"])
        linhas.append({**_linha(u, xy, candidatos, t0, ""), "n_celulas": len(xy)})
    return linhas


def _segunda_passada(lote: list[tuple], janela: tuple[np.ndarray, np.ndarray]) -> list[dict]:
    e = _estado
    linhas = []
    for u, xy in lote:
        t0 = time.perf_counter()
        candidatos = busca_na_janela(xy, e["raster"], e["x0"], e["y0"], e["passo"], e["g"], janela)
        if candidatos:
            linhas.append(_linha(u, xy, candidatos, t0, "_janela"))
    return linhas


def _mapear(executor, funcao, itens: list[tuple], variant: str, etapa: str, *extra) -> list[dict]:
    lotes = [itens[i:i + USUARIOS_POR_TAREFA] for i in range(0, len(itens), USUARIOS_POR_TAREFA)]
    linhas, feitos, proximo_aviso, inicio = [], 0, PROGRESSO_A_CADA, time.perf_counter()
    for lote, resultado in zip(lotes, executor.map(funcao, lotes, *[[x] * len(lotes) for x in extra])):
        linhas += resultado
        feitos += len(lote)
        if feitos >= proximo_aviso or feitos == len(itens):
            proximo_aviso = feitos + PROGRESSO_A_CADA
            print(f"[{config.CURRENT_DATASET}] {variant} {etapa}: {feitos}/{len(itens)} usuarios "
                  f"({time.perf_counter() - inicio:.0f}s)", flush=True)
    return linhas


def recover_for_variant(variant: str, users: list, seed: int, tree, processos: int = PROCESSOS) -> pd.DataFrame:
    lookup = dataio.pseudonimos(users)
    pseudo_to_true = {int(p): u for u, p in lookup.items()}
    cells = load_distinct_cells(variant, list(pseudo_to_true.keys()), seed)
    g = grade_inferida(cells)
    cells["true_user"] = cells["user"].map(pseudo_to_true)
    por_usuario = [(u, grupo[["x_m", "y_m"]].to_numpy(dtype=np.float64))
                   for u, grupo in cells.groupby("true_user", sort=False)]
    del cells
    passo, sigma = ag.passo_e_sigma(g)
    raster, x0, y0 = ag.raster_de_proximidade(tree, passo, sigma)
    estado = {"dataset": config.CURRENT_DATASET, "raster": raster, "x0": x0, "y0": y0, "passo": passo,
              "sigma": sigma, "g": g}
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=processos, mp_context=multiprocessing.get_context("spawn"),
        initializer=_iniciar_processo, initargs=(estado,),
    ) as executor:
        df = pd.DataFrame(_mapear(executor, _primeira_passada, por_usuario, variant, "1a passada"))
        corte = df["margin_ratio"].quantile(1 - FRACAO_CONFIAVEIS)
        df["confiavel"] = df["margin_ratio"] >= corte
        confiaveis = df.loc[df["confiavel"], ["recovered_dx", "recovered_dy"]].to_numpy(dtype=np.float64)
        janela = (np.quantile(confiaveis, QUANTIL_JANELA, axis=0) - g,
                  np.quantile(confiaveis, 1 - QUANTIL_JANELA, axis=0) + g)
        restantes = set(df.loc[~df["confiavel"], "user"])
        segunda = _mapear(executor, _segunda_passada, [(u, xy) for u, xy in por_usuario if u in restantes],
                          variant, "2a passada", janela)
    df = df.merge(pd.DataFrame(segunda, columns=["user", "recovered_dx_janela", "recovered_dy_janela", "nota_janela",
                                                  "margin_ratio_janela", "tempo_janela_s"]), on="user", how="left")
    mantidos = df["recovered_dx_janela"].isna()
    df.loc[mantidos, "recovered_dx_janela"] = df.loc[mantidos, "recovered_dx"]
    df.loc[mantidos, "recovered_dy_janela"] = df.loc[mantidos, "recovered_dy"]
    df = df.astype({"recovered_dx_janela": "int64", "recovered_dy_janela": "int64"})
    df["variant"], df["grid_m"], df["grade_inferida_m"], df["passo_grosso_m"] = variant, config.grid_size_of(variant), g, passo
    df["janela_dx_min"], df["janela_dy_min"] = janela[0]
    df["janela_dx_max"], df["janela_dy_max"] = janela[1]
    return df


def avaliar(df: pd.DataFrame) -> pd.DataFrame:
    for sufixo in ("", "_janela"):
        erro_x = df[f"recovered_dx{sufixo}"] - df["true_dx"]
        erro_y = df[f"recovered_dy{sufixo}"] - df["true_dy"]
        df[f"erro_x{sufixo}_m"], df[f"erro_y{sufixo}_m"] = erro_x, erro_y
        df[f"erro{sufixo}_m"] = np.hypot(erro_x, erro_y)
        df[f"correct{sufixo}"] = np.maximum(erro_x.abs(), erro_y.abs()) < df["grid_m"] / 2
        df[f"exato{sufixo}"] = (erro_x == 0) & (erro_y == 0)
    return df


def run(processos: int = PROCESSOS) -> pd.DataFrame:
    if config.CURRENT_DATASET not in ag.CIDADES:
        raise ValueError(f"sem cidade definida para {config.CURRENT_DATASET!r}. Opcoes: {sorted(ag.CIDADES)}")
    tree = ag.malha_da_cidade()
    seed = config.SEMENTE
    users = dataio.all_true_users()
    nome, raio = ag.CIDADES[config.CURRENT_DATASET]
    frames = []
    for variant in config.offset_variants():
        inicio = time.perf_counter()
        df = avaliar(recover_for_variant(variant, users, seed, tree, processos).merge(true_offsets(users, variant), on="user", how="left"))
        df["seed"], df["dataset"], df["cidade"], df["raio_mapa_m"] = seed, config.CURRENT_DATASET, nome, raio
        print(
            f"[{config.CURRENT_DATASET}] {variant}: {len(df)} usuarios, g={df['grade_inferida_m'].iloc[0]}, "
            f"acerto 1a passada={df['correct'].mean():.3f}, com janela={df['correct_janela'].mean():.3f} "
            f"({time.perf_counter() - inicio:.0f}s)",
            flush=True,
        )
        frames.append(df)
        pd.concat(frames, ignore_index=True).to_parquet(config.REPORT_DIR / RESULTS_FILENAME, index=False)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_results() -> pd.DataFrame:
    return pd.read_parquet(config.REPORT_DIR / RESULTS_FILENAME)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    dataio.add_dataset_arg(parser)
    parser.add_argument("--processos", type=int, default=PROCESSOS)
    args = parser.parse_args()
    config.select_dataset(args.dataset)
    run(args.processos)
