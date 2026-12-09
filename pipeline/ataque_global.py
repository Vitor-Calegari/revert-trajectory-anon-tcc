from __future__ import annotations

import pickle
import time

import numpy as np
import osmnx as ox
import pandas as pd
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from comum import config, dataio, malha_viaria

CIDADES = {
    "sumo": ("Ingolstadt, Germany", 15_000),
    "nyc_matbuilder": ("New York City, New York, USA", 30_000),
    "foursquare_nyc": ("New York City, New York, USA", 30_000),
    "porto_taxi": ("Porto, Portugal", 55_000),
}
RESULTS_FILENAME = "ataque_global.parquet"
ELEMENTOS_POR_BLOCO = 4_000_000
LIMITE_DISTANCIA_M = 1_000.0
PASSO_GROSSO_MAX_M = 50
N_PICOS = 5
CANDIDATOS_PICOS = 200_000
PASSOS_FINOS_M = (10, 2, 1)
LIMITE_SIGMAS = 4


def distinct_cells_xy(variant: str, seed: int) -> np.ndarray:
    cells = dataio.connect().execute(f"""
        SELECT DISTINCT x_m, y_m FROM read_parquet('{dataio.variant_path(variant)}') ORDER BY x_m, y_m
    """).df()[["x_m", "y_m"]].to_numpy(dtype=np.float64)
    return cells[np.random.default_rng(seed).permutation(len(cells))]


def true_global_offset(variant: str) -> tuple[int, int]:
    df = pd.read_parquet(config.TRUE_OFFSET_PATH)
    linha = df[df["variant"] == variant].iloc[0]
    return int(round(linha["true_dx"])), int(round(linha["true_dy"]))


def _grade_de_distancias(tree, x0: float, y0: float, grid_size_m: int, largura: int, altura: int,
                         threads: int = -1) -> np.ndarray:
    dist = np.empty((largura, altura), dtype=np.float64)
    gy = y0 + np.arange(altura, dtype=np.float64) * grid_size_m
    colunas = max(1, ELEMENTOS_POR_BLOCO // altura)
    for i in range(0, largura, colunas):
        gx = x0 + np.arange(i, min(i + colunas, largura), dtype=np.float64) * grid_size_m
        dist[i:i + len(gx)] = malha_viaria.nearest_edge_distance(
            tree, np.repeat(gx, altura), np.tile(gy, len(gx)), LIMITE_DISTANCIA_M, threads).reshape(len(gx), altura)
    return dist


def nota(dist: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-np.square(dist) / (2 * sigma ** 2))


def _cache():
    pasta = config.CACHE_DIR / "malha_cidade"
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def malha_da_cidade() -> cKDTree:
    nome, raio = CIDADES[config.CURRENT_DATASET]
    arquivo = _cache() / f"kdtree_raio_{raio}m.pkl"
    if arquivo.exists():
        with open(arquivo, "rb") as fh:
            return pickle.load(fh)
    ox.settings.cache_folder = str(config.CACHE_DIR / "osmnx")
    lat, lon = ox.geocode(nome)
    print(f"Baixando malha OSM (drive) de {nome}, raio de {raio} m ...", flush=True)
    grafo = ox.graph_from_point((lat, lon), dist=raio, network_type="drive", retain_all=True)
    grafo = ox.project_graph(grafo, to_crs=config.METRIC_CRS)
    tree = cKDTree(malha_viaria._densify_edges(grafo))
    with open(arquivo, "wb") as fh:
        pickle.dump(tree, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"KD-tree com {tree.n} vertices densificados -> {arquivo}", flush=True)
    return tree


def grade_inferida(xy: np.ndarray) -> int:
    diferencas = np.rint(np.abs(xy - xy[0])).astype(np.int64).ravel()
    return int(np.gcd.reduce(diferencas[diferencas > 0]))


def raster_de_proximidade(tree, passo: int, sigma: float) -> tuple[np.ndarray, float, float]:
    x0, y0 = np.floor(tree.mins / passo) * passo
    largura, altura = (np.floor((tree.maxes - [x0, y0]) / passo).astype(np.int64) + 1)
    dist = _grade_de_distancias(tree, x0, y0, passo, int(largura), int(altura))
    return nota(dist, sigma).astype(np.float32), x0, y0


def passo_e_sigma(g: int) -> tuple[int, float]:
    return int(min(g // 2, PASSO_GROSSO_MAX_M)), g / 2


def indices_na_rede(xy: np.ndarray, passo: int) -> tuple[np.ndarray, np.ndarray]:
    base = xy.min(axis=0)
    return base, np.rint((xy - base) / passo).astype(np.int64)


def _picos(pontuacao: np.ndarray, u0: np.ndarray, x0: float, y0: float, passo: int, g: int) -> list[np.ndarray]:
    plana = pontuacao.ravel()
    k = min(CANDIDATOS_PICOS, plana.size)
    topo = np.argpartition(plana, -k)[-k:]
    topo = topo[np.argsort(plana[topo], kind="stable")[::-1]]
    picos: list[np.ndarray] = []
    for i in topo:
        u = np.array(divmod(int(i), pontuacao.shape[1])) + u0
        canto = np.array([x0, y0]) + u * passo
        if all(np.abs(canto - p).max() > g for p in picos):
            picos.append(canto)
            if len(picos) == N_PICOS:
                break
    return picos


def correlacao(xy: np.ndarray, raster: np.ndarray, passo: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base, idx = indices_na_rede(xy, passo)
    imagem = np.zeros(idx.max(axis=0) + 1, dtype=np.float32)
    imagem[idx[:, 0], idx[:, 1]] = 1.0
    return base, fftconvolve(raster, imagem[::-1, ::-1], mode="full"), 1 - np.array(imagem.shape)


def busca_grossa(xy: np.ndarray, raster: np.ndarray, x0: float, y0: float, passo: int, g: int) -> list[np.ndarray]:
    base, pontuacao, u0 = correlacao(xy, raster, passo)
    return [p - base for p in _picos(pontuacao, u0, x0, y0, passo, g)]


def notas_por_translacao(tree, xy: np.ndarray, translacoes: np.ndarray, sigma: float, threads: int = -1) -> np.ndarray:
    pontos = (xy[None, :, :] + translacoes[:, None, :]).reshape(-1, 2)
    dist = malha_viaria.nearest_edge_distance(tree, pontos[:, 0], pontos[:, 1], LIMITE_SIGMAS * sigma, threads)
    return nota(dist, sigma).reshape(len(translacoes), len(xy)).sum(axis=1)


def refinar(tree, xy: np.ndarray, T: np.ndarray, passo_grosso: int, sigma: float,
            threads: int = -1) -> tuple[np.ndarray, float]:
    melhor_T, melhor, meia = T, -1.0, passo_grosso
    for passo in PASSOS_FINOS_M:
        limite = np.ceil(meia / passo) * passo
        desvios = np.arange(-limite, limite + passo / 2, passo)
        dx, dy = np.meshgrid(desvios, desvios, indexing="ij")
        translacoes = melhor_T + np.column_stack([dx.ravel(), dy.ravel()])
        notas = notas_por_translacao(tree, xy, translacoes, sigma, threads)
        k = int(np.argmax(notas))
        melhor_T, melhor, meia = translacoes[k], float(notas[k]), passo
    return melhor_T, melhor


def escolher(tree, xy: np.ndarray, candidatos: list[np.ndarray], passo: int, sigma: float,
             threads: int = -1) -> tuple[np.ndarray, float, float]:
    resultados = sorted((refinar(tree, xy, T, passo, sigma, threads) for T in candidatos),
                        key=lambda r: r[1], reverse=True)
    (T, melhor), segundo = resultados[0], resultados[1][1] if len(resultados) > 1 else 0.0
    return T, melhor, melhor / segundo if segundo > 0 else float("inf")


def recuperar(xy: np.ndarray, tree, rasters: dict) -> dict:
    g = grade_inferida(xy)
    passo, sigma = passo_e_sigma(g)
    if (g, passo) not in rasters:
        rasters[(g, passo)] = raster_de_proximidade(tree, passo, sigma)
    raster, x0, y0 = rasters[(g, passo)]
    T, melhor, margem = escolher(tree, xy, busca_grossa(xy, raster, x0, y0, passo, g), passo, sigma)
    return {
        "grade_inferida_m": g, "passo_grosso_m": passo,
        "recovered_dx": int(round(T[0])), "recovered_dy": int(round(T[1])), "nota": melhor, "margin_ratio": margem,
    }


def run() -> pd.DataFrame:
    if config.CURRENT_DATASET not in CIDADES:
        raise ValueError(f"sem cidade definida para {config.CURRENT_DATASET!r}. Opcoes: {sorted(CIDADES)}")
    nome, raio = CIDADES[config.CURRENT_DATASET]
    tree = malha_da_cidade()
    seed = config.SEMENTE
    rasters: dict = {}
    rows = []
    for variant in config.offset_variants():
        true_dx, true_dy = true_global_offset(variant)
        t0 = time.perf_counter()
        xy = distinct_cells_xy(variant, seed)
        result = {"variant": variant, "grid_m": config.grid_size_of(variant), "n_celulas": len(xy),
                  **recuperar(xy, tree, rasters), "tempo_s": time.perf_counter() - t0}
        erro_x, erro_y = result["recovered_dx"] - true_dx, result["recovered_dy"] - true_dy
        result.update({
            "dataset": config.CURRENT_DATASET, "seed": seed, "cidade": nome, "raio_mapa_m": raio,
            "true_dx": true_dx, "true_dy": true_dy, "erro_x_m": erro_x, "erro_y_m": erro_y,
            "erro_m": float(np.hypot(erro_x, erro_y)),
            "correct": bool(max(abs(erro_x), abs(erro_y)) < result["grid_m"] / 2),
        })
        rows.append(result)
        print(
            f"[{config.CURRENT_DATASET}] {variant} ({result['n_celulas']} celulas) g={result['grade_inferida_m']} "
            f"-> erro ({erro_x:+d},{erro_y:+d}) m {'OK' if result['correct'] else 'ERRO'} "
            f"margem {result['margin_ratio']:.2f} ({result['tempo_s']:.1f}s)",
            flush=True,
        )
    df = pd.DataFrame(rows)
    df.to_parquet(config.REPORT_DIR / RESULTS_FILENAME, index=False)
    return df


def load_results() -> pd.DataFrame:
    return pd.read_parquet(config.REPORT_DIR / RESULTS_FILENAME)


def recovered_offset(variant: str) -> tuple[int, int]:
    df = load_results()
    linha = df[df["variant"] == variant].iloc[0]
    return int(linha["recovered_dx"]), int(linha["recovered_dy"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    dataio.add_dataset_arg(parser)
    args = parser.parse_args()
    config.select_dataset(args.dataset)
    run()
