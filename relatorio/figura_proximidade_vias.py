from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comum import config, dataio, malha_viaria
from pipeline.anonimizar import sql_centro
from comum.projecao import bruto_projetado
from pipeline import ataque_global as ag
from relatorio import estilo

# A cor identifica a condição, e não o dataset, que já é o título de cada painel
CONDICOES = {"grade": "#2a78d6", "publicado_global": "#eb6834", "publicado_por_usuario": "#1baf7a"}
MARCADOR = 6
ORIGINAL = {"color": "#8a8986", "linestyle": "--", "linewidth": 1.5}
AMOSTRA_ORIGINAL = 2_000_000
MARGEM_BORDA_M = 2_000
ARQUIVO = "proximidade_vias_por_grade.csv"
SAIDA = config.RESULTS_ROOT / "figuras" / "proximidade_vias_por_grade.pdf"


def _proximidade(dist: np.ndarray, g: int) -> float:
    return float(np.mean(ag.nota(dist, g / 2)))


def _distancias(tree, xy: np.ndarray, limite_m: float, borda: bool = True) -> np.ndarray:
    # Nos dados na posição real, descarta a borda do mapa; os deslocados entram todos, onde quer que tenham caído
    if borda:
        xy = xy[((xy > tree.mins + MARGEM_BORDA_M) & (xy < tree.maxes - MARGEM_BORDA_M)).all(axis=1)]
    return malha_viaria.nearest_edge_distance(tree, xy[:, 0], xy[:, 1], limite_m)


def _originais() -> np.ndarray:
    return dataio.connect().execute(f"""
        SELECT x, y FROM read_parquet('{bruto_projetado()}')
        USING SAMPLE reservoir({AMOSTRA_ORIGINAL} ROWS) REPEATABLE ({config.SEMENTE})
    """).df()[["x", "y"]].to_numpy(dtype=np.float64)


def _celulas(condicao: str, g: int) -> np.ndarray:
    if condicao == "grade":
        sql = f"""SELECT DISTINCT {sql_centro('x', 'x', g)} AS x, {sql_centro('y', 'y', g)} AS y
                  FROM read_parquet('{bruto_projetado()}')"""
    else:
        peruser = condicao == "publicado_por_usuario"
        colunas = "user, x_m, y_m" if peruser else "x_m, y_m"
        sql = f"""SELECT x_m AS x, y_m AS y FROM (SELECT DISTINCT {colunas}
                  FROM read_parquet('{dataio.variant_path(config.offset_variant(g), peruser=peruser)}'))"""
    return dataio.connect().execute(sql).df()[["x", "y"]].to_numpy(dtype=np.float64)


def calcular(dataset: str) -> pd.DataFrame:
    config.select_dataset(dataset)
    tree = ag.malha_da_cidade()
    originais = _distancias(tree, _originais(), ag.LIMITE_SIGMAS * max(estilo.GRADES) / 2)
    linhas = []
    for g in estilo.GRADES:
        linhas.append({"condicao": "cru", "grade_m": g, "valor": _proximidade(originais, g), "n": len(originais)})
        for condicao in CONDICOES:
            dist = _distancias(tree, _celulas(condicao, g), ag.LIMITE_SIGMAS * g / 2, borda=condicao == "grade")
            linhas.append({"condicao": condicao, "grade_m": g, "valor": _proximidade(dist, g), "n": len(dist)})
        print(f"[{dataset}] grade {g} m", flush=True)
    df = pd.DataFrame(linhas)
    df.to_csv(config.REPORT_DIR / ARQUIVO, index=False)
    return df


def _valores(dataset: str, recalcular: bool) -> pd.DataFrame:
    arquivo = config.RESULTS_ROOT / dataset / ARQUIVO
    return calcular(dataset) if recalcular or not arquivo.exists() else pd.read_csv(arquivo)


def figura(recalcular: bool = False) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(10.3, 6.4))
    for ax, (dataset, nome, _, _) in zip(axes.flat, estilo.DATASETS):
        valores = _valores(dataset, recalcular)
        cru = valores[valores["condicao"] == "cru"].sort_values("grade_m")
        ax.plot(cru["grade_m"], cru["valor"], marker="o", markersize=4, **ORIGINAL)
        for condicao, cor in CONDICOES.items():
            sel = valores[valores["condicao"] == condicao].sort_values("grade_m")
            estilo.linha(ax, sel["grade_m"], sel["valor"], cor, estilo.CONDICOES[condicao][2], markersize=MARCADOR)
        ax.set_xscale("log")
        ax.set_xticks(estilo.GRADES)
        ax.set_xticklabels([str(g) for g in estilo.GRADES])
        ax.minorticks_off()
        ax.set_ylim(0, 1.05)
        estilo.eixo(ax, nome)
    for ax in axes[-1]:
        ax.set_xlabel("Tamanho da grade (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Proximidade média à via")
    handles = [plt.Line2D([], [], marker="o", markersize=4, label="Original", **ORIGINAL)]
    handles += [plt.Line2D([], [], color=cor, marker=estilo.CONDICOES[c][2], linewidth=2, markersize=MARCADOR,
                           markeredgecolor="white", markeredgewidth=0.6, label=estilo.CONDICOES[c][0])
                for c, cor in CONDICOES.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def main(recalcular: bool = False) -> None:
    estilo.aplicar()
    fig = figura(recalcular)
    fig.savefig(SAIDA)
    plt.close(fig)
    print(f"Figura salva em {SAIDA}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--recalcular", action="store_true")
    main(parser.parse_args().recalcular)
