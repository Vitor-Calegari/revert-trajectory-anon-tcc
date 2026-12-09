"""Imagens usadas na busca do ataque global: proximidade às vias e células anonimizadas (Porto Taxi, grade de 50 m)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from comum import config
from pipeline import ataque_global as ag
from relatorio import estilo

DATASET = "porto_taxi"
GRADE_M = 50
LADO_JANELA_M = 4_000
# Canto inferior esquerdo da janela (coordenadas métricas originais), na periferia do Porto: no centro a grade de
# 50 m fica quase toda ocupada e as células não desenham as vias. None centraliza na mediana das células
CANTO_JANELA: tuple[float, float] | None = (529_724, 4_535_724)
SAIDA = config.RESULTS_ROOT / "figuras" / "registro_entradas.pdf"

AZUL = estilo.DATASETS[0][2]
AZUL_ESCURO = "#0b3d7a"
PROXIMIDADE = LinearSegmentedColormap.from_list("proximidade", ["#ffffff", "#cfe0f6", AZUL, AZUL_ESCURO])
FOLGA_CELULA = 0.2
DPI = 300


def _na_janela(xy: np.ndarray, x0: float, y0: float, margem: float = 0.0) -> np.ndarray:
    return ((xy >= [x0 - margem, y0 - margem]) & (xy <= [x0 + LADO_JANELA_M + margem, y0 + LADO_JANELA_M + margem])).all(axis=1)


def _proximidade(tree, x0: float, y0: float, passo: int, sigma: float) -> np.ndarray:
    n = LADO_JANELA_M // passo
    dist = ag._grade_de_distancias(tree, x0 + passo / 2, y0 + passo / 2, passo, n, n)
    return ag.nota(dist, sigma).T


def _eixos(ax: plt.Axes, titulo: str, x0: float, y0: float, rotulo_y: bool = True) -> None:
    km = np.arange(0, LADO_JANELA_M / 1000 + 0.01, 0.5)
    ax.set_xlim(x0, x0 + LADO_JANELA_M)
    ax.set_ylim(y0, y0 + LADO_JANELA_M)
    ax.set_aspect("equal")
    ax.set_xticks(x0 + km * 1000, [f"{k:.1f}" for k in km])
    ax.set_yticks(y0 + km * 1000, [f"{k:.1f}" for k in km])
    ax.set_xlabel("x (km)")
    if rotulo_y:
        ax.set_ylabel("y (km)")
    ax.set_title(titulo, fontsize=11)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)


def _celulas(ax: plt.Axes, xy: np.ndarray, x0: float, y0: float) -> None:
    xy = xy[_na_janela(xy, x0, y0, margem=GRADE_M)]
    lado = GRADE_M * (1 - FOLGA_CELULA)
    quadrados = [Rectangle((x - lado / 2, y - lado / 2), lado, lado) for x, y in xy]
    ax.add_collection(PatchCollection(quadrados, facecolor=AZUL, edgecolor="none"))


def figura(dataset: str = DATASET, canto: tuple[float, float] | None = CANTO_JANELA) -> plt.Figure:
    config.select_dataset(dataset)
    variante = config.offset_variant(GRADE_M)
    tree = ag.malha_da_cidade()
    passo, sigma = ag.passo_e_sigma(GRADE_M)
    anonimizadas = ag.distinct_cells_xy(variante, config.SEMENTE)
    deslocamento = np.array(ag.recovered_offset(variante), dtype=np.float64)
    if canto is None:
        canto = np.median(anonimizadas + deslocamento, axis=0) - LADO_JANELA_M / 2
    x0, y0 = np.floor(np.asarray(canto) / passo) * passo
    # As células anonimizadas estão em outro sistema de coordenadas: a janela delas cobre a mesma região do mapa,
    # levada para esse sistema pelo deslocamento recuperado
    cx0, cy0 = np.array([x0, y0]) - deslocamento

    fig = plt.figure(figsize=(10.3, 4.9))
    grade = fig.add_gridspec(1, 4, width_ratios=[1, 0.03, 0.25, 1], wspace=0.04)
    ax_prox, ax_barra, ax_cel = fig.add_subplot(grade[0]), fig.add_subplot(grade[1]), fig.add_subplot(grade[3])
    im = ax_prox.imshow(_proximidade(tree, x0, y0, passo, sigma), cmap=PROXIMIDADE, vmin=0, vmax=1, origin="lower",
                        interpolation="bilinear", extent=(x0, x0 + LADO_JANELA_M, y0, y0 + LADO_JANELA_M))
    _eixos(ax_prox, "Imagem da proximidade às vias", x0, y0)
    _celulas(ax_cel, anonimizadas, cx0, cy0)
    _eixos(ax_cel, "Imagem das células anonimizadas", cx0, cy0, rotulo_y=False)
    barra = fig.colorbar(im, cax=ax_barra)
    barra.set_label("Nota de proximidade à via")
    barra.outline.set_visible(False)
    pos = ax_barra.get_position()
    ax_barra.set_position([pos.x0 + 0.005, pos.y0 + pos.height * 0.15, pos.width * 0.5, pos.height * 0.7])
    return fig


def main() -> None:
    estilo.aplicar()
    fig = figura()
    fig.savefig(SAIDA, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura salva em {SAIDA}")


if __name__ == "__main__":
    main()
