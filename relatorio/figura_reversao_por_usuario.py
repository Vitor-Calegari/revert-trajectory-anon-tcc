from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from comum import config
from pipeline import ataque_por_usuario as apu
from relatorio import estilo

SAIDA = config.RESULTS_ROOT / "figuras" / "reversao_por_usuario.pdf"


def _acerto(dataset: str) -> pd.Series:
    df = pd.read_parquet(config.RESULTS_ROOT / dataset / apu.RESULTS_FILENAME)
    return df.groupby("grid_m")["correct_janela"].mean() * 100


def figura() -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    for dataset, _, cor, marcador in estilo.DATASETS:
        serie = _acerto(dataset)
        serie = serie[serie.index.isin(estilo.GRADES)].sort_index()
        estilo.linha(ax, serie.index, serie.values, cor, marcador)
    ax.set_xscale("log")
    ax.set_xticks(estilo.GRADES)
    ax.set_xticklabels([str(g) for g in estilo.GRADES])
    ax.minorticks_off()
    ax.set_ylim(-3, 103)
    ax.set_xlabel("Tamanho da grade (m)")
    ax.set_ylabel("Usuários com deslocamento\nrecuperado (%)")
    estilo.eixo(ax)
    handles = [plt.Line2D([], [], color=cor, marker=marcador, linewidth=2, markersize=5,
                          markeredgecolor="white", markeredgewidth=0.6, label=nome)
               for _, nome, cor, marcador in estilo.DATASETS]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def main() -> None:
    estilo.aplicar()
    fig = figura()
    fig.savefig(SAIDA)
    plt.close(fig)
    print(f"Figura salva em {SAIDA}")


if __name__ == "__main__":
    main()
