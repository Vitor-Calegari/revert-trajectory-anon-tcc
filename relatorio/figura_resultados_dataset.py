"""Uma figura de resultados de privacidade por dataset: risco com uma e duas paradas e com uma parada e o seu dia."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from comum import config
from pipeline.ataque_visita import SAIDA_RISCOS as VISITA
from relatorio import estilo
from pipeline import risco

PASTA = config.RESULTS_ROOT / "figuras"
# Faixas de 10 pontos percentuais em [0, 100); o risco igual a 100% fica num ponto à parte, que é a unicidade
BORDAS = np.linspace(0, 1, 11)
X = np.append((BORDAS[:-1] + 0.05) * 100, 100)
# A grade é uma grandeza ordenada: um único tom, do claro (grade fina) ao escuro (grade grossa)
TONS = LinearSegmentedColormap.from_list("grades", ["#9cc3ee", "#0b3d7a"])


def _risco(dataset: str, grade: int, m: int) -> pd.Series | None:
    arquivo = risco.arquivo(dataset, grade, m)
    return pd.read_parquet(arquivo, columns=["risk"])["risk"].astype(float) if arquivo.exists() else None


def _distribuicao(valores: pd.Series) -> np.ndarray:
    unico = np.isclose(valores, 1.0)
    contagem, _ = np.histogram(valores[~unico], bins=BORDAS)
    return np.append(contagem, unico.sum()) / len(valores) * 100


def _cor(i: int) -> tuple:
    return TONS(i / (len(estilo.GRADES) - 1))


def _painel_risco(ax: plt.Axes, dataset: str, m: int) -> None:
    for i, grade in enumerate(estilo.GRADES):
        estilo.linha(ax, X, _distribuicao(_risco(dataset, grade, m)), _cor(i), "o", markersize=4)
    estilo.eixo(ax, "Uma parada conhecida" if m == 1 else "Duas paradas conhecidas")
    ax.set_xlim(-2, 102)
    ax.set_xticks(range(0, 101, 20))
    ax.set_ylim(-3, 103)
    ax.set_xlabel("Risco de reidentificação (%)")


def _painel_visita(ax: plt.Axes, dataset: str, visita: pd.DataFrame) -> None:
    # Ataque de visita no formato do TrajectGuard: distribuição do risco com uma parada e o dia em que ela ocorreu
    sel = visita[visita["dataset"] == dataset]
    for i, grade in enumerate(estilo.GRADES):
        estilo.linha(ax, X, _distribuicao(sel.loc[sel["grade_m"] == grade, "risk"]), _cor(i), "o", markersize=4)
    estilo.eixo(ax, "Uma parada e o seu dia conhecidos")
    ax.set_xlim(-2, 102)
    ax.set_xticks(range(0, 101, 20))
    ax.set_ylim(-3, 103)
    ax.set_xlabel("Risco de reidentificação (%)")
    ax.set_ylabel("Usuários (%)")


def figura(dataset: str, visita: pd.DataFrame) -> plt.Figure:
    tem_m2 = _risco(dataset, estilo.GRADES[0], 2) is not None
    paineis = 3 if tem_m2 else 2
    fig, axes = plt.subplots(1, paineis, figsize=(10.3 if tem_m2 else 7.2, 3.7))
    _painel_risco(axes[0], dataset, 1)
    axes[0].set_ylabel("Usuários (%)")
    if tem_m2:
        _painel_risco(axes[1], dataset, 2)
        axes[1].set_ylabel("Usuários (%)")
    _painel_visita(axes[-1], dataset, visita)
    handles = [plt.Line2D([], [], color=_cor(i), marker="o", linewidth=2, markersize=4, markeredgecolor="white",
                          markeredgewidth=0.6, label=f"{g:,} m".replace(",", "."))
               for i, g in enumerate(estilo.GRADES)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, title="Tamanho da grade")
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    return fig


def main() -> None:
    estilo.aplicar()
    visita = pd.read_parquet(VISITA)
    for dataset, *_ in estilo.DATASETS:
        destino = PASTA / f"resultados_{dataset}.pdf"
        fig = figura(dataset, visita)
        fig.savefig(destino)
        plt.close(fig)
        print(f"Figura salva em {destino}")


if __name__ == "__main__":
    main()
