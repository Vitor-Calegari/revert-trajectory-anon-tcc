from __future__ import annotations

import matplotlib.pyplot as plt

from comum import config

(config.RESULTS_ROOT / "figuras").mkdir(parents=True, exist_ok=True)

# Mesmas cores e marcadores das figuras do TCC
DATASETS = [
    ("sumo", "SUMO", "#2a78d6", "o"),
    ("nyc_matbuilder", "NYC MAT-Builder", "#eb6834", "s"),
    ("foursquare_nyc", "Foursquare NYC", "#1baf7a", "^"),
    ("porto_taxi", "Porto Taxi", "#eda100", "D"),
]
GRADES = config.GRID_SIZES_M
# Com a cor reservada ao dataset, as condições se distinguem pelo traço e pelo marcador
CONDICOES = {
    "grade": ("Discretizado", "-", "o"),
    "publicado_global": ("Deslocado e discretizado", "--", "s"),
    "publicado_por_usuario": ("Deslocado e discretizado (por usuário)", "-.", "^"),
}
TINTA = "#52514e"
GRADE_EIXO = "#e3e2df"


def aplicar() -> None:
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": TINTA, "xtick.color": TINTA, "ytick.color": TINTA})


def linha(ax: plt.Axes, x, y, cor: str, marcador: str, estilo: str = "-", **kw) -> None:
    ax.plot(x, y, color=cor, marker=marcador, linestyle=estilo, linewidth=kw.pop("linewidth", 2),
            markersize=kw.pop("markersize", 5), markeredgecolor="white", markeredgewidth=0.6, **kw)


def eixo(ax: plt.Axes, titulo: str | None = None) -> None:
    if titulo:
        ax.set_title(titulo, fontsize=11)
    ax.grid(color=GRADE_EIXO, linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)

