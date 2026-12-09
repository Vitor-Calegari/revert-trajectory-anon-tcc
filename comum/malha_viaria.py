"""Malha viária do OpenStreetMap amostrada a cada 5 m e distância de um ponto à via mais próxima (árvore k-d)."""
from __future__ import annotations

import numpy as np
import osmnx as ox
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString

ox.settings.use_cache = True
ox.settings.timeout = 300
ox.settings.overpass_url = "https://maps.mail.ru/osm/tools/overpass/api"
ox.settings.overpass_rate_limit = False

DENSIFY_STEP_M = 5


def _densify_edges(graph, step_m: float = DENSIFY_STEP_M) -> np.ndarray:
    geometrias = []
    for u, v, data in ox.convert.to_undirected(graph).edges(data=True):
        geom = data.get("geometry")
        if geom is None:
            geom = LineString([(graph.nodes[u]["x"], graph.nodes[u]["y"]), (graph.nodes[v]["x"], graph.nodes[v]["y"])])
        geometrias.append(geom)
    linhas = np.array(geometrias, dtype=object)
    comprimentos = shapely.length(linhas)
    n = np.maximum((comprimentos // step_m).astype(np.int64), 1) + 1
    indice = np.repeat(np.arange(len(linhas)), n)
    passo = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    distancias = np.minimum(passo * step_m, np.repeat(comprimentos, n))
    pontos = shapely.line_interpolate_point(linhas[indice], distancias)
    return shapely.get_coordinates(pontos)


def nearest_edge_distance(tree: cKDTree, x: np.ndarray, y: np.ndarray, max_dist_m: float = np.inf,
                          threads: int = -1) -> np.ndarray:
    dist, _ = tree.query(np.column_stack([x, y]), workers=threads, distance_upper_bound=max_dist_m)
    return dist
