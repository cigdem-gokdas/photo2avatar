"""UV charts without overlaps (numpy only: uv_bake.py loads this file inside Blender).

Smart UV Project flattens each island along one direction. Where cloth lies on cloth facing the same way (a
shirt's hem over a skirt, a strap over a shirt) and the two are joined at the fold, both layers land in the same
island on top of each other and share texels: each shows patches of the other's colour.
"""

from collections import deque

import numpy as np

CELL = 0.2           # raster cell for the overlap test, as a share of the median triangle edge


def split_overlaps(uv: np.ndarray, links: np.ndarray) -> np.ndarray:
    """Chart index per triangle: triangles joined by `links` (pairs that share a UV edge) stay together as long
    as they do not cover each other. uv: (triangles, 3, 2)."""
    n = len(uv)
    edge = np.linalg.norm(uv - np.roll(uv, 1, axis=1), axis=2)
    T = (uv - uv.reshape(-1, 2).min(0)) / max(CELL * float(np.median(edge)), 1e-12)
    span = int(np.ceil(T[..., 0].max())) + 2
    cells = [_cells(t, span) for t in T]
    nb: list[list[int]] = [[] for _ in range(n)]
    for a, b in links:
        nb[a].append(int(b))
        nb[b].append(int(a))
    chart = np.full(n, -1)
    count = 0
    for seed in range(n):
        if chart[seed] >= 0:
            continue
        taken: set[int] = set()
        todo = deque([seed])
        while todo:
            f = todo.popleft()
            if chart[f] >= 0:
                continue
            mine = cells[f]
            if sum(c in taken for c in mine) > 0.1 * len(mine):
                continue                              # covered: a later chart takes it
            chart[f] = count
            taken.update(mine)
            todo.extend(g for g in nb[f] if chart[g] < 0)
        count += 1
    return chart


def lay_flat(uv: np.ndarray, xyz: np.ndarray, chart: np.ndarray, share: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Triangles that the projection squeezed to a sliver (seen edge-on: under `share` of their due area) get
    their true shape and a chart each; without texels of their own they showed a neighbour chart's colour."""
    def area(a, b):
        return 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])

    e1, e2 = xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]
    a3 = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    a2 = area(uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0])
    solid = a3 > 1e-12
    k2 = float(np.median(a2[solid] / a3[solid]))              # UV area per surface area
    bad = np.nonzero(solid & (a2 < share * k2 * a3))[0]
    uv, chart = uv.copy(), chart.copy()
    for n, f in enumerate(bad):
        x = np.linalg.norm(e1[f])
        along = float(e2[f] @ e1[f]) / x
        up = 2 * a3[f] / x
        uv[f] = uv[f].min(0) + np.sqrt(k2) * np.array([[0, 0], [x, 0], [along, up]]) - [min(along, 0) * np.sqrt(k2), 0]
        chart[f] = chart.max() + 1 if n == 0 else chart[bad[n - 1]] + 1
    return uv, chart


def _cells(t: np.ndarray, span: int) -> list[int]:
    """Raster cells whose centres lie inside a triangle (at least the one under its centroid)."""
    x0, y0 = np.floor(t.min(0)).astype(int)
    x1, y1 = np.ceil(t.max(0)).astype(int)
    d = (t[1, 1] - t[2, 1]) * (t[0, 0] - t[2, 0]) + (t[2, 0] - t[1, 0]) * (t[0, 1] - t[2, 1])
    if abs(d) > 1e-9:
        X, Y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        u = ((t[1, 1] - t[2, 1]) * (X - t[2, 0]) + (t[2, 0] - t[1, 0]) * (Y - t[2, 1])) / d
        v = ((t[2, 1] - t[0, 1]) * (X - t[2, 0]) + (t[0, 0] - t[2, 0]) * (Y - t[2, 1])) / d
        inside = (u > 1e-6) & (v > 1e-6) & (u + v < 1 - 1e-6)
        if inside.any():
            return (Y[inside].astype(int) * span + X[inside].astype(int)).tolist()
    c = t.mean(0).astype(int)
    return [int(c[1]) * span + int(c[0])]


def links_of(loop_vert: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Pairs of triangles that share an edge in both the mesh and the UV map. loop_vert: (triangles, 3)."""
    n = len(loop_vert)
    q = np.round(uv * 1e6).astype(np.int64)
    corner = np.concatenate([loop_vert[..., None], q], 2).reshape(-1, 3)
    _, key = np.unique(corner, axis=0, return_inverse=True)
    key = key.reshape(n, 3)
    e = np.sort(np.concatenate([key[:, [0, 1]], key[:, [1, 2]], key[:, [2, 0]]]), 1)
    f = np.tile(np.arange(n), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, f = e[order], f[order]
    same = (e[1:] == e[:-1]).all(1)
    return np.c_[f[:-1][same], f[1:][same]]
