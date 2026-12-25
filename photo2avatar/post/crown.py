"""The crown of the head: sunglasses pushed up, a hairband or a cropped photo leave it flat or cut off."""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from ..rig.fit import graph_laplacian, sstep, umeyama
from ..rig.template import Template

FACE_TOP = 10                # MediaPipe: middle of the forehead's upper edge
HAIR_THICK = (-0.006, 0.010) # m of hair over the skull: as much as round the temples, within these limits
RISE = 0.035                 # m above the forehead's edge over which the dome sets in
SMOOTH_ROUNDS = 40
WORN = 0.012                 # a crown this much too low had something on it: sunglasses, a hairband
LEDGE = 0.012                # m over the dome that is left of a ledge it made above the forehead


def round_crown(mesh: trimesh.Trimesh, lm: np.ndarray, tpl: Template) -> tuple[trimesh.Trimesh, float]:
    """The mesh with the skull filled out to a head that fits the face, and the largest push in metres. Nothing is
    taken away: a bun or high hair stays as it is."""
    Lt = tpl.landmarks()
    ok = np.isfinite(Lt).all(1) & np.isfinite(lm).all(1)
    ok[468:] = False
    if ok.sum() < 100:
        return mesh, 0.0
    s, R, t = umeyama(Lt[ok], lm[ok])
    V, _ = tpl.mesh("body")
    skull = s * V[V[:, 1] > Lt[FACE_TOP, 1] - 0.03] @ R.T + t
    up = R @ np.array([0.0, 1.0, 0.0])
    top = s * R @ Lt[FACE_TOP] + t
    centre = skull.mean(0) - up * (skull @ up - top @ up).mean()             # inside the head, at the hairline
    P = np.asarray(mesh.vertices, float)
    d = P - centre
    r = np.linalg.norm(d, axis=1)
    high = (P - top) @ up
    zone = np.nonzero((high > 0) & (r < 0.25) & (r > 0.02))[0]
    if len(zone) < 50:
        return mesh, 0.0
    u = d[zone] / r[zone, None]
    ds = skull - centre
    rs = np.linalg.norm(ds, axis=1)
    far, i = cKDTree(ds / rs[:, None]).query(u, k=6)
    w = 1 / (far + 0.02) ** 2
    need = (w * rs[i]).sum(1) / w.sum(1)
    ring = high[zone] < RISE                          # one thickness for all gives cropped hair a mushroom
    need += np.clip(np.median((r[zone] - need)[ring]) if ring.any() else HAIR_THICK[1], *HAIR_THICK)
    push = np.clip(need - r[zone], 0, None) * sstep(0.0, RISE, high[zone])
    if push.max() < 0.004:
        return mesh, 0.0
    out = P.copy()
    out[zone] += push[:, None] * u
    ledge = np.zeros(len(P))
    if push.max() > WORN:                             # its edge stands out over forehead and temples like a peak
        ahead = R @ np.array([0.0, 0.0, 1.0])
        # measured from the forehead's edge down as well: a peak hangs over it
        front = np.nonzero((high > -0.012) & (high < 0.07) & (d @ ahead > -0.25 * r) & (r < 0.2) & (r > 0.02))[0]
        u = d[front] / r[front, None]
        far, i = cKDTree(ds / rs[:, None]).query(u, k=6)
        k = 1 / (far + 0.02) ** 2
        most = (k * rs[i]).sum(1) / k.sum(1) + LEDGE
        now = np.linalg.norm(out[front] - centre, axis=1)
        over = np.clip(now - most, 0, None) * sstep(-0.012, 0.004, high[front]) * sstep(-0.25, 0.1, u @ ahead)
        out[front] -= 0.95 * over[:, None] * u
        ledge[front] = sstep(0.001, 0.005, over)
    # the edge of what was worn there stays as a ridge round the new dome: smooth it away
    moved = np.zeros(len(P))
    moved[zone] = sstep(0.001, 0.005, push)
    moved = np.maximum(moved, ledge)
    near, _ = cKDTree(out[moved > 0.5]).query(out)
    soft = (1 - sstep(0.012, 0.035, near)) * sstep(0.0, 0.5 * RISE, high)
    F = np.asarray(mesh.faces)
    on = np.nonzero(soft > 0)[0]
    L = graph_laplacian(len(P), F)[on]
    deg = np.maximum(np.asarray(L[np.arange(len(on)), on]).ravel(), 1)
    for _ in range(SMOOTH_ROUNDS):
        for k in (0.5, -0.52):
            out[on] -= k * (soft[on] / deg)[:, None] * (L @ out)
    return trimesh.Trimesh(out, F, process=False), float(push.max())
