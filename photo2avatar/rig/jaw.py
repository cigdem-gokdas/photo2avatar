"""Under the jaw: the face template's own skin, laid onto the statue, instead of two surfaces crossing there."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import trimesh
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from ..post import EAR_L, EAR_R
from .fit import CHIN
from .template import Template
from .texture import rasterize

ABOVE_CHIN = 0.035           # m over the chin from which the jaw's underside belongs to the zone (template)
BEARD = 0.45                 # natural log by which a chin is darker than the neck when it has a beard
END = 0.009                  # m before the template's end on the neck where the statue takes over
FLUSH = 0.03                 # m from the end over which it comes to lie right on the neck
END_DIVE = 0.003             # m the end goes in under the statue
REACH = 0.016                # m between the two surfaces at most
STIFF = 3.0                  # evenness of the move against closeness to the statue
TUCK = 0.003                 # m the template's ears are taken in under the statue's own or its hair
TUCK_FROM = (0.008, 0.018)   # m from the face and the jaw where that starts and is full


def under_jaw(tpl: Template, reg: dict) -> np.ndarray:
    """Template vertices under the jaw and on the front of the neck."""
    V, T = tpl.mesh("body")
    V = np.asarray(V, float)
    L = tpl.landmarks()
    N = trimesh.Trimesh(V, T, process=False).vertex_normals
    z = np.nanmean(L[[EAR_L, EAR_R], 2])
    down = (V[:, 1] < L[CHIN, 1] + ABOVE_CHIN) & ((N[:, 1] < -0.25) | (V[:, 1] < L[CHIN, 1] - 0.004))
    return reg["keep"] & down & ~reg["cavity"] & ~reg["mouth"] & (V[:, 2] > z - 0.03)


def to_end(X: np.ndarray, T: np.ndarray, keep: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """Distance of every vertex to the open edge where the template stops on the neck; inf without one."""
    F = T[keep[T].all(1)]
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    u, n = np.unique(e, axis=0, return_counts=True)
    rim = np.unique(u[n == 1])
    rim = rim[zone[rim]]
    return cKDTree(X[rim]).query(X)[0] if len(rim) else np.full(len(X), np.inf)


def hidden_skin(tpl: Template, reg: dict) -> np.ndarray:
    """Template vertices of the neck and the jaw's corners up to the ears: skin, whatever hangs in front of it."""
    V, L = np.asarray(tpl.data["body/verts"], float), tpl.landmarks()
    z = np.nanmean(L[[EAR_L, EAR_R], 2])
    # the jaw's corner lies behind the cheek's outline and can pass for the mouth's lining, which is painted dark
    lining = (reg["cavity"] | reg["mouth"]) & (np.abs(V[:, 0]) < 0.04)
    return (reg["keep"] & (reg["oval_d"] < 0.015) & (V[:, 1] < L[CHIN, 1] + 0.055) & (V[:, 2] > z - 0.05) & ~lining)


def chin_front(tpl: Template, reg: dict) -> np.ndarray:
    """The front of the chin, where a beard shows."""
    y = tpl.data["body/verts"][:, 1] - reg["chin_y"]
    return reg["face"] & (reg["oval_d"] > 0.002) & (y < 0.022)


def clean_neck(img: np.ndarray, T: np.ndarray, tri_uv: np.ndarray, X: np.ndarray, zone: np.ndarray,
               chin: np.ndarray | None = None) -> np.ndarray:
    """The head's texture (0-1) without hair colour and dark seams in the zone: what is far from the zone's own usual
    tone takes the tone round about. A beard stays: it is that usual tone, or the `chin` (vertices) is much darker
    than the neck as well."""
    size = img.shape[0]
    use = np.nonzero(zone[T].all(1))[0]
    if len(use) < 20:
        return img
    tid, bary = rasterize(tri_uv[use], size)
    iy, ix = np.nonzero(tid >= 0)
    c = img[iy, ix].astype(float)
    P = np.einsum("ij,ijk->ik", bary[iy, ix].astype(float), X[T[use][tid[iy, ix]]])
    log = np.log(c + 0.03)
    usual = np.median(log, 0)
    good = np.abs(log - usual).max(1) < 0.3
    if good.mean() < 0.25:
        return img
    if chin is not None and (front := np.nonzero(chin[T].all(1))[0]).size:
        seen = rasterize(tri_uv[front], size)[0] >= 0
        if seen.any() and (usual - np.median(np.log(img[seen] + 0.03), 0)).mean() > BEARD:
            return img
    some = np.nonzero(good)[0][:: max(1, int(good.sum()) // 6000)]
    far, j = cKDTree(P[some]).query(P, k=min(60, len(some)))
    w = 1 / (far + 0.006) ** 2
    tone = np.einsum("ij,ijk->ik", w, log[some][j]) / w.sum(1, keepdims=True)
    a = np.clip((np.abs(log - tone).max(1) - 0.03) / 0.08, 0, 1)[:, None]
    out = img.copy()
    out[iy, ix] = np.exp(log * (1 - a) + tone * a) - 0.03
    return out.clip(0, 1)


def spare(X: np.ndarray, T: np.ndarray, tpl: Template, reg: dict, zone: np.ndarray, statue: trimesh.Trimesh,
          hair_at=None) -> np.ndarray:
    """Template vertices below chin and ears that are not needed: the sides and the back of the neck, where the
    statue has its own, and what has no skin of the statue to lie on (it hung between the neck and the hair)."""
    V = tpl.data["body/verts"]
    y, back = V[:, 1] - reg["chin_y"], np.nanmean(tpl.landmarks()[[EAR_L, EAR_R], 2]) + 0.02
    behind = (y < 0.045) & (V[:, 2] < back) & (reg["oval_d"] < -0.006)          # the jaw's corner, under the ear
    low = np.nonzero(reg["keep"] & ((y < -0.004) | behind))[0]
    c, dist, tri = trimesh.proximity.closest_point(statue, X[low])
    N = trimesh.Trimesh(X, T[reg["keep"][T].all(1)], process=False).vertex_normals[low]
    lies = zone[low] & (dist < REACH) & ((N * statue.face_normals[tri]).sum(1) > 0.3)
    if hair_at is not None:
        lies &= ~hair_at(c)
    out = np.zeros(len(X), bool)
    out[low[~lies]] = True
    return out


def settle(X: np.ndarray, T: np.ndarray, zone: np.ndarray, reg: dict, statue: trimesh.Trimesh, hair_at=None
           ) -> np.ndarray:
    """Fitted vertices with the zone on the statue's skin, moved evenly so that the template's clean shape stays, and
    with what sticks out of the statue beside the face (the template's ears) taken in. The face itself does not move."""
    X = np.asarray(X, float)
    keep = reg["keep"]
    body = trimesh.Trimesh(X, T[keep[T].all(1)], process=False)
    N = body.vertex_normals
    at = np.nonzero(keep & (zone | (reg["oval_d"] < -0.004)))[0]
    c, dist, tri = trimesh.proximity.closest_point(statue, X[at])
    n = statue.face_normals[tri]
    hair = hair_at(c) if hair_at else np.zeros(len(at), bool)
    d = np.zeros_like(X)
    know = np.zeros(len(X))
    on = zone[at] & (dist < REACH) & ((N[at] * n).sum(1) > 0.3) & ~hair
    know[at[on]] = 1.0
    d[at[on]] = c[on] - X[at[on]]
    fixed = keep & ~zone
    e = body.edges_unique
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(X),) * 2)
    A = (A + A.T).tocsr()
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    free = np.nonzero(zone)[0]
    if len(free) and know[free].sum() > 10:
        M = sp.diags(know + 1e6 * fixed + 1e-4) + STIFF * (L + 0.5 * (L @ L))
        M = M.tocsr()[free][:, free]                  # what lies beyond the zone stays where it is: zero there
        d[free] = np.column_stack([spsolve(M.tocsc(), know[free] * d[free, k]) for k in range(3)])
    d[~zone] = 0
    out = X + d
    end = to_end(out, T, keep, zone)
    # flush with the neck towards its end, or it stood there like a collar
    i = np.nonzero(keep & zone & (end < FLUSH))[0]
    if len(i):
        there, away, tri = trimesh.proximity.closest_point(statue, out[i])
        w = (1 - np.clip(end[i] / FLUSH, 0, 1)) * (away < REACH) * ((N[i] * statue.face_normals[tri]).sum(1) > 0.3)
        out[i] += np.minimum(1, 2 * w)[:, None] * (there - out[i])
    down = END_DIVE * (1 - np.clip(end / (0.6 * END), 0, 1))
    out[zone] -= (down[:, None] * N)[zone]
    # measured on the statue itself: where the skins were apart, the end stood off the neck like a lip
    i = np.nonzero(keep & zone & (down > 0))[0]
    if len(i):
        there, away, tri = trimesh.proximity.closest_point(statue, out[i])
        up = statue.face_normals[tri]
        facing = (away < REACH) & ((N[i] * up).sum(1) > 0.3)       # not the inside of a neck with walls
        off = ((out[i] - there) * up).sum(1) + down[i]
        out[i] -= (np.where(facing, off.clip(0), 0) * (down[i] / END_DIVE))[:, None] * up
    beside = ~zone[at] & (((X[at] - c) * n).sum(1) > -TUCK) & (dist < 0.05)
    i = at[beside]
    if len(i):                                        # not where face and jaw end: there the statue goes under them
        front = X[keep & (zone | (reg["oval_d"] > 0))]
        w = np.clip((cKDTree(front).query(X[i])[0] - TUCK_FROM[0]) / (TUCK_FROM[1] - TUCK_FROM[0]), 0, 1)[:, None]
        out[i] += w * (c[beside] - TUCK * n[beside] - X[i])
    return out
