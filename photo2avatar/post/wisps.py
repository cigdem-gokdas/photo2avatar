"""Loose strands of hair: image-to-3D models turn a wisp into a stick or a hook of a centimetre, which looks like a twig
in the hair. Whatever is too thin to be a lock is laid back onto the hair it grew from."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import trimesh
from scipy import ndimage
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HAIR = 1                     # prep part label
PITCH = 0.0025               # m, grid
THIN = 0.0055                # m: half the thickness a lock has at least
MOVED = (0.002, 0.004)       # m outside what is thick enough: starts to move, moves all the way
HANGS = 0.35                 # m below the nape
MOST = 0.25                  # of the hair
STANDS_OUT = 0.008           # m
FAR = 0.018                  # m a strand is laid back at most; what reaches further out is left alone altogether


def solid_grid(mesh: trimesh.Trimesh, lo: np.ndarray, shape: tuple) -> np.ndarray:
    """Which grid points lie inside the surface, by the crossings along z."""
    X, Y = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    # a hair's breadth aside: a ray right through an edge counts it twice or not at all
    o = np.c_[lo[0] + X.ravel() * PITCH + 1.37e-5, lo[1] + Y.ravel() * PITCH + 2.71e-5,
              np.full(X.size, mesh.bounds[0, 2] - 0.01)]
    loc, ray, tri = mesh.ray.intersects_location(o, np.tile([0.0, 0.0, 1.0], (len(o), 1)), multiple_hits=True)
    # +1 going in, -1 coming out; inside wherever more surfaces were entered than left
    step = -np.sign(mesh.face_normals[tri][:, 2]).astype(int)
    k = np.ceil((loc[:, 2] - lo[2]) / PITCH).astype(int).clip(0, shape[2])
    count = np.zeros((X.size, shape[2] + 1), np.int16)
    np.add.at(count, (ray, k), step)
    inside = (count.cumsum(1)[:, :-1] > 0).reshape(shape)
    return ndimage.uniform_filter(inside.astype(np.float32), (3, 3, 1)) > 0.5         # single columns that failed


def hanging(V: np.ndarray, top: float, cx: float, half: float) -> np.ndarray:
    """Points of long hair that hangs down the back below `top`: what stands out behind the back beside it."""
    out = np.zeros(len(V), bool)
    x = np.abs(V[:, 0] - cx)
    for y in np.arange(top, top - HANGS, -0.01):
        row = np.abs(V[:, 1] - y) < 0.01
        beside = row & (x > 1.4 * half) & (x < 2.2 * half)
        if beside.sum() < 8:
            break
        back = np.percentile(V[beside, 2], 3)                    # the shoulder blades, furthest back
        here = row & (V[:, 1] <= top) & (x < 1.4 * half) & (V[:, 2] < back - STANDS_OUT)
        if not here.any():
            break
        out |= here
    return out


def lay_strands(mesh: trimesh.Trimesh, parts: np.ndarray, proj) -> tuple[trimesh.Trimesh, int]:
    """The mesh with thin hair laid back, and how many vertices moved."""
    V = np.asarray(mesh.vertices, float)
    H, W = parts.shape
    # strands stick out over the outline: a little round the labelled hair counts, but nothing of the face
    near = ndimage.binary_dilation(parts == HAIR, iterations=max(1, H // 48)) & np.isin(parts, (0, HAIR))
    uv = np.round(proj.px(V)).astype(int)
    hair = near[uv[:, 1].clip(0, H - 1), uv[:, 0].clip(0, W - 1)]
    if hair.sum() < 100:
        return mesh, 0
    lo, hi = V.min(0) - 0.02, V.max(0) + 0.02
    lo[1], hi[1] = max(lo[1], V[hair, 1].min() - 0.05), V[hair, 1].max() + 0.02
    shape = tuple(np.ceil((hi - lo) / PITCH).astype(int) + 1)
    inside = solid_grid(mesh, lo, shape)
    # generated busts are often hollow: their walls are no strands
    for k in range(shape[1]):
        inside[:, k] = ndimage.binary_fill_holes(inside[:, k])
    core = ndimage.distance_transform_edt(inside, sampling=PITCH) > THIN
    if not core.any():
        return mesh, 0
    out = ndimage.distance_transform_edt(~core, sampling=PITCH)
    thick = out <= THIN + 0.5 * PITCH
    away, at = ndimage.distance_transform_edt(~thick, sampling=PITCH, return_indices=True)
    i = np.nonzero(hair)[0]
    g = np.round((V[i] - lo) / PITCH).astype(int).clip(0, np.array(shape) - 1).T
    d = away[tuple(g)]
    w = np.clip((d - MOVED[0]) / (MOVED[1] - MOVED[0]), 0, 1)
    to = lo + np.stack([a[tuple(g)] for a in at], 1) * PITCH
    go = np.zeros(len(V), bool)
    go[i[w > 0]] = True
    e = mesh.edges_unique[go[mesh.edges_unique].all(1)]
    _, piece = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2), False)
    reach = np.zeros(piece.max() + 1)
    np.maximum.at(reach, piece[i], d)
    go = (w > 0) & (reach[piece[i]] < FAR)
    if not go.any() or go.mean() > MOST:              # not strands then, but the hair itself or a shell
        return mesh, 0
    i, w, to = i[go], w[go], to[go]
    # a grid's corners would show: targets are averaged over their neighbourhood
    _, j = cKDTree(V[i]).query(V[i], k=min(12, len(i)))
    to = to[j].reshape(len(i), -1, 3).mean(1)
    Vn = V.copy()
    Vn[i] += w[:, None] * (to - V[i])
    # what was moved, evened out: neighbours went to different places and stood up in spikes
    e = mesh.edges_unique
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(V),) * 2)
    A = A.tocsr()[i]
    n = np.maximum(np.asarray(A.sum(1)), 1)
    for _ in range(8):
        Vn[i] += 0.6 * w[:, None] * ((A @ Vn) / n - Vn[i])
    return trimesh.Trimesh(Vn, mesh.faces, process=False), int(len(i))
