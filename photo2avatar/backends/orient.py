"""Put a generated mesh into TripoSG's frame: y up, the person looking towards +z, centred, 1.9 units tall.

Every image-to-3D model exports in its own axes. Rather than trusting a table of conventions that can
change with a Space's next revision, each of the 24 axis-aligned rotations is tried: a quick clay render
(numpy point splatting, no Blender) goes through MediaPipe, and the rotation whose face is found upright and
frontal wins.
"""

from __future__ import annotations

import itertools

import numpy as np
from PIL import Image

SIZE = 640
NOSE_TIP, CHIN, FOREHEAD = 1, 152, 10


def rotations() -> list[np.ndarray]:
    """The 24 proper rotations that map axes onto axes."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            R[range(3), perm] = signs
            if np.linalg.det(R) > 0:
                out.append(R)
    return out


def normalise(verts: np.ndarray, R: np.ndarray | None = None) -> np.ndarray:
    v = verts @ (np.eye(3) if R is None else R).T
    lo, hi = v.min(0), v.max(0)
    return (v - (lo + hi) / 2) * (1.9 / (hi - lo).max())


def clay(verts: np.ndarray, normals: np.ndarray, size: int = SIZE, top: float = 0.6, splat: int = 2) -> Image.Image:
    """Orthographic view from +z of the top `top` fraction of the mesh: nearest vertex per pixel, Lambert."""
    y0 = verts[:, 1].max() - top * np.ptp(verts[:, 1])
    keep = verts[:, 1] >= y0
    v, n = verts[keep], normals[keep]
    span = max(np.ptp(v[:, 0]), np.ptp(v[:, 1])) * 1.1
    c = (v[:, :2].max(0) + v[:, :2].min(0)) / 2
    px = ((v[:, 0] - c[0]) / span + 0.5) * (size - 1)
    py = (0.5 - (v[:, 1] - c[1]) / span) * (size - 1)
    ix, iy = np.round(px).astype(int), np.round(py).astype(int)
    ok = (ix >= 0) & (ix < size - splat) & (iy >= 0) & (iy < size - splat) & (n[:, 2] > 0)   # no back faces
    ix, iy, z, n = ix[ok], iy[ok], v[ok, 2], n[ok]
    order = np.argsort(z)                       # nearest (largest z) written last
    light = np.array([0.3, 0.4, 1.0]) / np.linalg.norm([0.3, 0.4, 1.0])
    shade = 60 + 170 * np.clip(n[order] @ light, 0, 1)
    depth = np.full((size, size), -np.inf)
    img = np.full((size, size), 235.0)
    offsets = [(dx, dy) for dx in range(splat) for dy in range(splat)]
    for dx, dy in offsets:                      # splat x splat squares; the nearest one wins
        x, y, zz = ix[order] + dx, iy[order] + dy, z[order]
        np.maximum.at(depth, (y, x), zz)
    for dx, dy in offsets:
        x, y, zz = ix[order] + dx, iy[order] + dy, z[order]
        front = zz >= depth[y, x] - 1e-9
        img[y[front], x[front]] = shade[front]
    return Image.fromarray(img.astype(np.uint8)).convert("RGB")


def face_score(img: Image.Image) -> float:
    """> 0 for an upright, frontal face: 1 - |nose offset| / face width; 0 if none or upside down."""
    from ..prep.face import detect_face

    f = detect_face(img)
    if f is None:
        return 0.0
    p = f.landmarks
    if not p[FOREHEAD, 1] < p[NOSE_TIP, 1] < p[CHIN, 1]:          # image y grows downwards
        return 0.0
    x0, _, x1, _ = f.box
    return max(0.0, 1.0 - 2 * abs(p[NOSE_TIP, 0] - (x0 + x1) / 2) / max(x1 - x0, 1e-6))


def find_rotation(mesh, max_points: int = 1_500_000) -> tuple[np.ndarray, float]:
    """The rotation of `mesh` (trimesh) into TripoSG's frame, and its face score."""
    v, n = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)
    # splats about as wide as the mesh's edges on screen (the face fills ~60% of the image height)
    edge_px = np.median(mesh.edges_unique_length) / np.ptp(v, axis=0).max() * 1.9 / (0.6 * 1.9 * 1.1) * SIZE
    splat = int(np.clip(np.ceil(edge_px * 1.2), 2, 12))
    if len(v) > max_points:
        i = np.random.default_rng(0).choice(len(v), max_points, replace=False)
        v, n = v[i], n[i]
    best, best_score = np.eye(3), 0.0
    for R in rotations():
        s = face_score(clay(normalise(v, R), n @ R.T, splat=splat))
        if s > best_score:
            best, best_score = R, s
    return best, best_score
