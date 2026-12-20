"""Texture for the fitted template head, read off the statue's texture, plus the eye colour."""

from __future__ import annotations

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from ..post.texture import bilinear, smoothstep

MOUTH_RGB = np.array([0.32, 0.12, 0.11])
RAY_OFFSET_M = 0.004


def rasterize(tri_uv: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Texel -> (triangle, barycentric) for UV triangles (v up). Triangles with NaN UVs are skipped."""
    tri = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 3), np.float32)
    px = np.empty_like(tri_uv)
    px[..., 0] = tri_uv[..., 0] * size - 0.5
    px[..., 1] = (1 - tri_uv[..., 1]) * size - 0.5
    for i in np.where(np.isfinite(tri_uv).all((1, 2)))[0]:
        p = px[i]
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, size - 1), min(y1, size - 1)
        if x1 < x0 or y1 < y0:
            continue
        ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        a, b, c = p
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / d
        w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / d
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        tri[ys[inside], xs[inside]] = i
        bary[ys[inside], xs[inside]] = np.stack([w0, w1, w2], -1)[inside]
    return tri, bary


def statue_texture(statue: trimesh.Trimesh) -> np.ndarray:
    img = statue.visual.material.baseColorTexture
    return np.asarray(img.convert("RGB"), np.float32) / 255


def head_texture(X: np.ndarray, tris: np.ndarray, tri_uv: np.ndarray, statue: trimesh.Trimesh,
                 mouth: np.ndarray, eyes: np.ndarray | None = None, eye_ring: np.ndarray | None = None,
                 side: np.ndarray | None = None, size: int = 2048) -> np.ndarray:
    """Colour every texel of the fitted head from the statue surface just outside it (rays along -normal).

    mouth: vertices inside the mouth (dark). eyes / eye_ring / side (template x of each vertex): the lids get
    the skin tone of the ring around each eye instead of the statue's painted eye.
    """
    tex_img = statue_texture(statue)
    tid, bary = rasterize(tri_uv, size)
    ok = tid >= 0
    t = tris[tid[ok]]
    b = bary[ok].astype(float)
    P = np.einsum("ij,ijk->ik", b, X[t])
    N = np.einsum("ij,ijk->ik", b, trimesh.Trimesh(X, tris, process=False).vertex_normals[t])
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    loc, ray, hit_tri = statue.ray.intersects_location(P + N * RAY_OFFSET_M, -N, multiple_hits=False)
    near = np.linalg.norm(loc - (P[ray] + N[ray] * RAY_OFFSET_M), axis=1) < 0.03
    loc, ray, hit_tri = loc[near], ray[near], hit_tri[near]
    col = np.full((len(P), 3), np.nan)
    hb = trimesh.triangles.points_to_barycentric(statue.triangles[hit_tri], loc)
    good = np.isfinite(hb).all(1)                    # zero-area triangles give NaN: count them as misses
    hb, hit_tri, ray = hb[good], hit_tri[good], ray[good]
    huv = np.einsum("ij,ijk->ik", hb, statue.visual.uv[statue.faces[hit_tri]])
    H, W = tex_img.shape[:2]
    col[ray] = bilinear(tex_img, np.c_[huv[:, 0] * W, (1 - huv[:, 1]) * H])
    miss = ~np.isfinite(col[:, 0])
    if miss.any():                                   # concave spots: nearest statue vertex instead
        _, vi = cKDTree(statue.vertices).query(P[miss])
        cuv = statue.visual.uv[vi]
        col[miss] = bilinear(tex_img, np.c_[cuv[:, 0] * W, (1 - cuv[:, 1]) * H])
    m = np.einsum("ij,ij->i", b, mouth[t].astype(float))
    col = col * (1 - m[:, None]) + MOUTH_RGB * m[:, None]
    if eyes is not None and eye_ring is not None and side is not None:
        ew = np.einsum("ij,ij->i", b, eyes[t].astype(float))
        rw = np.einsum("ij,ij->i", b, eye_ring[t].astype(float))
        sx = np.einsum("ij,ij->i", b, side[t])
        for half in (sx < 0, sx >= 0):
            ring = half & (rw > 0.99)
            if ring.sum() < 20:
                continue
            skin = np.median(col[ring], 0)
            sel = half & (ew > 0)
            col[sel] = col[sel] * (1 - ew[sel, None]) + skin * ew[sel, None]
    tex = np.zeros((size, size, 3), np.float32)
    tex[ok] = col
    _, (iy, ix) = ndimage.distance_transform_edt(~ok, return_indices=True)
    return tex[iy, ix].clip(0, 1)


def iris_rgb(person_rgba: np.ndarray, landmarks_px: np.ndarray) -> np.ndarray | None:
    """Median iris colour from the photo (MediaPipe iris landmarks 468-477), None if they are missing."""
    out = []
    for c, ring in ((468, range(469, 473)), (473, range(474, 478))):
        centre = landmarks_px[c, :2]
        r = np.mean(np.linalg.norm(landmarks_px[list(ring), :2] - centre, axis=1))
        if not np.isfinite(r) or r < 2:
            continue
        H, W = person_rgba.shape[:2]
        ys, xs = np.mgrid[0:H, 0:W]
        d = np.hypot(xs - centre[0], ys - centre[1]) / r
        px = person_rgba[(d > 0.35) & (d < 0.85)][:, :3]
        lum = px.mean(1)
        px = px[(lum > np.percentile(lum, 15)) & (lum < np.percentile(lum, 85))]
        if len(px):
            out.append(np.median(px, 0))
    return np.mean(out, 0) if out else None


def pick_eye_texture(iris: np.ndarray | None, candidates: dict[str, np.ndarray]) -> str:
    """Closest MPFB eye texture by iris colour (chroma first, then brightness); 'brown' without a photo iris."""
    if iris is None:
        return "brown" if "brown" in candidates else sorted(candidates)[0]

    def key(c):
        c = np.asarray(c, float) + 1e-3
        return c / c.sum(), np.log(c.mean())

    pc, pl = key(iris)
    return min(candidates, key=lambda n: np.linalg.norm(key(candidates[n])[0] - pc) * 4
               + abs(key(candidates[n])[1] - pl) * 0.5)


def eye_texture_iris(path) -> np.ndarray:
    """Mean iris colour of an MPFB eye texture (two eyes on the diagonal, iris ring around each pupil)."""
    img = np.asarray(Image.open(path).convert("RGB"), np.float32) / 255
    H, W = img.shape[:2]
    ys, xs = np.mgrid[0:H, 0:W]
    vals = []
    for cx, cy in ((0.29, 0.70), (0.70, 0.29)):
        d = np.hypot(xs / W - cx, ys / H - cy)
        vals.append(img[(d > 0.06) & (d < 0.1)])
    return np.median(np.concatenate(vals), 0)


__all__ = ["rasterize", "head_texture", "iris_rgb", "pick_eye_texture", "eye_texture_iris", "smoothstep"]
