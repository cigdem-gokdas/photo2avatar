"""Texture for the fitted template head, read off the statue's texture, plus the eye colour."""

from __future__ import annotations

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from ..post.texture import bilinear, skin_chroma, smoothstep, to_albedo

LIP_LEAST = 0.8                                # of the lips' middle brightness, for their darkest spot
MOUTH_RGB = np.array([0.16, 0.06, 0.06])   # inner lips and mouth: lit by a player, 0.32 read as lipstick
RAY_OFFSET_M = 0.004
MARGIN_PX = 6                # texels outside a UV island that repeat its edge
PHOTO_FACING = (0.3, 0.6)    # n·view: photo colour starts / is full (the rest from the statue's texture)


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


FRINGE = 0.003                # of the texture's width


def paint_skin(statue: trimesh.Trimesh, weight: np.ndarray, ref: np.ndarray, tol=(0.05, 0.18)) -> None:
    """Repaint the statue's texture (in place) with `ref` where `weight` (both per vertex) is set and the colour
    there is not the reference's: `tol` is the difference, in natural log, where that starts and is full."""
    img = statue_texture(statue)
    size = img.shape[0]
    F = np.asarray(statue.faces)
    use = np.nonzero(weight[F].max(1) > 0)[0]
    tid, bary = rasterize(np.asarray(statue.visual.uv)[F[use]], size)
    iy, ix = np.nonzero(tid >= 0)
    t, b = F[use][tid[iy, ix]], bary[iy, ix].astype(float)
    w = np.einsum("ij,ij->i", b, weight[t])
    r = np.einsum("ij,ijk->ik", b, ref[t])
    c = img[iy, ix].astype(float)
    off = np.abs(np.log((c + 0.02) / (r + 0.02))).max(1)
    # and its blurred fringe, too faint to count by itself: left alone it drew a thin line along the cheek
    was = np.zeros((size, size), np.float32)
    was[iy, ix] = smoothstep(*tol, off)
    reach = 2 * max(2, round(FRINGE * size)) + 1
    was = ndimage.uniform_filter(ndimage.maximum_filter(was, reach), max(3, reach // 2))
    a = (w * np.maximum(smoothstep(*tol, off), was[iy, ix]))[:, None]
    img = img.copy()
    img[iy, ix] = c * (1 - a) + r * a
    # the texels just outside an island still held the old colour: a dark dashed line along its seam
    done = np.zeros((size, size), bool)
    done[iy, ix] = a[:, 0] > 0
    if done.any():
        free = rasterize(np.asarray(statue.visual.uv)[F], size)[0] < 0
        far, (ny, nx) = ndimage.distance_transform_edt(free, return_indices=True)
        edge = free & (far <= MARGIN_PX) & done[ny, nx]
        img[edge] = img[ny[edge], nx[edge]]
    out = Image.fromarray((img.clip(0, 1) * 255 + 0.5).astype(np.uint8))
    statue.visual.material.baseColorTexture = out


TONE_NEAR, TONE_FAR = 0.007, 0.045   # m: shades wider than the first are evened towards the average over the second
EVEN_LIGHT, EVEN_HUE = 0.65, 0.85    # share of such a shade taken off, in brightness and in hue
EVEN_MOST = 0.45                     # natural log
EVEN_FADE = (0.005, 0.045)           # m from the head: the statue beside it moves along up to the first, fading out


def even_tone(img: np.ndarray, X: np.ndarray, tris: np.ndarray, tri_uv: np.ndarray, use: np.ndarray,
              hold: np.ndarray | None = None, shell: trimesh.Trimesh | None = None) -> np.ndarray:
    """The head's texture with its skin in one light. The front of the face carries the photo's shadows (beside the
    nose, round the mouth) and the sides one plain tone, so the face looked like a mask put on, though the surface
    is one. Only wide shades go: lines, spots, lips and brows are finer or keep their distance to the skin round them.

    use: (n,) bool, the vertices that show; hold: (n,) 0-1, where nothing may change (a beard);
    shell: the statue's kept surface; its texture moves along beside the head (in place), or a line showed there."""
    size = img.shape[0]
    T = tris[use[tris].all(1)]
    uv = tri_uv[use[tris].all(1)]
    on = np.unique(T)
    if len(on) < 200:
        return img
    at = np.zeros((len(X), 2))
    at[T.ravel()] = uv.reshape(-1, 2)
    soft = ndimage.uniform_filter(img, (5, 5, 1))
    c = np.log(bilinear(soft, np.c_[at[on, 0] * size, (1 - at[on, 1]) * size]) + 0.02)
    P = X[on]
    m = trimesh.Trimesh(X, T, process=False)
    area = np.zeros(len(X))
    np.add.at(area, T.ravel(), np.repeat(m.area_faces / 3, 3))
    free = np.ones(len(on)) if hold is None else 1 - hold[on]
    # skin only: from the middle colour of the face's front, twice, so that hair and lips do not pull it
    front = P[:, 2] > np.percentile(P[:, 2], 60)
    tone = np.median(c[front], 0)
    for _ in range(2):
        near = np.abs(c - tone).max(1) < 0.5
        if near.sum() < 100:
            return img
        tone = np.median(c[near], 0)
    hue = c - c.mean(1, keepdims=True) - (tone - tone.mean())
    skin = 1 - smoothstep(0.4, 0.6, np.abs(c.mean(1) - tone.mean()))
    skin *= 1 - smoothstep(0.12, 0.2, hue[:, 0] - hue[:, 1])         # lips; a shadow's olive or grey is still skin
    skin *= 1 - smoothstep(0.3, 0.45, np.abs(hue).max(1))
    w = skin * area[on] * free
    tree = cKDTree(P)

    def smooth(r, value=None):
        d = tree.sparse_distance_matrix(tree, 2.5 * r, output_type="coo_matrix").tocsr()
        d.data = np.exp(-0.5 * (d.data / r) ** 2)
        d.setdiag(1.0)
        if value is not None:
            return d @ (value * area[on]) / np.maximum(d @ area[on], 1e-12)
        total = d @ w
        return (d @ (c * w[:, None])) / np.maximum(total, 1e-12)[:, None], total

    small, much = smooth(TONE_NEAR)
    wide, _ = smooth(TONE_FAR)
    move = np.where((much > 1e-9)[:, None], wide - small, 0.0)
    light = move.mean(1, keepdims=True)
    lips = smooth(0.003, smoothstep(0.08, 0.16, hue[:, 0] - hue[:, 1]))[:, None]             # they keep their red
    move = (EVEN_LIGHT * light + EVEN_HUE * (1 - lips) * (move - light)).clip(-EVEN_MOST, EVEN_MOST)
    move *= free[:, None]
    every = np.zeros((len(X), 3))
    every[on] = move
    if shell is not None:
        V, F = np.asarray(shell.vertices), np.asarray(shell.faces)
        d, j = tree.query(V, k=8)
        near = 1 / (d + 0.001) ** 2
        there = np.einsum("ij,ijk->ik", near, move[j]) / near.sum(1, keepdims=True)
        there *= smoothstep(EVEN_FADE[1], EVEN_FADE[0], d[:, 0])[:, None]
        F = F[(np.abs(there).max(1) > 1e-4)[F].any(1)]
        if len(F):
            done = shaded(statue_texture(shell), np.asarray(shell.visual.uv)[F], there[F])
            shell.visual.material.baseColorTexture = Image.fromarray((done * 255 + 0.5).astype(np.uint8))
    return shaded(img, uv, every[T])


def shaded(img: np.ndarray, uv: np.ndarray, move: np.ndarray) -> np.ndarray:
    """The texture with triangles (uv: (t, 3, 2)) made lighter or darker by exp(move), (t, 3, 3) per corner."""
    tid, bary = rasterize(uv, img.shape[0])
    ok = tid >= 0
    out = img.astype(float)
    out[ok] = (out[ok] + 0.02) * np.exp(np.einsum("ij,ijk->ik", bary[ok].astype(float), move[tid[ok]])) - 0.02
    if (~ok).any():                                  # the texels beside an island repeat its edge
        far, (iy, ix) = ndimage.distance_transform_edt(~ok, return_indices=True)
        edge = ~ok & (far <= 1.5)
        out[edge] = out[iy[edge], ix[edge]]
    return out.clip(0, 1)


def head_texture(X: np.ndarray, tris: np.ndarray, tri_uv: np.ndarray, statue: trimesh.Trimesh,
                 mouth: np.ndarray, eyes: np.ndarray | None = None, eye_ring: np.ndarray | None = None,
                 side: np.ndarray | None = None, size: int = 2048, photo=None, photo_map=None,
                 alpha: np.ndarray | None = None, grain=None, lips: np.ndarray | None = None) -> np.ndarray:
    """Colour every texel of the fitted head from the statue surface just outside it (rays along -normal).

    mouth: vertices inside the mouth (dark). eyes / eye_ring / side (template x of each vertex): the lids get
    the skin tone of the ring around each eye instead of the statue's painted eye.
    photo (post.texture.PhotoSource) + photo_map (person.png pixels of 3D points) + alpha (person.png alpha):
    where the face looks at the camera and nothing is in front of it, colour comes straight from the
    full-resolution photo instead of the statue's texture atlas (a few pixels per millimetre more).
    grain: brightness factors of skin at 3D points, for the sides the photo does not show: without pores they were wax.
    lips: (n,) 0-1. The photo's closed mouth is a dark line: painted on the lips' edges it opened into black cracks.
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
    if grain is not None:
        front = N[:, 2] > 0.8
        tone = np.median(col[front], 0) if front.any() else np.median(col, 0)
        like = 1 - smoothstep(0.25, 0.45, np.abs(np.log((col + 0.02) / (tone + 0.02))).max(1))
        col = (col * grain(P)[:, None] ** like[:, None]).clip(0, 1)
    if photo is not None and photo_map is not None:
        uvp = photo_map.px(P)
        w = smoothstep(*PHOTO_FACING, N[:, 2])
        cand = np.nonzero(w > 0)[0]
        if len(cand):
            o = P[cand] + N[cand] * RAY_OFFSET_M
            w[cand] *= ~statue.ray.intersects_any(o, np.tile([0.0, 0.0, 1.0], (len(cand), 1)))
        if alpha is not None:
            w *= smoothstep(0.85, 0.98, bilinear(alpha[..., None], uvp)[:, 0])
        sel = w > 0
        pc = photo.sample(uvp[sel])
        pc = to_albedo(pc, skin_chroma(pc)[:, None])
        # the photo's colours to the statue's on average (a gain per channel over the blended area): the
        # statue's texture took them through the image-to-3D model and its own fill, and an unmatched patch
        # showed as a lighter mask round the nose and mouth
        both = w[sel] > 0.3
        if both.sum() > 500:
            gain = np.median(col[sel][both], 0) / np.maximum(np.median(pc[both], 0), 1e-3)
            pc = pc * np.clip(gain, 1 / PHOTO_GAIN_MAX, PHOTO_GAIN_MAX)
        col[sel] = col[sel] * (1 - w[sel, None]) + pc * w[sel, None]
    m = np.einsum("ij,ij->i", b, mouth[t].astype(float))
    if lips is not None:
        w = np.einsum("ij,ij->i", b, lips[t])
        lum = col.mean(1)
        lip = (w > 0.99) & (m == 0)
        if lip.sum() > 50:
            col *= (1 + w * (np.maximum(LIP_LEAST * np.median(lum[lip]) / np.maximum(lum, 1e-3), 1) - 1))[:, None]
        m = smoothstep(0.5, 1.0, m)                  # the lining's dark starts behind the lips' edge, not on it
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


# eye openings (MediaPipe face mesh): the subject's right, then left
EYE_OPENING = ([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
               [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466])


def iris_rgb(image: np.ndarray, landmarks_px: np.ndarray) -> np.ndarray | None:
    """Median iris colour (MediaPipe iris landmarks 468-477), None if the irises are too small to read.

    Only pixels inside both the iris circle and the eye opening count (the circle alone takes in lids, lashes
    and skin, which made every iris a reddish brown), without white of the eye, pupil or highlights."""
    from PIL import ImageDraw

    out = []
    H, W = image.shape[:2]
    for (c, ring), opening in zip(((468, range(469, 473)), (473, range(474, 478))), EYE_OPENING, strict=True):
        centre = landmarks_px[c, :2]
        r = np.mean(np.linalg.norm(landmarks_px[list(ring), :2] - centre, axis=1))
        if not np.isfinite(r) or r < 3:
            continue
        x0, y0 = np.floor(centre - r - 1).astype(int).clip(0)
        x1, y1 = np.minimum(np.ceil(centre + r + 2).astype(int), [W, H])
        if x1 - x0 < 2 or y1 - y0 < 2:          # iris at or past the image border
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        mask = Image.new("L", (x1 - x0, y1 - y0), 0)
        ImageDraw.Draw(mask).polygon([tuple(p) for p in landmarks_px[opening, :2] - [x0, y0]], fill=1)
        inside = (np.hypot(xs + 0.5 - centre[0], ys + 0.5 - centre[1]) < 0.9 * r) & (np.asarray(mask) > 0)
        px = image[y0:y1, x0:x1][inside][:, :3].astype(float)
        if len(px) < 6:
            continue
        mx, mn = px.max(1), px.min(1)
        sat = (mx - mn) / (mx + 1e-6)
        keep = (mx > 0.06) & (mx < 0.92) & ~((sat < 0.12) & (mx > 0.55))
        if keep.sum() >= 4:
            out.append(np.median(px[keep], 0))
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


PHOTO_GAIN_MAX = 1.35                          # at most this much colour correction of the photo on the face
IRIS_CENTRES = ((0.29, 0.70), (0.70, 0.29))   # MPFB eye textures: two eyes on the diagonal (u, v from the top)
IRIS_R, PUPIL_R = 0.112, 0.036                 # iris and pupil radius, in texture widths
IRIS_PHOTO_HUE = 0.5                           # share of the iris hue taken from the photo
IRIS_DARKEN = 0.75                             # the eye shader's gloss and light lift the iris over the photo's


def tone_texture(src, dst, gain, size: int) -> None:
    """Copy of a texture with its colours scaled in linear light (alpha kept)."""
    img = Image.open(src).convert("RGBA")
    if max(img.size) > size:
        img = img.resize((size, size), Image.LANCZOS)
    a = np.asarray(img, np.float64) / 255
    lin = np.where(a[..., :3] <= 0.04045, a[..., :3] / 12.92, ((a[..., :3] + 0.055) / 1.055) ** 2.4)
    lin = (lin * np.asarray(gain)).clip(0, 1)
    a[..., :3] = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    Image.fromarray((a.clip(0, 1) * 255 + 0.5).astype(np.uint8)).save(dst)


def recolour_eye(src, iris: np.ndarray, dst, hue: float = IRIS_PHOTO_HUE) -> np.ndarray:
    """An MPFB eye texture with its iris in the photo's colour: the texture keeps the iris's pattern (its
    light and dark fibres, relative to the iris's median brightness), the photo gives the colour. Returns
    the iris colour used."""
    img = np.asarray(Image.open(src).convert("RGB"), np.float32) / 255
    H, W = img.shape[:2]
    ys, xs = np.mgrid[0:H, 0:W]
    m = np.zeros((H, W), np.float32)
    for cx, cy in IRIS_CENTRES:
        d = np.hypot((xs + 0.5) / W - cx, (ys + 0.5) / H - cy)
        m = np.maximum(m, smoothstep(IRIS_R + 0.006, IRIS_R - 0.006, d) * smoothstep(PUPIL_R, PUPIL_R + 0.01, d))
    Y = np.array([0.2126, 0.7152, 0.0722], np.float32)
    lum = img @ Y
    rel = lum / max(float(np.median(lum[m > 0.9])), 1e-3)
    # `hue`: share taken from `iris`, the rest from the texture's own (by default half
    # of each: the photo's is tinted by skin, lids and blur);
    # brightness the photo's
    c = np.asarray(iris, np.float32) + 1e-3
    own = np.median(img[m > 0.9], 0) + 1e-3
    if own[1] > own[0]:                             # a green or blue pattern under eyes the photo shows reddish
        hue = max(hue, min(hue + 2 * max(float(c[0] / c[1]) - 1, 0), 0.9))
    chroma = hue * c / c.sum() + (1 - hue) * own / own.sum()
    target = np.clip(chroma * IRIS_DARKEN * float(c @ Y) / float(chroma @ Y), 0.02, 1)
    new = np.clip(rel[..., None] * target, 0, 1)
    out = img * (1 - m[..., None]) + new * m[..., None]
    Image.fromarray((out * 255 + 0.5).astype(np.uint8)).save(dst)
    return target


__all__ = ["recolour_eye", "tone_texture", "rasterize", "head_texture", "iris_rgb", "pick_eye_texture",
           "eye_texture_iris", "smoothstep"]
