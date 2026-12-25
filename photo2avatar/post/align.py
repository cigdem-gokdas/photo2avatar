"""Where the photo meets the mesh: an orthographic front projection fitted to the cut-out's silhouette.

Mesh coordinates are glTF's: x right, y up, the camera looks down -z (the face points to +z).
Pixels are those of prep's person.png.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import Delaunay, cKDTree


@dataclass
class Projection:
    s: float          # pixels per mesh unit
    cx: float         # pixel of x = 0
    cy: float         # pixel of y = 0
    iou: float = 0.0  # silhouette agreement of the fit

    def px(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, float)
        return np.c_[self.cx + self.s * P[:, 0], self.cy - self.s * P[:, 1]]

    def unproject(self, uv: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, float)
        return np.c_[(uv[:, 0] - self.cx) / self.s, (self.cy - uv[:, 1]) / self.s]

    def after(self, k: float, t: np.ndarray) -> Projection:
        """The same projection for points moved by P' = k P + t."""
        return Projection(self.s / k, self.cx - self.s * t[0] / k, self.cy + self.s * t[1] / k, self.iou)

    def to_dict(self) -> dict:
        return asdict(self)


def silhouette(P: np.ndarray, proj: Projection, shape: tuple[int, int], step: float = 1.0) -> np.ndarray:
    """Front silhouette of a dense point set (mesh vertices), rasterised at `shape` (pixels / step)."""
    H, W = shape
    uv = proj.px(P) / step
    i = np.round(uv).astype(int)
    ok = (i[:, 0] >= 0) & (i[:, 0] < W) & (i[:, 1] >= 0) & (i[:, 1] < H)
    m = np.zeros((H, W), bool)
    m[i[ok, 1], i[ok, 0]] = True
    m = ndimage.binary_closing(m, iterations=2)
    return ndimage.binary_fill_holes(m)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def fit_projection(verts: np.ndarray, alpha: np.ndarray, work: int = 384) -> Projection:
    """Scale + offset that best overlays the mesh's front silhouette on alpha > 0.5."""
    H, W = alpha.shape
    step = max(H, W) / work
    target = ndimage.zoom(alpha > 0.5, 1 / step, order=0)
    ys, xs = np.nonzero(alpha > 0.5)
    lo, hi = verts.min(0), verts.max(0)
    s = (ys.max() - ys.min()) / (hi[1] - lo[1])
    best = Projection(s, (xs.min() + xs.max()) / 2 - s * (lo[0] + hi[0]) / 2,
                      (ys.min() + ys.max()) / 2 + s * (lo[1] + hi[1]) / 2)
    sub = verts[:: max(1, len(verts) // 300000)]
    best.iou = iou(silhouette(sub, best, target.shape, step), target)
    # coarse-to-fine search over scale and shift
    for ds, dp in ((0.04, 8.0), (0.015, 3.0), (0.005, 1.0)):
        improved = True
        while improved:
            improved = False
            for kd in (-ds, 0.0, ds):
                for dx in (-dp, 0.0, dp):
                    for dy in (-dp, 0.0, dp):
                        if kd == dx == dy == 0:
                            continue
                        c = Projection(best.s * (1 + kd), best.cx + dx, best.cy + dy)
                        c.iou = iou(silhouette(sub, c, target.shape, step), target)
                        if c.iou > best.iou + 1e-4:
                            best, improved = c, True
    return best


def landmarks_3d(mesh, uv: np.ndarray, proj: Projection) -> np.ndarray:
    """Front-ray hits for pixel positions (NaN where the ray misses)."""
    xy = proj.unproject(uv)
    z0 = mesh.bounds[1, 2] + 1.0
    origins = np.c_[xy, np.full(len(xy), z0)]
    dirs = np.tile([0.0, 0.0, -1.0], (len(xy), 1))
    loc, idx_ray, _ = mesh.ray.intersects_location(origins, dirs, multiple_hits=False)
    out = np.full((len(xy), 3), np.nan)
    out[idx_ray] = loc
    return out


# MediaPipe eye contours + irises. On a clay render the lids are guessed (there is no painted iris), so each
# eye only gets its mean displacement: it moves as a whole instead of being squashed into a slit.
EYE_GROUPS = [
    [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 468, 469, 470, 471, 472],
    [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 473, 474, 475, 476, 477],
]


# the face's outline, chin to temples; above the brows it follows the hairline, which clay does not show
OUTLINE_LOW = [356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
               234, 127]
OUTLINE_HIGH = [10, 338, 297, 332, 284, 251, 389, 162, 21, 54, 103, 67, 109]


def outline_shift(src: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Displacements with the outline's made believable. A detector slides its outline points along the outline,
    and guesses the upper ones: taken at their word they pulled temples in and the hair off the cheeks. The
    outline moves with the features inside it (an affine map), and beyond that only squarely in or out."""
    out = d.copy()
    n = len(d)
    if n < 468:
        return out
    inner = np.setdiff1d(np.arange(468), OUTLINE_LOW + OUTLINE_HIGH)
    A = np.c_[src, np.ones(n)]
    M, *_ = np.linalg.lstsq(A[inner], d[inner], rcond=None)
    base = A @ M
    out[OUTLINE_HIGH] = base[OUTLINE_HIGH]
    c = src[inner].mean(0)
    v = src[OUTLINE_LOW] - c
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    more = ((d - base)[OUTLINE_LOW] * v).sum(1)
    near_top = np.clip((src[OUTLINE_LOW, 1] - src[[127, 356], 1].mean()) / (0.25 * np.ptp(src[:, 1]) + 1e-9), 0, 1)
    out[OUTLINE_LOW] = base[OUTLINE_LOW] + (more * near_top)[:, None] * v
    return out


class FaceWarp:
    """Projection plus a local 2D correction that moves the geometry's facial features onto the photo's.

    The generated mesh rarely puts eyes and mouth exactly where the photo has them (5-20 px at 1024²); without
    this the texture paints the eyes beside the eye sockets. Displacements are known at the 478 landmarks
    found on a clay render of the mesh and fade out within `fade` face-widths outside the face.
    """

    def __init__(self, proj: Projection, geo_px: np.ndarray, photo_px: np.ndarray, fade: float = 0.6):
        from scipy.interpolate import RBFInterpolator

        self.proj = proj
        self.src = np.asarray(geo_px, float)
        d = np.asarray(photo_px, float) - self.src
        for g in EYE_GROUPS:
            d[g] = d[g].mean(0)
        d = outline_shift(self.src, d)
        self.rbf = RBFInterpolator(self.src, d, kernel="thin_plate_spline", smoothing=1.0)
        self.moved = d
        self.hull = Delaunay(self.src)
        rim = self.src[self.hull.convex_hull]             # the convex outline, densely
        t = np.linspace(0, 1, 9)[None, :, None]
        self.hull_pts = (rim[:, :1] * (1 - t) + rim[:, 1:] * t).reshape(-1, 2)
        self.hull_tree = cKDTree(self.hull_pts)
        self.center = self.src.mean(0)
        self.radius = float(np.max(np.linalg.norm(self.src - self.center, axis=1)))
        self.fade = fade * 2 * self.radius
        self.shift = np.linalg.norm(d, axis=1)

    def weight(self, uv: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(uv - self.center, axis=1) - self.radius
        t = np.clip(1 - r / self.fade, 0, 1)
        return t * t * (3 - 2 * t)

    def shift_at(self, uv: np.ndarray) -> np.ndarray:
        """The spline among the landmarks; outside them it runs away and folds the hair beside the face over
        itself, so there it passes into a plain weighted mean of the landmarks' displacements."""
        out = self.rbf(uv)
        far, _ = self.hull_tree.query(uv)
        far[self.hull.find_simplex(uv) >= 0] = 0
        t = np.clip(far / (0.35 * self.radius), 0, 1)
        t = (t * t * (3 - 2 * t))[:, None]
        away = np.nonzero(far > 0)[0]
        for part in np.array_split(away, max(1, len(away) // 20000)):
            if not len(part):
                continue
            d2 = ((uv[part, None] - self.src[None, ::3]) ** 2).sum(-1)
            w = 1 / (d2 + (0.3 * self.radius) ** 2) ** 2
            mean = w @ self.moved[::3] / w.sum(1, keepdims=True)
            out[part] += t[part] * (mean - out[part])
        return out

    def px(self, P: np.ndarray) -> np.ndarray:
        uv = self.proj.px(P)
        w = self.weight(uv)
        near = w > 0
        if near.any():
            uv[near] += w[near, None] * self.shift_at(uv[near])
        return uv


BAND_ROUNDS = 60
DEPTH_MOVE = 0.028           # m a point of the face moves forwards or back at most
PERSONAL = 0.9               # the same for a head fitted to the person's own photo
HUMAN = 0.65                 # share of the relief taken from a well-formed head, the rest from the photo's landmarks


def reshape_face(V: np.ndarray, warp: FaceWarp, lm: np.ndarray, photo: np.ndarray,
                 head: np.ndarray | None = None, faces: np.ndarray | None = None, share: float = HUMAN
                 ) -> np.ndarray:
    """Vertices with the face in the photo's own proportions. The image-to-3D model draws a full body in one go,
    and the face, a few pixels wide there, comes out as somebody else's: too narrow, the nose too long. Squeezing
    the photo onto it (FaceWarp alone) keeps that wrong face; here the statue moves instead, by the same warp.

    warp: statue -> photo; lm: (478, 3) landmarks on the statue, NaN where none; photo: (478, 3) the photo's
    landmarks in pixels, the third column MediaPipe's depth (smaller is nearer); head: the same landmarks on a
    well-formed head (the template), for the relief: generated faces are flat, with little more than half the depth
    from the nose to the jaw's corners, and MediaPipe's depths from one picture fall short as well; share: how much
    of the relief is the head's, all but a little if it was fitted to this very person; faces: the
    triangles, to smooth the band beside the face, which the move squeezes."""
    from scipy.interpolate import RBFInterpolator

    from ..rig.fit import graph_laplacian, umeyama

    proj = warp.proj
    w = warp.weight(proj.px(V))
    near = w > 0
    out = np.array(V, float)
    out[near, :2] = proj.unproject(warp.px(V[near]))
    seen = np.isfinite(lm).all(1)
    seen[468:] = False                                # irises
    if seen.sum() < 100:
        return out
    at = np.c_[proj.unproject(photo[:, :2]), -photo[:, 2] / proj.s]
    z = at[:, 2].copy()
    if head is not None:
        ok = np.isfinite(head).all(1)
        ok[468:] = False
        s, R, t = umeyama(head[ok], at[ok])
        ok[:468] = np.isfinite(head[:468]).all(1)
        z[ok] = share * (s * head[ok] @ R.T + t)[:, 2] + (1 - share) * z[ok]
    use = seen if head is None else seen & ok
    # where the statue's face lies as a whole; its outline often sits on hair, so by the median
    dz = z - lm[:, 2]
    dz = (dz - np.median(dz[use])).clip(-DEPTH_MOVE, DEPTH_MOVE)
    rbf = RBFInterpolator(photo[use, :2], dz[use], kernel="thin_plate_spline", smoothing=30.0)
    hull = Delaunay(photo[use, :2])
    rim = photo[use, :2][np.unique(hull.convex_hull)]
    uv = proj.px(out[near])
    far, i = cKDTree(rim).query(uv)
    outside = hull.find_simplex(uv) < 0
    far = np.where(outside, far, 0.0)
    held = np.where(outside[:, None], 0.0, rbf(uv)[:, None])[:, 0]
    if outside.any():                                 # on beyond the outline, evenly, and fading into the hair
        d2 = ((uv[outside, None] - rim[None]) ** 2).sum(-1)
        k = 1 / (d2 + (0.1 * warp.radius) ** 2) ** 2
        held[outside] = k @ rbf(rim) / k.sum(1)
    t = np.clip(1 - far / (0.6 * warp.radius), 0, 1)
    fade = t * t * (3 - 2 * t)
    front = np.nanmin(lm[use, 2]) - 0.02              # the back of the head stays
    deep = ((out[near, 2] - front) / 0.09 + 1).clip(0, 1)     # over three times the largest move: nothing folds
    fade *= deep * deep * (3 - 2 * deep)
    out[near, 2] += fade * held.clip(-DEPTH_MOVE, DEPTH_MOVE)
    if faces is not None:
        # round the outline, a little inside it (the template covers the face itself) and further outside
        inner, _ = cKDTree(rim).query(uv)
        band = np.where(outside, 1 - inner / (0.45 * warp.radius), 1 - inner / (0.12 * warp.radius)).clip(0, 1)
        middle, tall = (rim[:, 1].min() + rim[:, 1].max()) / 2, 0.55 * np.ptp(rim[:, 1])
        soft = np.zeros(len(V))
        soft[near] = np.minimum(2 * band, 1) * deep * (np.abs(uv[:, 1] - middle) < tall)
        on = np.nonzero(soft > 0)[0]
        L = graph_laplacian(len(V), np.asarray(faces))[on]
        deg = np.maximum(np.asarray(L[np.arange(len(on)), on]).ravel(), 1)
        for _ in range(BAND_ROUNDS):
            for k in (0.5, -0.51):
                out[on] -= k * (soft[on] / deg)[:, None] * (L @ out)
    return out


FOLDED = 0.2                 # cosine between a triangle's normal before and after a move, below which it folded
UNFOLD_R = (0.003, 0.004, 0.005, 0.006, 0.008)     # m over which a move is evened out, round by round


def folded(before: np.ndarray, after: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Triangles that a move turned over, stood on edge or squeezed to nothing."""
    def cross(V):
        return np.cross(V[faces[:, 1]] - V[faces[:, 0]], V[faces[:, 2]] - V[faces[:, 0]])

    a, b = cross(before), cross(after)
    size = np.linalg.norm(a, axis=1)
    turn = (a * b).sum(1) / (size * np.linalg.norm(b, axis=1) + 1e-18)
    return (size > 1e-12) & ((turn < FOLDED) | (np.linalg.norm(b, axis=1) < 0.05 * size))


def inside_face(uv: np.ndarray, photo: np.ndarray, share: float = 0.85) -> np.ndarray:
    """Which pixel positions lie well inside the face's outline (the hull of the landmarks, drawn in to `share`)."""
    px = photo[:468, :2]
    mid = (px.min(0) + px.max(0)) / 2
    return Delaunay(mid + share * (px - mid)).find_simplex(uv) >= 0


UNFOLD_REACH = 0.08          # m from the front of the face: further off, locks lie over a shoulder and must not sink in


def unfold(before: np.ndarray, after: np.ndarray, faces: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    """`after` with the move evened out where it folded the surface: beside the face, skin that follows the photo
    lies a few millimetres under hair that does not, and the triangles between them crumpled at the temples. Points
    are averaged by their distance in space: along the mesh, slivers turned over and made more folds than there were.
    keep: vertices that stay where the move put them (the front of the face: its relief is the likeness); then only
    folds within UNFOLD_REACH of them are evened out."""
    from ..rig.fit import sstep

    F = np.asarray(faces)
    before, move = np.asarray(before, float), np.asarray(after, float) - before
    free = np.ones(len(F), bool)
    if keep is not None and keep.any():
        near = cKDTree(before[keep] + move[keep]).query(before + move, distance_upper_bound=UNFOLD_REACH)[0]
        free = ~keep[F].any(1) & np.isfinite(near)[F].any(1)
    _, some = np.unique(np.floor(before / 0.002).astype(np.int64), axis=0, return_index=True)
    tree = cKDTree(before[some])
    least, best = np.inf, move
    for r in (*UNFOLD_R, None):
        bad = folded(before, before + move, F) & free
        if bad.sum() < least:
            least, best = bad.sum(), move.copy()
        if r is None or not bad.any():
            break
        d = cKDTree(before[F[bad]].mean(1)).query(before, distance_upper_bound=3 * r)[0]
        w = 1 - sstep(r, 3 * r, np.where(np.isfinite(d), d, 3 * r))
        if keep is not None:
            w[keep] = 0
        on = np.nonzero(w > 0)[0]
        d, j = tree.query(before[on], k=48, distance_upper_bound=2.5 * r)
        g = np.where(np.isfinite(d), np.exp(-0.5 * (np.where(np.isfinite(d), d, 0) / r) ** 2), 0)
        g[:, 0] += 1e-9
        there = np.r_[move[some], np.zeros((1, 3))][j]
        move[on] += w[on, None] * ((g[..., None] * there).sum(1) / g.sum(1)[:, None] - move[on])
    return before + best


OUTLINE_MOVE = 0.03          # m the head's outline moves in or out at most


def _spans(mask: np.ndarray, rows: np.ndarray, c: float, gap: int) -> np.ndarray:
    """(n, 2) left and right end, in each row, of the run through column c; small gaps count as filled."""
    out = np.full((len(rows), 2), np.nan)
    for k, y in enumerate(rows):
        x = np.nonzero(mask[y])[0]
        if not len(x):
            continue
        cut = np.nonzero(np.diff(x) > gap)[0]
        for a, b in zip(np.r_[0, cut + 1], np.r_[cut, len(x) - 1], strict=True):
            if x[a] <= c <= x[b]:
                out[k] = x[a], x[b] + 1
    return out


def match_outline(V: np.ndarray, faces: np.ndarray, proj: Projection, alpha: np.ndarray, photo: np.ndarray
                  ) -> np.ndarray:
    """Vertices with the head as wide, row by row, as the person's cut-out in the photo, from the mouth up: the
    generated skull narrows too much above the brows, and hair lies flatter than it does. The face itself, already
    in place, stays; the rows over it scale as a whole.

    alpha: (h, w) 0-1 cut-out; photo: (478, 2+) landmarks in pixels."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import gaussian_filter1d

    px = photo[:468, :2]
    top, low, mouth = px[10, 1], px[152, 1], px[0, 1]
    tall = low - top
    c = float(px[[10, 168, 4], 0].mean())
    uv = proj.px(V)
    head = (uv[:, 1] < mouth + 0.3 * tall) & (np.abs(uv[:, 0] - c) < 1.5 * tall)
    if head.sum() < 50:
        return V
    h, w = alpha.shape
    im = Image.new("L", (w, h))
    draw = ImageDraw.Draw(im)
    for tri in uv[faces[head[faces].any(1)]]:
        draw.polygon([tuple(p) for p in tri], fill=1)
    statue = np.asarray(im) > 0
    first = max(int(np.floor(uv[head, 1].min())), 0)
    rows = np.arange(first, min(int(mouth), h))
    if len(rows) < 10:
        return V
    gap = max(2, int(0.03 * tall))
    a, b = _spans(alpha > 0.5, rows, c, gap), _spans(statue, rows, c, gap)
    d = a - b
    most = OUTLINE_MOVE * proj.s
    # the dome's last rows are nearly flat: there a pixel up or down is many sideways
    good = np.isfinite(d).all(1) & (rows > first + 0.12 * tall) & (a[:, 0] > 1) & (a[:, 1] < w - 1)
    if good.sum() < 0.3 * len(rows):
        return V
    d = np.clip(d, -most, most)
    out = np.array(V, float)
    near = np.nonzero(head)[0]
    y, x = uv[near, 1], uv[near, 0] - c
    fade = np.clip((mouth - y) / (0.25 * tall), 0, 1)
    fade = fade * fade * (3 - 2 * fade)
    for side, sign in ((0, -1), (1, 1)):
        dx = gaussian_filter1d(np.interp(rows, rows[good], d[good, side]), 0.06 * tall)
        edge = gaussian_filter1d(np.interp(rows, rows[good], sign * (b[good, side] - c)), 0.03 * tall)
        # the landmarks' own outline: inside it nothing moves, over the forehead the whole width does
        oval = px[sign * (px[:, 0] - c) > 0.1 * tall]
        inner = np.array([sign * (oval[np.abs(oval[:, 1] - r) < 0.05 * tall, 0] - c).max(initial=0) if sign > 0
                          else (c - oval[np.abs(oval[:, 1] - r) < 0.05 * tall, 0]).max(initial=0) for r in rows])
        inner = gaussian_filter1d(inner * (rows > top + 0.05 * tall), 0.06 * tall)
        E, inn = np.interp(y, rows, edge), np.interp(y, rows, inner)
        inn = np.minimum(inn, 0.8 * E)
        t = np.clip((sign * x - inn) / np.maximum(E - inn, 1), 0, 1)
        out[near, 0] += np.interp(y, rows, dx) * t * fade * (sign * x > 0) / proj.s
    return out
