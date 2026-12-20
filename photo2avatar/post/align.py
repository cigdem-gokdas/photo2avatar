"""Where the photo meets the mesh: an orthographic front projection fitted to the cut-out's silhouette.

Mesh coordinates are glTF's: x right, y up, the camera looks down -z (the face points to +z).
Pixels are those of prep's person.png.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage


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
        self.rbf = RBFInterpolator(self.src, d, kernel="thin_plate_spline", smoothing=1.0)
        self.center = self.src.mean(0)
        self.radius = float(np.max(np.linalg.norm(self.src - self.center, axis=1)))
        self.fade = fade * 2 * self.radius
        self.shift = np.linalg.norm(d, axis=1)

    def weight(self, uv: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(uv - self.center, axis=1) - self.radius
        t = np.clip(1 - r / self.fade, 0, 1)
        return t * t * (3 - 2 * t)

    def px(self, P: np.ndarray) -> np.ndarray:
        uv = self.proj.px(P)
        w = self.weight(uv)
        near = w > 0
        if near.any():
            uv[near] += w[near, None] * self.rbf(uv[near])
        return uv
