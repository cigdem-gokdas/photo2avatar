"""A beard in the photo. The part labels call it face, so its hidden sides were painted as bare skin."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .hidden import SKIN_PARTS, to_lab

CHEEKS = ((116, 117, 118, 119, 100, 126, 209, 49, 129, 203, 205, 187, 147, 123),
          (345, 346, 347, 348, 329, 355, 429, 279, 358, 423, 425, 411, 376, 352))
CHIN = (202, 204, 194, 201, 200, 421, 418, 424, 422, 430, 394, 379, 378, 400, 377, 152, 148, 176, 149, 150, 169, 210)
LIPS = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
NOSE_TIP = 2                 # its underside: a moustache starts below
PALER = 8.0                  # Lab: a chin this much less red and yellow than the cheeks has a beard (bare: up to 5) ...
STUBBLY = 1.3                # ... and is this many times rougher: the cheeks may just be rosy
DARKER, ROUGHER = 5.0, 2.0   # ... or one darker and this many times rougher (black and white photos)


def _fill(idx, at: np.ndarray, shape: tuple) -> np.ndarray:
    m = Image.new("L", shape[::-1], 0)
    ImageDraw.Draw(m).polygon([tuple(at[i, :2]) for i in idx], fill=1)
    return np.asarray(m) > 0


def beard_mask(rgba: np.ndarray, parts: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
    """(H, W) the beard's pixels, or None for a bare chin. rgba in [0, 1]; landmarks in pixels."""
    shape = parts.shape
    face = (parts == SKIN_PARTS[-1]) & (rgba[..., 3] > 0.9)
    cheek = (_fill(CHEEKS[0], landmarks, shape) | _fill(CHEEKS[1], landmarks, shape)) & face
    chin = _fill(CHIN, landmarks, shape) & face
    if min(cheek.sum(), chin.sum()) < 30:
        return None
    width = float(np.ptp(landmarks[:468, 0]))
    lab, s = to_lab(rgba[..., :3]), max(0.006 * width, 0.7)
    lum = rgba[..., :3] @ np.array([0.3, 0.59, 0.11], np.float32)
    fine = (lum - ndimage.gaussian_filter(lum, 2 * s)) ** 2
    rough = np.sqrt(ndimage.gaussian_filter(fine, 6 * s)) / (ndimage.gaussian_filter(lum, 6 * s) + 0.03)
    bare, hairy = np.median(lab[cheek], 0), np.median(lab[chin], 0)
    d = hairy - bare
    pale = np.hypot(min(d[1], 0), min(d[2], 0)) > PALER
    coarser = np.median(rough[chin]) / np.median(rough[cheek])
    if not (pale and coarser > STUBBLY) and not (d[0] < -DARKER and coarser > ROUGHER):
        return None
    # whatever is nearer to the chin's colour than to the cheeks', from the nose down, without the lips
    n = ndimage.gaussian_filter(face.astype(np.float32), 2 * s) + 1e-4
    soft = np.stack([ndimage.gaussian_filter(np.where(face, lab[..., c], 0), 2 * s) / n for c in range(3)], -1)
    near = np.linalg.norm(soft - hairy, axis=-1) < np.linalg.norm(soft - bare, axis=-1)
    near &= face & (np.arange(shape[0])[:, None] > landmarks[NOSE_TIP, 1])
    near = ndimage.binary_opening(near, iterations=max(1, round(s))) & ~_fill(LIPS, landmarks, shape)
    return near if near.any() else None


def cheek_mask(parts: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """(H, W) the plain skin of both cheeks."""
    return (_fill(CHEEKS[0], landmarks, parts.shape) | _fill(CHEEKS[1], landmarks, parts.shape)) & (
        parts == SKIN_PARTS[-1])


def grown(V: np.ndarray, seen: np.ndarray, colour: np.ndarray, P: np.ndarray, reach=(0.045, 0.02)
          ) -> tuple[np.ndarray, np.ndarray]:
    """How far (0-1) points P lie in the beard whose seen points are V[seen], and its colour there."""
    from scipy.spatial import cKDTree

    d, j = cKDTree(V[seen]).query(P, k=min(16, int(seen.sum())))
    w = np.clip((reach[0] - d[:, 0]) / (reach[0] - reach[1]), 0, 1)
    return w * w * (3 - 2 * w), np.median(colour[seen][j], 1)


def bristles(rgba: np.ndarray, beard: np.ndarray, P: np.ndarray, scale: float, most: float = 0.5,
             coarse: float | None = None) -> np.ndarray:
    """Brightness factors for hidden points P (m) of a beard: the fine pattern of its largest whole patch in the photo,
    laid on as if the head were unrolled. scale: photo pixels per metre; most: the strongest factor, in natural log;
    coarse: pixels from which a shade is no pattern any more (a third of the patch)."""
    depth = ndimage.distance_transform_edt(np.pad(beard & (rgba[..., 3] > 0.9), 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(depth.argmax()), depth.shape)
    r = int(depth[y, x] / 1.5)                                              # a square inside the largest circle
    if r < 6:
        return np.ones(len(P))
    lum = np.log(rgba[y - r:y + r + 1, x - r:x + r + 1, :3] @ np.array([0.3, 0.59, 0.11], np.float32) + 0.03)
    fine = lum - ndimage.gaussian_filter(lum, coarse or r / 3, mode="nearest")
    fine = np.clip(fine - fine.mean(), -most, most)
    mid = np.median(P, 0)
    round_ = np.arctan2(P[:, 0] - mid[0], P[:, 2] - mid[2] + 0.08) * 0.08       # about the neck, a head's radius
    at = [P[:, 1] * -scale, round_ * scale]
    return np.exp(ndimage.map_coordinates(fine, at, order=1, mode="mirror"))


PORE = 0.0015                # m: skin's own pattern is finer than this


def pores(rgba: np.ndarray, skin: np.ndarray, P: np.ndarray, scale: float, most: float) -> np.ndarray:
    """The same for bare skin, from its plainest part: a strand of hair, a glasses' frame or a fold is no pore, and
    repeated over the cheek it drew stripes."""
    lum = np.log(rgba[..., :3] @ np.array([0.3, 0.59, 0.11], np.float32) + 0.03)
    coarse = max(PORE * scale, 1.0)
    if skin.sum() < 100:
        return np.ones(len(P))
    odd = np.abs(lum - ndimage.gaussian_filter(lum, 3 * coarse))
    odd = odd > 4 * np.median(odd[skin])
    plain = skin & ~ndimage.binary_dilation(odd, iterations=max(1, round(coarse)))
    return bristles(rgba, plain, P, scale, most, coarse)
