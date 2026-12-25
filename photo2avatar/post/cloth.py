"""Cloth where the photo does not show it. A plain colour looked like plastic next to the photographed front: hidden
sides borrow the fine shading (weave, wash, folds) of the same garment at the same height."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .hidden import SKIN_PARTS, to_lab

HAIR = 1
STRENGTH = 0.75
BROAD = 0.022                # of the person's height: shading broader than this is the light's, not the cloth's
PRINT_TINT = 0.03            # change of hue that is a print, a button or a strap, not the cloth
# shading (natural log) of a fold, a seam or a collar: these belong where they are seen. A bust's picture is mostly
# collar; a whole body's is mostly plain cloth, whose wash (denim) is as strong as a faint fold
FOLD, FOLD_FULL = 0.12, 0.24
MATCH = (14.0, 24.0)         # Lab distance to the garment's colour: its own, somebody else's


class Cloth:
    def __init__(self, rgba: np.ndarray, parts: np.ndarray, height: float, full: bool = False):
        rgb, solid = rgba[..., :3], rgba[..., 3] > 0.9
        cloth = solid & (parts != HAIR) & ~np.isin(parts, SKIN_PARTS)
        cloth = ndimage.binary_erosion(cloth, iterations=3)
        self.ok = cloth.sum() > 500
        if not self.ok:
            return
        s = max(BROAD * height, 2.0)
        share = ndimage.gaussian_filter(cloth.astype(np.float32), s) + 1e-4

        def broad(x):
            return ndimage.gaussian_filter(np.where(cloth, x, 0).astype(np.float32), s) / share

        lum = np.log(np.maximum(rgb @ [0.2126, 0.7152, 0.0722], 0.01))
        tint = rgb / (rgb.sum(-1, keepdims=True) + 0.03)
        fine = lum - broad(lum)
        odd = np.stack([tint[..., c] - broad(tint[..., c]) for c in range(3)], -1)
        fold = np.abs(ndimage.gaussian_filter(np.where(cloth, fine, 0), 0.15 * s)) > (FOLD_FULL if full else FOLD)
        odd = cloth & ((np.linalg.norm(odd, axis=-1) > PRINT_TINT) | fold)
        odd = ndimage.binary_dilation(ndimage.binary_opening(odd, iterations=1), iterations=max(2, round(0.25 * s)))
        good = (cloth & ~odd).astype(np.float32)
        good = ndimage.gaussian_filter(good, 1.5) * good
        self.fine = (fine.clip(-0.2, 0.2) * good).astype(np.float32)
        self.lab = to_lab(np.stack([broad(rgb[..., c]) for c in range(3)], -1))
        # the middle of the person in every row, for the sides, which are read as if turned to the front
        x = np.arange(cloth.shape[1])
        n = cloth.sum(1)
        row = np.where(n > 0, (cloth * x).sum(1) / np.maximum(n, 1), np.nan)
        seen = np.nonzero(n > 0)[0]
        self.middle = ndimage.gaussian_filter1d(np.interp(np.arange(len(row)), seen, row[seen]), 0.02 * height)

    def _read(self, uv: np.ndarray, colour: np.ndarray) -> np.ndarray:
        at = [uv[:, 1] - 0.5, uv[:, 0] - 0.5]
        fine = ndimage.map_coordinates(self.fine, at, order=1, mode="constant")
        iy, ix = (np.round(a).astype(int).clip(0, m - 1) for a, m in zip(at, self.fine.shape, strict=True))
        far = np.linalg.norm(self.lab[iy, ix] - colour, axis=1)
        return fine * np.clip((MATCH[1] - far) / (MATCH[1] - MATCH[0]), 0, 1)

    def at(self, P: np.ndarray, N: np.ndarray, proj, colour: np.ndarray) -> np.ndarray:
        """Brightness factors for hidden points of a garment of this colour (sRGB)."""
        if not self.ok or not len(P):
            return np.ones(len(P))
        lab = to_lab(np.asarray(colour, float)[None])[0]
        uv = proj.px(P)
        scale = float(proj.px(np.array([[1.0, 0, 0]]))[0, 0] - proj.px(np.zeros((1, 3)))[0, 0])
        row = uv[:, 1].round().astype(int).clip(0, len(self.middle) - 1)
        side = np.c_[self.middle[row] + np.sign(N[:, 0]) * (P[:, 2] - np.median(P[:, 2])) * scale, uv[:, 1]]
        w = np.clip((np.abs(N[:, 2]) - 0.35) / 0.35, 0, 1)
        return np.exp(STRENGTH * (w * self._read(uv, lab) + (1 - w) * self._read(side, lab)))
