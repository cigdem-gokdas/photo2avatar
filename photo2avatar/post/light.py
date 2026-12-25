"""The photo's own light taken off the face: a face lit from one side is half in shadow, and that shadow, painted on,
stays there whichever way the avatar turns. Beside it the evenly coloured rest of the head looked like the head
behind a mask."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

FACE, BODY_SKIN = 3, 2       # prep's part labels
REACH = 0.16                 # of the face's width: broader than a feature, narrower than a shadowed side
STRENGTH = 0.8               # how much of the unevenness goes
NECK = 0.9                   # of the face's height under the chin that belongs with it
GAIN = (0.55, 2.4)
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
        148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
# what is dark or red by itself, not by the light: eyes with brows, mouth, nostrils
FEATURES = ([70, 63, 105, 66, 107, 55, 193, 245, 128, 121, 120, 119, 118, 117, 111, 35, 124, 46],
            [300, 293, 334, 296, 336, 285, 417, 465, 357, 350, 349, 348, 347, 346, 340, 265, 353, 276],
            [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146],
            [98, 97, 2, 326, 327, 278, 4, 48])


def to_linear(a: np.ndarray) -> np.ndarray:
    return np.where(a <= 0.04045, a / 12.92, ((np.maximum(a, 0) + 0.055) / 1.055) ** 2.4)


def to_srgb(a: np.ndarray) -> np.ndarray:
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.maximum(a, 1e-9) ** (1 / 2.4) - 0.055)


def face_gain(rgba: np.ndarray, parts: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
    """(H, W, 3) factors in linear light that even out the face and neck; 1 elsewhere. None without a face."""
    H, W = parts.shape
    lm = np.asarray(landmarks, float)[:, :2]
    width = float(np.ptp(lm[OVAL, 0]))
    top, chin = lm[OVAL, 1].min(), lm[OVAL, 1].max()
    cx = float(lm[OVAL, 0].mean())
    yy, xx = np.mgrid[0:H, 0:W]
    near = (np.abs(xx - cx) < 0.75 * width) & (yy > top - 0.3 * width) & (yy < chin + NECK * (chin - top))
    skin = ((parts == FACE) | (parts == BODY_SKIN)) & near & (rgba[..., 3] > 0.9)
    if (skin & (parts == FACE)).sum() < 200:
        return None
    mask = Image.new("L", (W, H), 0)
    for f in FEATURES:
        ImageDraw.Draw(mask).polygon([tuple(p) for p in lm[f]], fill=1)
    plain = skin & (np.asarray(mask) == 0)
    log = np.log(to_linear(rgba[..., :3].astype(np.float64)) + 0.01)
    lum = log.mean(-1)
    usual = np.median(lum[plain & (parts == FACE)])
    plain &= np.abs(lum - usual) < 1.5                # strands of hair, glints
    face = plain & (parts == FACE)
    if face.sum() < 200:
        return None
    # the tone aimed at is the face's better lit half's: evening out must not grey it
    lit = face & (lum > usual)
    aim = np.median(log[lit], 0)
    size = REACH * width
    share = ndimage.gaussian_filter(plain.astype(np.float64), size) + 1e-6
    field = np.stack([ndimage.gaussian_filter(np.where(plain, log[..., c], 0.0), size) for c in range(3)], -1)
    field = field / share[..., None]
    gain = np.exp(STRENGTH * (aim - field)).clip(*GAIN)
    # over the skin and a soft edge into what lies beside it, never into the hair as a whole
    edge = ndimage.gaussian_filter(skin.astype(np.float64), max(0.012 * width, 0.7))
    edge = edge * ndimage.gaussian_filter(near.astype(np.float64), 0.08 * width)
    return (1 + (gain - 1) * edge[..., None]).astype(np.float32)


def relit(rgb: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Colours (sRGB, 0-1) times factors in linear light; bright ones roll off below white."""
    lin = to_linear(np.asarray(rgb, np.float64)) * gain
    over = np.maximum(lin.max(-1, keepdims=True), 1e-6)
    lin = lin * np.where(over > 0.8, (0.8 + 0.2 * np.tanh((over - 0.8) / 0.2)) / over, 1.0)
    return to_srgb(lin).clip(0, 1).astype(np.float32)
