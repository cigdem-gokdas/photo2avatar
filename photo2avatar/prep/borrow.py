"""The face from a second photo of the same person: a full-body shot shows it small and often badly lit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import geometry
from .face import FACE_OVAL, detect_face, detect_face_zoomed, part_labels
from .matting import matte

MAX_TURN = 12.0              # degrees between the two heads: further apart, the features no longer fit the head
SKIN = (2, 3)                # parts.png labels
INNER = 0.96                 # of the face's outline: hair and background beside it stay out


def _similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """3x3 turn, size and shift that bring points a onto b."""
    ca, cb = a.mean(0), b.mean(0)
    za, zb = ((p - c) @ [1, 1j] for p, c in ((a, ca), (b, cb)))
    k = np.vdot(za, zb) / np.vdot(za, za).real
    R = np.array([[k.real, -k.imag], [k.imag, k.real]])
    M = np.eye(3)
    M[:2, :2], M[:2, 2] = R, cb - R @ ca
    return M


def _read(path):
    from . import SOURCE_SIDE, PrepError, colour_cast, load_image, uncast

    img = load_image(path, max_side=SOURCE_SIDE)
    face = detect_face(img) or detect_face_zoomed(img, matte(img))
    if face is None:
        raise PrepError(f"no face found in {Path(path).name}")
    labels = part_labels(img)
    return uncast(img, colour_cast(img, face.landmarks, labels)), face, labels


def borrow_face(body: str | Path, face: str | Path, out: str | Path) -> Path:
    """Write the body's photo with the skin of the face taken from the other one, in that one's light."""
    from . import SOURCE_SIDE, PrepError, face_light, relight

    img, there, labels = _read(body)
    src, here, src_labels = _read(face)
    turn = np.subtract(geometry.angles_from_matrix(there.pose)[:2], geometry.angles_from_matrix(here.pose)[:2])
    if np.abs(turn).max() > MAX_TURN:
        raise PrepError(f"the two heads are turned {np.abs(turn).max():.0f}° apart; "
                        "the face needs a photo from the same side")
    img = relight(img, float(np.clip(face_light(src, here.landmarks) / face_light(img, there.landmarks), 0.7, 3)))
    M = _similarity(here.landmarks[:468, :2], there.landmarks[:468, :2])
    up = min(1 / np.sqrt(np.linalg.det(M[:2, :2])), SOURCE_SIDE / max(img.size))
    if up > 1.1:                                       # the close-up is sharper: keep what it shows
        img = img.resize((round(img.width * up), round(img.height * up)), Image.LANCZOS)
        labels = np.asarray(Image.fromarray(labels).resize(img.size, Image.NEAREST))
        M = np.diag([up, up, 1.0]) @ M
    coeffs = geometry.pil_coeffs(M)
    new = np.asarray(src.transform(img.size, Image.AFFINE, coeffs, resample=Image.BICUBIC), np.float32) / 255
    skin = Image.fromarray(np.isin(src_labels, SKIN).astype(np.uint8) * 255)
    skin = np.asarray(skin.transform(img.size, Image.AFFINE, coeffs, resample=Image.BILINEAR), np.float32) / 255
    oval = geometry.apply(M, here.landmarks[FACE_OVAL])
    width = float(np.ptp(oval[:, 0]))
    oval = oval.mean(0) + INNER * (oval - oval.mean(0))
    inside = Image.new("L", img.size)
    ImageDraw.Draw(inside).polygon([tuple(p) for p in oval], fill=255)
    solid = (np.asarray(inside) > 127) & (skin > 0.5)
    w = ndimage.binary_erosion(solid, iterations=max(1, round(0.02 * width))).astype(np.float32)
    w = ndimage.gaussian_filter(w, 0.02 * width)[..., None]
    old = np.asarray(img, np.float32) / 255
    # neck and hands in the new face's hue, fading at the skin's edge
    was = np.isin(labels, SKIN)
    core = ndimage.binary_erosion(solid & was, iterations=max(1, round(0.05 * width)))
    if core.sum() > 100:
        gain = np.median(new[core], 0) / np.maximum(np.median(old[core], 0), 0.02)
        k = ndimage.gaussian_filter(was.astype(np.float32), 0.015 * width)[..., None]
        old = old * (1 + k * (gain.clip(0.6, 1.6) - 1))
    a = old * (1 - w) + new * w
    out = Path(out)
    Image.fromarray((a.clip(0, 1) * 255 + 0.5).astype(np.uint8)).save(out)
    return out
