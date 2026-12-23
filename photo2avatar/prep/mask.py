"""Keep the person, drop everything else the matting model called foreground (tables, cups, chairs...)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

HAIR, ACCESSORIES = 1, 5
HAIR_HUE = 0.04              # an "accessory" on the hair is hair up to this difference in r, g, b shares ...
HAIR_LIGHT = 2.5             # ... and this ratio in brightness (the top of the head is lit, the sides are not)


@dataclass
class MaskResult:
    alpha: np.ndarray            # (H, W) float in [0, 1]
    removed_fraction: float      # share of the matte's mass that was not the person
    person_found: bool


def _component_at(mask: np.ndarray, region: np.ndarray) -> np.ndarray:
    """The connected component of `mask` that overlaps `region` most (empty if none does)."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return np.zeros_like(mask)
    hits = np.bincount(lab[region & mask], minlength=n + 1)
    hits[0] = 0
    return lab == int(hits.argmax()) if hits.max() > 0 else np.zeros_like(mask)


def relabel_hair(labels: np.ndarray, rgb: np.ndarray, chin_y: float) -> np.ndarray:
    """Hair the segmentation calls "accessories" back to hair: pieces above the chin that touch the hair and
    have its colour. A light fringe is often taken for a hat; the face was then fitted onto it and an eye
    came out in the middle of the hair."""
    out = labels.copy()
    hair = labels == HAIR
    if hair.sum() < 50:
        return out
    ref = np.median(rgb[hair], 0) + 1e-3
    lab, n = ndimage.label(labels == ACCESSORIES)
    near = ndimage.binary_dilation(hair, iterations=3)
    for i in range(1, n + 1):
        part = lab == i
        ys = np.nonzero(part.any(1))[0]
        if ys.mean() > chin_y or not (part & near).any():
            continue
        c = np.median(rgb[part], 0) + 1e-3
        light = c.sum() / ref.sum()
        if np.linalg.norm(c / c.sum() - ref / ref.sum()) < HAIR_HUE and 1 / HAIR_LIGHT < light < HAIR_LIGHT:
            out[part] = HAIR
    return out


def isolate_person(alpha: np.ndarray, labels: np.ndarray, face_box, margin_px: float) -> MaskResult:
    """alpha: matte; labels: person parts (0 = background); face_box: (x0, y0, x1, y1) of the chosen face.

    The part labels are coarse but know what a person is; the matte has fine edges but keeps any salient object.
    The result is the matte limited to the person component touching the face, `margin_px` of slack around it.
    """
    H, W = alpha.shape
    x0, y0, x1, y1 = (int(round(v)) for v in face_box)
    face = np.zeros((H, W), bool)
    face[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)] = True

    # "accessories" also covers cups, phones and bags held in front of the body: keep them only around the
    # head (glasses, earrings, hats)
    fw, fh = x1 - x0, y1 - y0
    head = np.zeros((H, W), bool)
    hy0, hy1 = max(int(y0 - 0.8 * fh), 0), min(int(y1 + 0.3 * fh), H)
    hx0, hx1 = max(int(x0 - 0.6 * fw), 0), min(int(x1 + 0.6 * fw), W)
    head[hy0:hy1, hx0:hx1] = True
    person = _component_at(((labels > 0) & (labels != ACCESSORIES)) | ((labels == ACCESSORIES) & head), face)
    if not person.any():
        return MaskResult(alpha.copy(), 0.0, False)
    # soft allowance: 1 inside the person (plus margin), fading to 0 over another margin
    dist = ndimage.distance_transform_edt(~person)
    allow = np.clip(1 - (dist - margin_px) / max(margin_px, 1.0), 0, 1)
    out = alpha * allow
    # drop leftover islands (e.g. a cup half inside the margin, not touching the body)
    keep = _component_at(out > 0.5, face)
    if keep.any():
        near = ndimage.binary_dilation(keep, iterations=2)
        out = np.where(near, out, 0)
    total = float(alpha.sum())
    removed = 1 - float(out.sum()) / total if total > 0 else 0.0
    return MaskResult(out.astype(np.float32), max(removed, 0.0), True)
