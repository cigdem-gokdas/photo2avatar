"""Glasses are found from scraps of a label, taken off the photo and built again as an object."""

import json

import numpy as np
import pytest
import trimesh

from photo2avatar.prep.glasses import EYES, LIDS, find_glasses, take_off
from photo2avatar.rig.glasses import CHIN, EAR_L, EAR_R, FOREHEAD, build_glasses

SKIN, INK = np.array([0.82, 0.62, 0.52]), np.array([0.12, 0.09, 0.08])
R = 38                       # px, the rims' radius


def photo(rims=True, labelled=0.35, filled=False):
    """A plain face with round rims about two eyes 100 px apart; the labels show only part of them."""
    rng = np.random.default_rng(0)
    img = SKIN * (1 + rng.normal(0, 0.01, (300, 300, 1)))
    parts = np.full((300, 300), 3, np.uint8)
    marks = np.full((478, 3), 150.0)
    y, x = np.mgrid[:300, :300]
    frame = np.zeros((300, 300), bool)
    for (cx, cy), corner, lid in zip(((100, 130), (200, 130)), EYES, LIDS, strict=True):
        side = -1 if cx < 150 else 1
        marks[list(corner), :2] = [[cx + 14 * side, cy], [cx - 14 * side, cy], [cx, cy - 5], [cx, cy + 5]]
        t = np.linspace(0, 2 * np.pi, len(lid), endpoint=False)
        marks[list(lid), 0], marks[list(lid), 1] = cx + 14 * side * np.cos(t), cy + 5 * np.sin(t)
        marks[list(corner), :2] = [[cx + 14 * side, cy], [cx - 14 * side, cy], [cx, cy - 5], [cx, cy + 5]]
        img[np.hypot(x - cx, y - cy) < 5] = 0.2                     # iris
        img[(np.abs(y - (cy - 48)) < 3) & (np.abs(x - cx) < 25)] = [0.3, 0.2, 0.15]           # brow, above the rim
        r = np.hypot(x - cx, y - cy - 14)
        ring = np.abs(r - R) < 3
        frame |= ring
        a = np.arctan2(y - cy, x - cx)
        parts[ring & (np.mod(a, 1.0) < labelled)] = 5
        if filled:
            parts[r < R] = 5
            frame |= r < R
    frame |= (np.abs(y - 138) < 3) & (np.abs(x - 150) < 14)
    if rims:
        img[frame] = INK
    else:
        parts[parts == 5] = 3
    return img.clip(0, 1), parts, marks, frame


def test_the_rims_are_traced_and_taken_off():
    img, parts, marks, frame = photo()
    g = find_glasses(img, parts, marks)
    assert g is not None and not g.hides_eyes
    for rim, (cx, cy) in zip(g.rims, ((100, 144), (200, 144)), strict=True):
        assert np.abs(np.hypot(rim[:, 0] - cx, rim[:, 1] - cy) - R).max() < 4
    assert g.mask[frame].mean() > 0.98 and g.mask.mean() < 2.5 * frame.mean()
    bare = take_off(img, g.mask, g.dirty)
    assert np.abs(bare[frame] - SKIN).max() < 0.08
    assert (bare[~g.mask] == img[~g.mask]).all()
    assert img[82, 100].mean() < 0.4 and np.allclose(bare[82, 100], img[82, 100])           # the brow stays


def test_no_glasses_and_dark_ones():
    assert find_glasses(*photo(rims=False)[:3]) is None
    assert find_glasses(*photo(filled=True)[:3]).hides_eyes


@pytest.mark.parametrize("tilt", [0.0, 0.25])
def test_the_object_stands_in_front_of_the_face_and_reaches_the_ears(tmp_path, tilt):
    img, parts, marks, _ = photo()
    g = find_glasses(img, parts, marks)
    (tmp_path / "glasses.json").write_text(json.dumps(g.to_dict()))
    head = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    head.apply_scale([0.075, 0.11, 0.095])
    turn = trimesh.transformations.rotation_matrix(tilt, [1, 0, 0])
    L = np.zeros((478, 3))
    L[EAR_L], L[EAR_R], L[FOREHEAD], L[CHIN] = [-0.073, 0, 0], [0.073, 0, 0], [0, 0.08, 0.06], [0, -0.09, 0.05]
    head.apply_transform(turn)
    L = trimesh.transform_points(L, turn)

    def unproject(uv):
        return np.c_[(uv[:, 0] - 150) * 0.00064, (130 - uv[:, 1]) * 0.00064]

    assert build_glasses(tmp_path, head, L, unproject, tmp_path / "g.npz")
    d = np.load(tmp_path / "g.npz")
    V = d["verts"]
    m = trimesh.Trimesh(V, d["faces"], process=False)
    assert m.is_watertight and np.allclose(d["rgb"], INK, atol=0.03)
    front = V[: 2 * 120 * 10]
    assert not head.contains(front).any()
    assert head.contains(V).mean() < 0.02
    assert V[:, 2].min() < L[EAR_L, 2] - 0.02 and 0.13 < np.ptp(V[:, 0]) < 0.18


def test_without_glasses_nothing_is_built(tmp_path):
    assert not build_glasses(tmp_path, None, np.zeros((478, 3)), None, tmp_path / "g.npz")
