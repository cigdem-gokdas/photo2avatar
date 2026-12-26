"""A beard is found whether it is darker or paler than the skin, and a hat is what covers the head."""

import numpy as np
import pytest

from photo2avatar.post.beard import CHEEKS, CHIN, LIPS, NOSE_TIP, beard_mask, bristles, grown
from photo2avatar.post.texture import bald, behind_face
from photo2avatar.prep.mask import ACCESSORIES, HAIR, hat_as_hair

SKIN = np.array([0.80, 0.58, 0.47])


def face(beard=None, seed=0):
    """A plain face of 200 x 240 px; marks only where the detector looks."""
    rng = np.random.default_rng(seed)
    a = np.ones((300, 300, 4), np.float32)
    a[..., :3] = SKIN + rng.normal(0, 0.004, (300, 300, 1))
    marks = np.full((478, 3), 150.0)
    marks[0, 0], marks[1, 0] = 50, 250

    def ring(idx, cx, cy, rx, ry):
        t = np.linspace(0, 2 * np.pi, len(idx), endpoint=False)
        marks[list(idx), 0], marks[list(idx), 1] = cx + rx * np.cos(t), cy + ry * np.sin(t)

    ring(CHEEKS[0], 95, 130, 25, 20)
    ring(CHEEKS[1], 205, 130, 25, 20)
    ring(LIPS, 150, 190, 30, 9)
    ring(CHIN, 150, 232, 35, 18)
    marks[NOSE_TIP, 1] = 165
    if beard is not None:
        a[180:270, 60:240, :3] = np.array(beard) * (1 + rng.normal(0, 0.12, (90, 180, 1)))
    return a.clip(0, 1), np.full((300, 300), 3, np.uint8), marks


@pytest.mark.parametrize("colour", [(0.62, 0.61, 0.60), (0.16, 0.12, 0.10), (0.42, 0.33, 0.27)])
def test_grey_black_and_brown_beards(colour):
    m = beard_mask(*face(colour))
    assert m is not None and m[215:255, 80:220].mean() > 0.9 and m[:160].sum() == 0


def test_no_beard_and_a_shaded_chin():
    a, parts, marks = face()
    assert beard_mask(a, parts, marks) is None
    a[180:, :, :3] *= 0.75
    assert beard_mask(a, parts, marks) is None


def test_the_beard_runs_on_only_near_it():
    V = np.c_[np.linspace(0, 0.2, 200), np.zeros((200, 2))]
    w, c = grown(V, V[:, 0] < 0.05, np.tile([0.5, 0.5, 0.5], (200, 1)), V)
    assert w[V[:, 0] < 0.065].min() > 0.99 and w[V[:, 0] > 0.1].max() == 0 and np.allclose(c, 0.5)


def test_hidden_parts_get_the_beards_bristles():
    a, _, marks = face((0.62, 0.61, 0.60))
    m = np.zeros((300, 300), bool)
    m[185:265, 70:230] = True
    P = np.random.default_rng(0).uniform(-0.05, 0.05, (4000, 3))
    f = bristles(a, m, P, 2000.0)
    assert 0.03 < f.std() < 0.3 and abs(np.log(f).mean()) < 0.05
    assert (bristles(a, np.zeros_like(m), P, 2000.0) == 1).all()


def test_a_hat_is_hair_and_a_bag_is_not():
    labels = np.zeros((200, 200), np.uint8)
    labels[60:120, 70:130] = 3
    labels[20:70, 65:135] = ACCESSORIES
    labels[150:180, 20:60] = ACCESSORIES
    out, on = hat_as_hair(labels, labels > 0, (70.2, 60.4, 130.0, 119.7))      # detectors give fractions
    assert on and (out[25:55, 70:130] == HAIR).all() and (out[150:180, 20:60] == ACCESSORIES).all()
    labels[20:70, 65:135] = 0
    assert not hat_as_hair(labels, labels > 0, (70, 60, 130, 120))[1]


def test_a_temple_is_skin_and_the_brim_behind_the_ear_is_not():
    x, y = np.meshgrid(np.linspace(-0.05, 0.05, 20), np.linspace(-0.05, 0.05, 20))
    sheet = np.c_[x.ravel(), y.ravel(), np.zeros(400)]
    V = np.r_[sheet, sheet - [0, 0, 0.01], sheet - [0, 0, 0.09]]
    known = np.arange(1200) < 400
    just, far = behind_face(V, V[:, :2] * 1000, known, np.ones(1200, bool))
    assert just[400:800].all() and far[800:].all() and not (just | far)[:400].any()


def test_rosy_cheeks_are_no_beard():
    a, parts, marks = face()
    a[100:165, :, :3] += [0.06, -0.08, -0.06]
    assert beard_mask(a, parts, marks) is None


def test_glasses_under_a_brim_stay_glasses():
    labels = np.zeros((200, 200), np.uint8)
    labels[60:120, 70:130] = 3
    labels[20:70, 65:135] = labels[70:90, 75:80] = labels[80:90, 75:125] = ACCESSORIES
    out, on = hat_as_hair(labels, labels > 0, (70, 60, 130, 120))
    assert on and (out[80:90, 80:125] == ACCESSORIES).all() and (out[25:55, 70:130] == HAIR).all()


def test_a_bare_crown_with_hair_at_the_sides():
    y, x = np.mgrid[:200, :200]
    alpha = (((x - 100) / 60) ** 2 + ((y - 100) / 80) ** 2 < 1).astype(float)
    parts = np.where(alpha > 0, 3, 0)
    parts[(alpha > 0) & (np.abs(x - 100) > 45)] = HAIR
    assert bald(parts, alpha)
    parts[(alpha > 0) & (y < 60)] = HAIR
    assert not bald(parts, alpha)
