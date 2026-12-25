"""Coloured light is taken off a photo; skin of any tone in white light is left alone."""

import numpy as np
import pytest
import trimesh
from PIL import Image

from photo2avatar.prep import colour_cast, uncast
from photo2avatar.rig.fit import closest_within

LM = np.c_[np.linspace(20, 180, 478), np.linspace(20, 180, 478), np.zeros(478)]


SKIN = np.full((200, 200), 3)


def photo(linear):
    c = 1.055 * np.asarray(linear, float) ** (1 / 2.4) - 0.055
    return Image.fromarray(np.full((200, 200, 3), (c * 255).round(), np.uint8))


def linear(img):
    return ((np.asarray(img, float)[100, 100] / 255 + 0.055) / 1.055) ** 2.4


@pytest.mark.parametrize("skin", [(0.75, 0.62, 0.57), (0.5, 0.3, 0.2), (0.2, 0.1, 0.06), (0.06, 0.035, 0.026)])
def test_skin_in_white_light_is_left_alone(skin):
    img = photo(skin)
    assert colour_cast(img, LM, SKIN) is None
    assert uncast(img, None) is img


def test_stage_light_comes_off():
    img = photo((0.26, 0.12, 0.24))
    gain = colour_cast(img, LM, SKIN)
    r, g, b = linear(uncast(img, gain))
    assert 1.2 < r / g < 1.8 and 0.65 < b / g < 0.9
    grey = np.array([0.2126, 0.7152, 0.0722])
    assert grey @ (r, g, b) == pytest.approx(grey @ (0.26, 0.12, 0.24), rel=0.03)


def test_two_lights_and_grey_clothes():
    """Warm from one side and blue from the other; below the chin a grey coat, half of it in the blue light."""
    a = np.asarray(photo((0.24, 0.12, 0.2))).copy()
    a[:, 100:] = np.asarray(photo((0.16, 0.12, 0.3)))[:, 100:]
    a[150:, :100] = 90
    a[150:, 100:] = (60, 70, 160)
    labels = SKIN.copy()
    labels[150:] = 4
    out = np.asarray(uncast(img := Image.fromarray(a), colour_cast(img, LM, labels)), float)
    assert np.abs(out[60, 30] - out[60, 170]).max() < 35
    assert np.ptp(out[185, 40]) < 4                            # grey in white light stays grey
    assert out[185, 160, 2] < 95                               # and is less blue in the blue light


def test_hair_is_not_purple():
    a = np.asarray(photo((0.26, 0.12, 0.24))).copy()
    a[:15] = (60, 35, 70)
    labels = SKIN.copy()
    labels[:15] = 1
    r, g, b = np.asarray(uncast(img := Image.fromarray(a), colour_cast(img, LM, labels)), float)[3, 100]
    assert r > g and b <= g + 4


def test_a_larger_copy_gets_the_same_correction():
    img = photo((0.26, 0.12, 0.24))
    gain = colour_cast(img, LM, SKIN)
    big = uncast(img.resize((500, 500)), gain)
    assert np.abs(np.asarray(big, float)[250, 250] - np.asarray(uncast(img, gain), float)[100, 100]).max() < 3


def test_closest_within_agrees_with_the_full_search():
    ball = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
    P = np.random.default_rng(1).uniform(-0.3, 0.3, (3000, 3))
    c, d, t = closest_within(ball, P, 0.02, chunk=100)
    _, want, _ = trimesh.proximity.closest_point(ball, P)
    near = want < 0.02
    assert near.sum() > 50
    assert np.allclose(d[near], want[near])
    assert (d[~near] >= 0.02).all() and np.isinf(d).any()
    assert np.allclose(np.linalg.norm(c - P, axis=1)[near], want[near])
