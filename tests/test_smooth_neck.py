"""The neck comes out of the photo without blotches, and painted skin ends in an even border."""

import numpy as np
from PIL import Image

from photo2avatar.prep import SKIN_LABELS, calm_neck
from photo2avatar.rig import even


def portrait():
    """A face of 80 x 100 px with 80 px of blotchy neck under it and a dark necklace."""
    rng = np.random.default_rng(1)
    a = np.full((300, 300, 3), (200, 150, 125), np.float32)
    a += np.repeat(np.repeat(rng.normal(0, 9, (75, 75, 3)), 4, 0), 4, 1)
    a[190:196, 110:190] = (30, 25, 25)
    labels = np.zeros((300, 300), np.uint8)
    labels[160:240, 105:195] = SKIN_LABELS[0]
    t = np.linspace(0, 2 * np.pi, 468)
    marks = np.c_[150 + 40 * np.cos(t), 110 + 50 * np.sin(t), 0 * t]
    return a.clip(0, 255).astype(np.uint8), labels, marks


def test_blotches_go_a_necklace_and_the_rest_stay():
    a, labels, marks = portrait()
    b = np.asarray(calm_neck(Image.fromarray(a), labels, marks)).astype(float)
    neck = np.s_[205:232, 115:185]
    assert b[neck].std((0, 1)).max() < 0.6 * a[neck].std((0, 1)).min()
    assert abs(b[neck].mean() - a[neck].mean()) < 4
    assert np.abs(b[191:195, 115:185] - a[191:195, 115:185]).mean() < 8
    assert np.array_equal(b[labels == 0], a[labels == 0])


def test_a_border_set_vertex_by_vertex_becomes_even():
    x, y = np.meshgrid(np.arange(0, 0.1, 0.002), np.arange(0, 0.1, 0.002))
    V = np.c_[x.ravel(), y.ravel(), 0 * x.ravel()]
    teeth = 0.05 + 0.004 * np.sign(np.sin(2 * np.pi * V[:, 1] / 0.01))
    w = even(V, (V[:, 0] < teeth).astype(float)).reshape(x.shape)
    ends = (w > 0.5).sum(1) * 0.002
    assert np.ptp(ends[5:-5]) <= 0.004 and w[:, 5].min() > 0.999 and w[:, -5].max() < 0.001
    assert not even(V, np.zeros(len(V))).any()
