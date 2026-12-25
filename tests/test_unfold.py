"""A move that folds the surface is evened out there, and only there."""

import numpy as np

from photo2avatar.post.align import folded, inside_face, unfold


def sheet(n=60):
    x, y = np.meshgrid(np.linspace(0, 0.1, n), np.linspace(0, 0.1, n))
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
    return np.c_[x.ravel(), y.ravel(), 0 * x.ravel()], np.r_[np.c_[a, b, c], np.c_[b, d, c]]


def test_a_fold_opens_and_the_rest_keeps_its_move():
    V, F = sheet()
    W = V + [0, 0, 0.01]
    r = np.linalg.norm(V[:, :2] - [0.03, 0.05], axis=1) < 0.006
    W[r, 0] += 0.008                                   # a patch pushed over its neighbours
    assert folded(V, W, F).sum() > 10
    out = unfold(V, W, F)
    assert folded(V, out, F).sum() == 0
    far = V[:, 0] > 0.07
    assert np.allclose(out[far], W[far], atol=1e-6)


def test_a_clean_move_is_left_alone():
    V, F = sheet()
    W = V * [1.2, 0.9, 1] + [0, 0, 0.02]
    assert np.allclose(unfold(V, W, F), W)


def test_the_front_of_the_face_keeps_its_relief():
    V, F = sheet()
    W = V.copy()
    r = np.linalg.norm(V[:, :2] - [0.03, 0.05], axis=1)
    W[r < 0.006, 0] += 0.008
    keep = V[:, 0] > 0.045
    W[keep, 2] += 0.01 * np.cos(300 * V[keep, 0])
    out = unfold(V, W, F, keep)
    assert np.allclose(out[keep], W[keep])


def test_inside_face_is_the_drawn_in_outline():
    a = np.linspace(0, 2 * np.pi, 468, endpoint=False)
    photo = 100 + 50 * np.c_[np.cos(a), np.sin(a)]
    assert inside_face(np.array([[100, 100], [135, 100], [147, 100]]), photo).tolist() == [True, True, False]


def test_a_fold_far_from_the_face_is_none_of_its_business():
    V, F = sheet()
    V *= 2
    W = V.copy()
    W[np.linalg.norm(V[:, :2] - [0.06, 0.1], axis=1) < 0.012, 0] += 0.016
    assert np.allclose(unfold(V, W, F, V[:, 0] > 0.19), W)
    assert not np.allclose(unfold(V, W, F, V[:, 0] > 0.12), W)
