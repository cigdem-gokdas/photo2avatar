"""The statue's skin beside the face comes in to the photo's outline; hair, ears and turned heads stay."""

import numpy as np
import trimesh

from photo2avatar.prep.face import FACE_OVAL
from photo2avatar.rig.outline import CHIN, EAR_L, EAR_R, FOREHEAD, pull_in, sides


def head(square):
    """A head whose jaw is wider than its photo's by `square` (share)."""
    m = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    X = np.asarray(m.vertices) * [0.07, 0.10, 0.09]
    X[:, 0] *= 1 + square * np.exp(-((X[:, 1] + 0.05) / 0.025) ** 2)
    a = np.pi / 2 - np.arange(len(FACE_OVAL)) * 2 * np.pi / len(FACE_OVAL)
    photo = np.zeros((478, 2))
    photo[FACE_OVAL] = np.c_[0.07 * np.cos(a), 0.10 * np.sin(a)]
    photo[FOREHEAD], photo[CHIN] = [0, 0.0999], [0, -0.0999]
    L = np.zeros((478, 3))
    L[EAR_L], L[EAR_R] = [-0.07, 0.01, 0], [0.07, 0.01, 0]
    return X, photo, L


def width(X, y):
    return np.ptp(X[np.abs(X[:, 1] - y) < 0.004, 0])


def test_a_square_jaw_gets_the_photos_line_and_the_front_stays():
    X, photo, L = head(0.12)
    Y = pull_in(X, np.ones(len(X)), photo, L)
    want = np.ptp(sides(photo[FACE_OVAL], np.array([-0.05])))
    assert width(X, -0.05) > 1.09 * want and width(Y, -0.05) < 1.07 * want
    inside = (np.abs(X[:, 0]) < 0.05) & (np.abs(X[:, 1]) < 0.05)
    assert np.abs(Y[inside] - X[inside]).max() < 0.003 and (Y[:, 1:] == X[:, 1:]).all()


def test_hair_a_turned_head_and_what_is_far_out_stay():
    X, photo, L = head(0.12)
    assert (pull_in(X, np.zeros(len(X)), photo, L) == X).all()
    assert (pull_in(X, np.ones(len(X)), photo, L, yaw=30.0) == X).all()
    wide = X * [1.6, 1, 1]
    far = np.abs(wide[:, 0]) > 0.108
    assert (pull_in(wide, np.ones(len(X)), photo, L)[far] == wide[far]).all()


def test_hair_beside_the_cheek_goes_along():
    X, photo, L = head(0.12)
    hair = X[:, 2] < 0.0
    Y = pull_in(X, (~hair).astype(float), photo, L)
    move = np.abs(Y - X)[:, 0]
    jaw = np.abs(X[:, 1] + 0.05) < 0.01
    assert move[jaw & (np.abs(X[:, 2] - 0.004) < 0.004)].max() > 0.004
    assert move[jaw & (np.abs(X[:, 2] + 0.003) < 0.003)].max() > 0.002
    assert move[X[:, 2] < -0.02].max() == 0
