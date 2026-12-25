import numpy as np
import pytest

from photo2avatar.likeness import FAR, LEFT_IRIS, RIGHT_IRIS, distance


@pytest.fixture
def face():
    p = np.random.default_rng(0).normal(size=(478, 2)) * 40
    p[RIGHT_IRIS], p[LEFT_IRIS] = (-30, -20), (30, -20)
    return p


def test_the_same_face_anywhere_in_the_picture_is_no_distance(face):
    c, s = np.cos(0.3), np.sin(0.3)
    assert distance(face, 2.5 * face @ np.array([[c, -s], [s, c]]) + [90, -40]) == pytest.approx(0, abs=1e-6)


def test_other_proportions_are_another_face(face):
    assert distance(face, face * [1.5, 1]) > FAR


def test_a_mirrored_face_does_not_pass(face):
    assert distance(face, face * [-1, 1]) > FAR
