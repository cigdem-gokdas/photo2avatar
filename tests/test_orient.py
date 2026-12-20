import numpy as np
import pytest

from photo2avatar.backends import orient


def test_rotations_are_the_24_axis_maps():
    rs = orient.rotations()
    assert len(rs) == 24
    assert all(np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1) for R in rs)
    assert len({tuple(R.ravel()) for R in rs}) == 24


def test_normalise_centres_and_scales():
    v = np.random.default_rng(0).random((100, 3)) * [1, 4, 2] + 5
    n = orient.normalise(v)
    assert np.allclose((n.max(0) + n.min(0)) / 2, 0) and np.isclose(np.ptp(n, axis=0).max(), 1.9)


def test_clay_shades_a_sphere():
    trimesh = pytest.importorskip("trimesh")
    m = trimesh.creation.icosphere(subdivisions=6)
    img = np.asarray(orient.clay(orient.normalise(m.vertices), m.vertex_normals, top=1.0, splat=4))[..., 0]
    assert img[320, 320] < 235 and img[5, 5] == 235       # object in the middle, background in the corner
    assert (img < 235).mean() > 0.5                       # the disc is filled, not dotted
    lit = lambda y, x: img[y - 20:y + 20, x - 20:x + 20][img[y - 20:y + 20, x - 20:x + 20] < 235].mean()  # noqa: E731
    assert lit(220, 220) > lit(420, 420)                  # lit from the upper left
