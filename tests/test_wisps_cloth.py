"""Thin hair is laid back, thick hair and faces stay; hidden cloth takes the weave of what the photo shows."""

import numpy as np
import trimesh

from photo2avatar.post.cloth import Cloth
from photo2avatar.post.wisps import hanging, lay_strands


class Front:
    """500 pixels a metre, the origin in the middle of a 256 px square."""

    def px(self, P):
        P = np.asarray(P, float)
        return np.c_[P[:, 0] * 500 + 128, 128 - P[:, 1] * 500]


def head_with_twig(length=0.02):
    ball = trimesh.creation.icosphere(subdivisions=5, radius=0.09)
    twig = trimesh.creation.cylinder(0.003, length, sections=12).apply_transform(
        trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])).apply_translation([0.095, 0, 0])
    m = trimesh.boolean.union([ball, twig], engine="manifold")
    return trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(m.vertices, m.faces, 0.006))


def test_a_twig_is_laid_onto_the_hair():
    m = head_with_twig()
    parts = np.zeros((256, 256), np.uint8)
    parts[60:200, 60:220] = 1
    out, n = lay_strands(m, parts, Front())
    assert n > 10 and m.bounds[1, 0] > 0.104 and out.bounds[1, 0] < 0.1
    ball = np.linalg.norm(m.vertices, axis=1) < 0.0901
    assert np.linalg.norm(out.vertices[ball] - m.vertices[ball], axis=1).max() < 0.004


def test_a_long_one_is_left_alone():
    m = head_with_twig(0.14)
    parts = np.ones((256, 256), np.uint8)
    assert lay_strands(m, parts, Front())[0].bounds[1, 0] == m.bounds[1, 0]


def test_what_is_no_hair_stays():
    m = head_with_twig()
    parts = np.full((256, 256), 3, np.uint8)
    parts[60:200, 60:120] = 1                                   # hair on the other side only
    out, _ = lay_strands(m, parts, Front())
    assert out.bounds[1, 0] == m.bounds[1, 0]


def test_a_hollow_bust_keeps_its_walls():
    out, inn = trimesh.creation.icosphere(4, 0.09), trimesh.creation.icosphere(4, 0.085)
    inn.invert()
    m = trimesh.util.concatenate([out, inn])
    parts = np.zeros((256, 256), np.uint8)
    parts[60:200, 60:220] = 1
    assert np.allclose(lay_strands(m, parts, Front())[0].vertices[:len(out.vertices)], out.vertices, atol=0.003)


def coat(print_=False):
    rng = np.random.default_rng(0)
    a = np.zeros((256, 256, 4), np.float32)
    weave = np.repeat(rng.uniform(0.85, 1.15, (256, 64)), 4, 1)[..., None]
    a[40:230, 60:200, :3] = (np.array([0.2, 0.3, 0.55]) * weave)[40:230, 60:200]
    a[40:230, 60:200, 3] = 1
    if print_:
        a[100:140, 100:150, :3] = (0.9, 0.2, 0.1)
    return a, np.where(a[..., 3] > 0, 4, 0)


def back(n=400):
    x, y = np.meshgrid(np.linspace(-0.1, 0.1, 40), np.linspace(-0.12, 0.12, 40))
    return np.c_[x.ravel(), y.ravel(), np.full(x.size, -0.1)], np.tile([0, 0, -1.0], (x.size, 1))


def test_the_back_has_the_weave_of_the_front():
    a, parts = coat()
    P, N = back()
    f = Cloth(a, parts, 200).at(P, N, Front(), np.array([0.2, 0.3, 0.55]))
    assert 0.03 < f.std() < 0.2 and abs(f.mean() - 1) < 0.05
    assert np.allclose(Cloth(a, parts, 200).at(P, N, Front(), np.array([0.9, 0.9, 0.9])), 1)    # another garment's


def test_a_print_does_not_show_on_the_back():
    a, parts = coat(print_=True)
    P, N = back()
    f = Cloth(a, parts, 200).at(P, N, Front(), np.array([0.2, 0.3, 0.55]))
    uv = Front().px(P)
    on = (uv[:, 0] > 100) & (uv[:, 0] < 150) & (uv[:, 1] > 100) & (uv[:, 1] < 140)
    assert np.allclose(f[on], 1, atol=0.02)


def test_long_hair_on_the_back_is_what_stands_out():
    x, y = np.meshgrid(np.linspace(-0.2, 0.2, 81), np.linspace(1.0, 1.4, 81))
    z = np.where((np.abs(x) < 0.05) & (y > 1.25), -0.13, -0.1)
    V = np.c_[x.ravel(), y.ravel(), z.ravel()]
    assert np.array_equal(hanging(V, 1.4, 0, 0.08), z.ravel() < -0.12)
    V[:, 2] = -0.1
    assert not hanging(V, 1.4, 0, 0.08).any()


def test_a_collar_does_not_show_on_the_back():
    a, parts = coat()
    a[60:72, 70:190, :3] *= 0.6                                  # its shadow, twelve pixels high
    P, N = back()
    f = Cloth(a, parts, 200).at(P, N, Front(), np.array([0.2, 0.3, 0.55]))
    uv = Front().px(P)
    on = (uv[:, 1] > 61) & (uv[:, 1] < 71) & (uv[:, 0] > 85) & (uv[:, 0] < 175)
    assert on.sum() > 10 and f[on].mean() > 0.93
