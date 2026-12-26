"""Hair as an object of its own: a volume and locks over a head that is skin all round."""

import numpy as np
import pytest
import trimesh
from PIL import Image

from photo2avatar.rig import tuck
from photo2avatar.rig.hair import atlas, bare_head, comb, dress, hug, true_share, volume

HAIR, SKIN = np.array([0.2, 0.12, 0.08]), np.array([0.8, 0.6, 0.5])


def ball(radius=0.1, level=5):
    m = trimesh.creation.icosphere(subdivisions=level, radius=radius)
    m.apply_translation([0, 1.6, 0])
    return m


def cap(P):
    """Hair on top and at the back."""
    return ((P[:, 1] > 1.64) | (P[:, 2] < -0.02)) & (P[:, 1] > 1.55)


def statue():
    """A ball with hair, its texture an atlas of the directions; and the share of hair per vertex."""
    m = ball()
    d = (m.vertices - [0, 1.6, 0]) / 0.1
    uv = np.c_[np.arctan2(d[:, 0], d[:, 2]) / (2 * np.pi) + 0.5, d[:, 1] / 2 + 0.5]
    y, x = np.mgrid[:256, :256] + 0.5
    up = 1 - y / 128
    a = (x / 256 - 0.5) * 2 * np.pi
    P = np.c_[np.zeros(256 * 256), 1.6 + 0.1 * up.ravel(), (0.1 * np.sqrt(1 - up ** 2) * np.cos(a)).ravel()]
    img = np.where(cap(P)[:, None], HAIR, SKIN).reshape(256, 256, 3)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray((img * 255).astype(np.uint8)))
    m.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    return m, cap(m.vertices).astype(float)


def landmarks():
    L = np.zeros((478, 3))
    L[:, 1:] = 1.6, 0.1
    L[10], L[152] = [0, 1.64, 0.09], [0, 1.52, 0.08]
    L[234], L[454] = [-0.1, 1.6, 0], [0.1, 1.6, 0]
    return L


def test_the_volume_is_the_hair_and_only_that():
    m, share = statue()
    colour = np.where(share[:, None] > 0.5, HAIR, SKIN)
    share[np.argmin(np.linalg.norm(m.vertices - [0, 1.5, 0], axis=1))] = 1       # a scrap under the chin
    wrong = (m.vertices[:, 1] > 1.6) & (m.vertices[:, 2] > 0.08)                 # skin labelled as hair
    share[wrong] = 1
    gap = np.linalg.norm(m.vertices - [0, 1.6, -0.1], axis=1) < 0.006            # and hair labelled as skin
    share[gap] = 0
    share = true_share(m.vertices, m.faces, colour, share, SKIN, 1.4, np.zeros(len(share), bool))
    assert (share[gap] == 1).all() and share[wrong & (m.vertices[:, 1] < 1.63)].max() < 0.5
    hair = volume(m.vertices, m.faces, colour, share)
    assert hair.vertices[:, 1].min() > 1.54
    assert np.linalg.norm(hair.metadata["colour"] - HAIR, axis=1).max() < 0.05
    low = hair.vertices[:, 1] < 1.63
    assert low.any() and not (low & (hair.vertices[:, 2] > 0.02)).any()


def test_a_shoulder_in_the_hairs_colour_is_no_hair():
    m, share = statue()
    n = len(share)
    share = true_share(m.vertices, m.faces, np.tile(HAIR, (n, 1)), np.ones(n), SKIN, 1.8, np.zeros(n, bool))
    up = m.vertex_normals[:, 1]
    assert share[up > 0.7].max() == 0 and share[(up > -0.3) & (up < 0.4)].min() == 1


def test_light_ends_of_dark_hair_are_hair():
    m = ball()
    V = np.asarray(m.vertices)
    share = (V[:, 2] < 0.03).astype(float)
    ends = np.array([0.62, 0.46, 0.32])
    colour = np.where(share[:, None] > 0, HAIR + (ends - HAIR) * ((1.64 - V[:, 1:2]) / 0.08).clip(0, 1), SKIN)
    kept = true_share(V, m.faces, colour, share, SKIN, 1.4, np.zeros(len(share), bool))
    assert kept[(share > 0) & (V[:, 2] < 0.02)].min() > 0.5 and kept[share == 0].max() == 0


def test_no_hair_is_no_volume():
    m, share = statue()
    assert volume(m.vertices, m.faces, np.tile(SKIN, (len(share), 1)), 0 * share) is None
    assert dress(m, 0 * share, landmarks(), np.zeros(len(m.faces), bool), SKIN, m.vertices * 0.9) is None


def test_tufts_all_over_are_no_volume():
    """Thinning hair in many small pieces, none of them big enough to count."""
    m, share = statue()
    tufts = np.random.default_rng(0).normal(size=(80, 3))
    tufts = [0, 1.6, 0] + 0.1 * tufts / np.linalg.norm(tufts, axis=1, keepdims=True)
    share = (np.linalg.norm(m.vertices[:, None] - tufts, axis=2).min(1) < 0.005).astype(float)
    colour = np.where(share[:, None] > 0.5, HAIR, SKIN)
    share = true_share(m.vertices, m.faces, colour, share, SKIN, 1.4, np.zeros(len(share), bool))
    assert volume(m.vertices, m.faces, colour, share) is None


def test_the_new_hair_is_known_as_hair():
    """What is not in this list moves with the mouth and shines like skin."""
    m, share = statue()
    out, under = dress(m, share, landmarks(), np.ones(len(m.faces), bool), SKIN, m.vertices * 0.9 + [0, 0.16, 0])
    from scipy.spatial import cKDTree

    assert cKDTree(under.metadata["hair"]).query(out.vertices)[0].max() < 1e-6


@pytest.mark.parametrize("long, deep", [(True, 0.03), (False, 0.005)])
def test_locks_lie_on_the_volume_and_run_down(long, deep):
    m, share = statue()
    hair = volume(m.vertices, m.faces, np.where(share[:, None] > 0.5, HAIR, SKIN), share)
    locks = comb(hair, np.array([0, 1.7, 0]), 0.09, 1.64, long, deep)
    away = np.linalg.norm(locks["V"] - [0, 1.6, 0], axis=1) - 0.1
    assert np.percentile(np.abs(away), 95) < 0.012
    first, last = (locks["V"][np.abs(locks["uv"][:, 1] - v) < 1e-6] for v in (0, 1))
    assert first[:, 1].mean() > last[:, 1].mean() + 0.005
    n = locks["lock"].max() + 1
    assert n > 50 and len(locks["colours"]) == n


def test_a_dressed_statue_has_one_texture_and_no_old_hair_on_top():
    m, share = statue()
    drop = m.triangles_center[:, 2] > 0.08
    out, under = dress(m, share, landmarks(), drop, SKIN, m.vertices * 0.9 + [0, 0.16, 0])
    assert np.isfinite(out.vertices).all() and out.visual.uv.min() >= 0 and out.visual.uv.max() <= 1
    assert out.faces.max() < len(out.vertices)
    skin = np.linalg.norm(out.triangles_center - [0, 1.6, 0.1], axis=1) < 0.01
    assert not skin.any()                                                        # `drop` is gone
    assert len(under.vertices) == len(under.metadata["colour"])


def test_the_cut_edge_goes_under_the_head():
    shell, head = ball(0.104), ball(0.1)
    drop = shell.triangles_center[:, 1] > 1.6
    V = tuck(shell, drop, np.zeros(len(shell.vertices)), head)
    far = np.linalg.norm(V - [0, 1.6, 0], axis=1)
    y = shell.vertices[:, 1]
    assert (far[np.abs(y - 1.6) < 0.002] < 0.1).all()
    assert np.allclose(V[y < 1.57], shell.vertices[y < 1.57])
    hair = tuck(shell, drop, np.ones(len(shell.vertices)), head)
    assert np.allclose(hair, shell.vertices)


def test_the_head_is_skin_under_the_hair():
    m, share = statue()
    img = np.asarray(m.visual.material.baseColorTexture) / 255
    X, T = np.asarray(m.vertices), np.asarray(m.faces)
    tri_uv = np.asarray(m.visual.uv)[T]
    T, tri_uv = (a[np.ptp(tri_uv[..., 0], axis=1) < 0.5] for a in (T, tri_uv))
    far_off = trimesh.Trimesh(X + [0, 1, 0], T, process=False)
    out = bare_head(img, X, T, tri_uv, np.ones(len(X), bool), X[:, 2] > 0.06, far_off, 1.66, -1.0)
    back = out[118:138, 4:20]
    assert np.abs(back - SKIN).max() < 0.08


def test_the_inside_of_a_hollow_neck_is_hidden():
    from photo2avatar.rig.hair import hidden

    stand = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    out = trimesh.creation.cylinder(0.06, 0.3, sections=64, transform=stand).subdivide_to_size(0.012)
    inside = trimesh.creation.cylinder(0.05, 0.28, sections=64, transform=stand).subdivide_to_size(0.012)
    inside.invert()
    both = trimesh.util.concatenate([out, inside])
    gone = hidden(both.vertices, both.faces, both.vertex_normals, np.zeros((0, 3)))
    under = both.vertex_normals[:, 1] < -0.5                       # nobody looks from there
    n = len(out.vertices)
    assert not gone[:n][~under[:n]].any() and gone[n:].all()


def test_no_locks_on_an_ear_that_shows():
    from photo2avatar.post import EAR_L, EAR_R
    from photo2avatar.rig import bare_ears

    head = trimesh.creation.icosphere(subdivisions=5, radius=0.09)
    L = np.zeros((478, 3))
    L[[EAR_L, EAR_R], 0] = 0.08, -0.08
    V = np.asarray(head.vertices)
    ear = (np.abs(V[:, 0]) > 0.077) & (np.abs(V[:, 1]) < 0.03) & (np.abs(V[:, 2] + 0.015) < 0.02)
    share = np.where(V[:, 1] > 0.02, 1.0, 0.0)                     # short hair that reaches the top of the ears
    assert bare_ears(head, share, L)[ear].max() == 0 and bare_ears(head, share, L)[V[:, 1] > 0.05].min() == 1
    assert np.array_equal(bare_ears(head, np.ones(len(V)), L), np.ones(len(V)))         # long hair over them stays


def test_the_palette_keeps_colours_and_neighbours():
    from photo2avatar.rig.hair import palette

    t = np.linspace(0, 1, 200)[:, None]
    colour = (1 - t) * HAIR + t * (np.array(HAIR) * [1.4, 1.1, 0.9])
    img, at = palette(colour, 256)
    x, y = at.astype(int).T
    assert np.abs(img[y, x] - colour).max() < 0.01 and np.linalg.norm(np.diff(at, axis=0), axis=1).max() < 1


def test_short_hair_closes_in_on_the_head_at_its_border():
    m, share = statue()
    hair = volume(m.vertices, m.faces, np.where(share[:, None] > 0.5, HAIR, SKIN), share)
    skull = ball(0.085).vertices
    before = hair.vertices.copy()
    hug(hair, np.asarray(skull), 1.4, -1.0, 0.005)
    off = np.linalg.norm(hair.vertices - [0, 1.6, 0], axis=1) - 0.085
    rim = np.unique(hair.metadata["border"])
    assert off[rim].max() < 0.009
    crown = before[:, 1] > 1.69
    assert np.allclose(hair.vertices[crown], before[crown], atol=1e-3)


def test_scraps_on_the_jaw_go_and_the_neck_stays():
    from photo2avatar.rig import over_face

    head = ball(0.08)
    head = head.submesh([np.nonzero(head.triangles_center[:, 1] > 1.5)[0]], append=True)
    scraps = ball(0.083)
    out = over_face(scraps, head, 1.55, 0.0)
    mid = scraps.triangles_center
    assert out[(mid[:, 1] > 1.56) & (mid[:, 2] > 0.01)].all() and not out[(mid[:, 1] < 1.54) | (mid[:, 2] < 0)].any()
    assert not over_face(ball(0.095), head, 1.55, 0.0).any()


def test_a_red_lock_does_not_show_at_the_edge_of_a_brown_one():
    locks = {"colours": np.repeat(np.array([HAIR, [0.8, 0.05, 0.05], HAIR, HAIR])[:, None], 8, 1),
             "lock": np.arange(4), "uv": np.zeros((4, 2))}
    img, at = atlas(locks, 256)
    brown = at[[0, 2, 3]].astype(int)
    for x, y in brown:
        near = img[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2]
        assert (near[..., 0] / near[..., 1].clip(0.01)).max() < 3
