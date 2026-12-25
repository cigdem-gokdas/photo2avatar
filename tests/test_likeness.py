"""The face in the photo's proportions, the filled crown, the pose kept as in the photo, arms cut free."""

import numpy as np
import trimesh
from PIL import Image

from photo2avatar.blender.limbs import Limbs
from photo2avatar.post.align import FaceWarp, Projection, landmarks_3d, match_outline, reshape_face
from photo2avatar.post.crown import FACE_TOP, round_crown
from photo2avatar.post.light import FACE, OVAL, face_gain, relit, to_linear
from photo2avatar.post.split import split_limbs
from photo2avatar.post.texture import misread, under_skirt_top
from photo2avatar.prep import relight

PROJ = Projection(1000.0, 512.0, 512.0)


def ball(radius=0.1, sub=5):
    return trimesh.creation.icosphere(subdivisions=sub, radius=radius)


def face_px(rng, n=478, r=60):
    a, k = rng.uniform(0, 2 * np.pi, n), r * np.sqrt(rng.uniform(0, 1, n))
    return np.c_[512 + k * np.cos(a), 512 + k * np.sin(a)]


def test_reshape_face_moves_the_statue_onto_the_photo():
    m, geo = ball(), face_px(np.random.default_rng(0))
    wide = np.array([512, 512]) + (geo - 512) * [1.15, 0.95]             # the photo's face: wider and shorter
    lm = landmarks_3d(m, geo, PROJ)
    photo = np.c_[wide, -lm[:, 2] * PROJ.s]
    V = reshape_face(m.vertices, FaceWarp(PROJ, geo, wide), lm, photo)
    right = np.argmin(np.linalg.norm(m.vertices - [0.05, 0, np.sqrt(0.1**2 - 0.05**2)], axis=1))
    assert abs(V[right, 0] / m.vertices[right, 0] - 1.15) < 0.04
    assert np.abs(V[:, 2] - m.vertices[:, 2]).max() < 0.016              # the relief moves a little at most


def test_relight_brightens_the_dark_and_keeps_white():
    img = Image.fromarray(np.array([[[120, 90, 70], [255, 255, 255], [0, 0, 0]]], np.uint8))
    out = np.asarray(relight(img, 2.0)).astype(int)
    assert (out[0, 0] > [140, 105, 80]).all() and (out[0, 1] >= 254).all() and (out[0, 2] == 0).all()
    assert relight(img, 1) is img


class BallHead:
    """A template whose head is a ball of radius 1 with its face landmarks on the front."""

    def __init__(self):
        rng = np.random.default_rng(1)
        a, y = rng.uniform(-1, 1, 478), rng.uniform(-0.6, 0.3, 478)
        self.L = np.c_[np.sin(a) * np.sqrt(1 - y**2), y, np.cos(a) * np.sqrt(1 - y**2)]
        self.L[FACE_TOP] = [0, 0.3, np.sqrt(1 - 0.09)]

    def landmarks(self):
        return self.L.copy()

    def mesh(self, _):
        b = ball(1.0, 4)
        return np.asarray(b.vertices), np.asarray(b.faces)


def test_round_crown_fills_a_flat_top_and_leaves_a_good_one():
    tpl, lm = BallHead(), BallHead().L * 0.1
    fine = ball(0.115)
    assert round_crown(fine, lm, tpl)[1] == 0
    flat = ball(0.112)
    flat.vertices[:, 1] = np.minimum(flat.vertices[:, 1], 0.07)
    out, push = round_crown(flat, lm, tpl)
    assert push > 0.02 and out.vertices[:, 1].max() > 0.095
    low = flat.vertices[:, 1] < 0
    assert np.allclose(out.vertices[low], flat.vertices[low], atol=1e-6)


def rod(a, b, r):
    return trimesh.creation.cylinder(r, segment=np.array([a, b], float), sections=48)


def person(gap):
    """A trunk with two hanging arms `gap` metres away from it."""
    x = 0.15 + 0.04 + gap
    parts, J = [rod([0, 0.6, 0], [0, 1.4, 0], 0.15), rod([-x, 1.36, 0], [x, 1.36, 0], 0.045)], {}
    for side, s in (("left", 1), ("right", -1)):
        parts.append(rod([s * x, 1.38, 0], [s * x, 0.62, 0], 0.04))
        J |= {f"{side}_shoulder": np.array([s * x, 1.35, 0]), f"{side}_elbow": np.array([s * x, 1.08, 0]),
              f"{side}_wrist": np.array([s * x, 0.83, 0]), f"{side}_index": np.array([s * x, 0.76, 0])}
    return trimesh.boolean.union(parts, engine="manifold").subdivide_to_size(0.02), J


def loops(cut):
    """Number of separate outlines in (n, 2, 3) line pieces."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    _, at = np.unique(cut.reshape(-1, 3).round(7), axis=0, return_inverse=True)
    e = at.reshape(-1, 2)
    return connected_components(coo_matrix((np.ones(len(e)), e.T), shape=(at.max() + 1,) * 2), directed=False)[0]


def test_split_leaves_free_arms_alone():
    mesh, J = person(0.06)
    out = split_limbs(mesh, J)
    assert not out.arms and out.legs is None and not out.warnings


def test_split_cuts_a_touching_arm_free():
    mesh, J = person(-0.015)                                             # both arms sunk into the trunk
    out = split_limbs(mesh, J)
    assert set(out.arms) == {"left", "right"} and not out.warnings
    assert out.mesh.is_watertight and out.mesh.body_count == 1
    cut = trimesh.intersections.mesh_plane(out.mesh, [0, 1, 0], [0, 0.9, 0])
    assert loops(cut) == 3                                      # trunk and two arms, each closed


def test_under_skirt_top_spares_the_hands():
    J = {"left_hip": np.array([0.1, 0.9, 0]), "right_hip": np.array([-0.1, 0.9, 0]),
         "left_elbow": np.array([0.3, 1.1, 0]), "left_wrist": np.array([0.3, 0.85, 0]),
         "left_index": np.array([0.3, 0.78, 0])}
    P = np.array([[0, 0.8, 0.1], [0, 0.4, 0.1], [0.3, 0.75, 0.03], [0, 1.3, 0.1]])
    assert under_skirt_top(P, (0.5, J), np.zeros(4, int)).tolist() == [True, False, False, False]
    assert not under_skirt_top(P, None, np.zeros(4, int)).any()


def test_misread_takes_cloth_off_a_bare_arm():
    n = 12
    own, along = np.r_[np.ones(n, int), 0], np.zeros(n + 1)
    mine = np.r_[np.zeros(n - 2, int), 1, 1, 0]                          # material 0 is skin, 1 cloth
    uv = np.c_[np.arange(n + 1.0), np.zeros(n + 1)]
    wrong, behind = misread(own, along, uv, mine, np.ones(n + 1, bool), np.array([True, False]), 1000)
    assert wrong.tolist() == [False] * (n - 2) + [True, True, True] and behind.tolist() == [False] * n + [True]


def test_limbs_without_a_cut_own_nothing():
    own, _ = Limbs({}, None).owner(np.zeros((3, 3)))
    assert not own.any()


def oval_face(cx=512, cy=512, rx=60, ry=80):
    """478 landmarks: MediaPipe's outline where it belongs, the rest along the middle."""
    lm = np.tile([cx, cy], (478, 1)).astype(float)
    a = np.linspace(0, 2 * np.pi, len(OVAL), endpoint=False)
    lm[OVAL] = np.c_[cx + rx * np.sin(a), cy - ry * np.cos(a)]
    lm[0] = [cx, cy + 0.45 * ry]
    lm[168] = [cx, cy - 0.3 * ry]
    return lm


def test_match_outline_widens_the_head_and_leaves_the_face():
    m = ball()                                                           # 100 px radius; in the photo 120 wide
    yy, xx = np.mgrid[0:1024, 0:1024]
    alpha = ((((xx - 512) / 120) ** 2 + ((yy - 512) / 100) ** 2) < 1).astype(float)
    V = match_outline(m.vertices, np.asarray(m.faces), PROJ, alpha, oval_face())
    brow = np.abs(m.vertices[:, 1] - 0.03) < 0.004
    assert abs(np.ptp(V[brow, 0]) / np.ptp(m.vertices[brow, 0]) - 1.2) < 0.03
    inner = (np.abs(m.vertices[:, 0]) < 0.04) & (np.abs(m.vertices[:, 1]) < 0.03)
    assert np.abs(V[inner] - m.vertices[inner]).max() < 1e-3
    assert np.allclose(V[:, 1:], m.vertices[:, 1:])
    assert np.allclose(match_outline(m.vertices, np.asarray(m.faces), PROJ, 0 * alpha, oval_face()), m.vertices)


def test_face_gain_evens_a_side_light():
    yy, xx = np.mgrid[0:1024, 0:1024]
    lm = oval_face(rx=120, ry=160)
    face = ((xx - 512) / 120) ** 2 + ((yy - 512) / 160) ** 2 < 1
    parts = np.where(face, FACE, 0)
    shade = np.clip(0.65 + (xx - 512) / 500, 0.4, 0.9)[..., None]
    rgba = np.dstack([shade * [0.9, 0.7, 0.6], np.ones(face.shape)]).astype(np.float32)
    gain = face_gain(rgba, parts, lm)
    out = to_linear(relit(rgba[..., :3], gain)).mean(-1)
    was = to_linear(rgba[..., :3]).mean(-1)
    dark, light = (slice(430, 600), slice(420, 440)), (slice(430, 600), slice(590, 610))
    before, after = was[light].mean() / was[dark].mean(), out[light].mean() / out[dark].mean()
    assert before > 1.8 and after < 1 + 0.45 * (before - 1)
    assert np.allclose(gain[50, 50], 1)
    assert face_gain(rgba, np.zeros_like(parts), lm) is None
