import numpy as np
import pytest
import trimesh

from photo2avatar.post.align import EYE_GROUPS, FaceWarp, Projection, fit_projection, landmarks_3d
from photo2avatar.post.clean import IPD_M, LEFT_IRIS, RIGHT_IRIS, clean
from photo2avatar.post.texture import harmonic_fill, photo_weight, welded


def test_projection_roundtrip_and_after():
    p = Projection(400.0, 512.0, 500.0)
    P = np.array([[0.1, -0.2, 0.3], [-0.5, 0.4, 0.0]])
    assert np.allclose(p.unproject(p.px(P)), P[:, :2])
    k, t = 0.3, np.array([0.05, -0.1, 0.2])
    assert np.allclose(p.after(k, t).px(P * k + t), p.px(P))


def test_fit_projection_recovers_box():
    box = trimesh.creation.box((1.0, 2.0, 0.5))
    for _ in range(6):                                              # dense vertices, like a generated mesh
        box = box.subdivide()
    alpha = np.zeros((512, 512))
    alpha[106:406, 181:331] = 1                                     # 150 px/unit, centre (256, 256)
    p = fit_projection(np.asarray(box.vertices), alpha, work=256)
    assert p.iou > 0.95
    assert abs(p.s - 150) < 6 and abs(p.cx - 256) < 4 and abs(p.cy - 256) < 4


def head_with_eyes():
    m = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    m = m + trimesh.creation.icosphere(subdivisions=1, radius=0.05).apply_translation([3, 0, 0])   # floater
    lm = np.full((478, 3), np.nan)
    lm[RIGHT_IRIS] = [-0.3, 0.2, 0.93]
    lm[LEFT_IRIS] = [0.3, 0.2, 0.93]
    return m, lm


def test_clean_scale_floor_and_floaters():
    m, lm = head_with_eyes()
    r = clean(m, lm)
    assert r.removed_components == 1
    assert abs(r.k * 0.6 - IPD_M) < 1e-9
    assert abs(r.mesh.bounds[0, 1]) < 1e-6                         # cut bottom at y = 0
    assert r.mesh.is_watertight                                    # capped
    eyes = lm[[RIGHT_IRIS, LEFT_IRIS]] * r.k + r.t
    assert abs(eyes[:, 0].mean()) < 1e-9                           # x = 0 between the eyes


def test_clean_needs_eyes():
    m, lm = head_with_eyes()
    lm[LEFT_IRIS] = np.nan
    with pytest.raises(ValueError):
        clean(m, lm)


def test_landmarks_3d_hits_front():
    m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    p = Projection(100.0, 200.0, 200.0)
    out = landmarks_3d(m, np.array([[200.0, 200.0], [500.0, 500.0]]), p)
    assert np.allclose(out[0], [0, 0, 1], atol=0.02)
    assert np.isnan(out[1]).all()


def test_harmonic_fill_interpolates():
    m = trimesh.creation.box((1, 1, 1)).subdivide().subdivide()
    m, _ = welded(m)
    x = m.vertices[:, 0]
    known = np.abs(x) > 0.49
    seed = np.where(known[:, None], np.c_[x > 0, x > 0, x > 0].astype(float), 0.0)
    out = harmonic_fill(m, seed, known)
    assert np.allclose(out[known], seed[known])
    mid = np.abs(x) < 0.01
    assert ((out[mid, 0] > 0.2) & (out[mid, 0] < 0.8)).all()


def test_welded_merges_seam_duplicates():
    m = trimesh.creation.box((1, 1, 1))
    split = trimesh.Trimesh(m.vertices[m.faces].reshape(-1, 3), np.arange(len(m.faces) * 3).reshape(-1, 3),
                            process=False)
    w, inv = welded(split)
    assert len(w.vertices) == 8 and len(inv) == len(split.vertices)


def test_photo_weight_front_back_and_occlusion():
    m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    p = Projection(100.0, 200.0, 200.0)
    rgba = np.ones((400, 400, 4))
    rgba[..., :3] = 0.5
    P = np.array([[0, 0, 1.0], [0, 0, -1.0]])
    N = P.copy()
    w, c = photo_weight(m, P, N, rgba, p)
    assert w[0] > 0.99 and w[1] == 0                               # front seen, back hidden
    assert np.allclose(c[0], 0.5)


def test_facewarp_moves_features_and_fades():
    p = Projection(100.0, 0.0, 0.0)
    rng = np.random.default_rng(0)
    geo = rng.uniform(-50, 50, (478, 2)) + [500, 500]
    photo = geo + [6.0, -3.0]
    w = FaceWarp(p, geo, photo)
    inside = np.array([[5.0, -5.0, 0.0]])                          # pixel (500, 500)
    far = np.array([[50.0, -50.0, 0.0]])                           # pixel (5000, 5000)
    assert np.allclose(w.px(inside) - p.px(inside), [[6.0, -3.0]], atol=0.2)
    assert np.allclose(w.px(far), p.px(far))
    assert len(EYE_GROUPS) == 2


def test_wrapping_skin_open_collar_vs_arm():
    from photo2avatar.post.texture import wrapping_skin

    parts = np.zeros((20, 60), np.uint8)
    alpha = np.zeros((20, 60), np.float32)
    alpha[:, 10:50] = 1
    parts[:, 10:50] = 4                       # shirt
    parts[:, 28:32] = 2                       # open collar: skin with shirt on both sides
    parts[:, 10:14] = 2                       # an arm at the silhouette's edge
    w = wrapping_skin(parts, alpha)
    assert w[5, 11] and not w[5, 30]
    parts[:, 15:45] = 2                       # a bare midriff: most of the body's width
    assert wrapping_skin(parts, alpha)[5, 30]


def test_split_garments_by_hue_not_shade():
    from photo2avatar.post.texture import CLOTHES, GARMENT_LABEL0, split_garments

    n = 2000
    P = np.c_[np.zeros(n), np.linspace(0, 1, n), np.zeros(n)]
    lab = np.full(n, CLOTHES)
    known = np.ones(n, bool)
    shade = np.where(np.arange(n) < n // 2, 1.0, 0.55)[:, None]
    one = split_garments(lab, known, np.array([0.3, 0.45, 0.8]) * shade, P)     # one blue shirt, lit and shaded
    assert len(np.unique(one)) == 1 and one[0] == GARMENT_LABEL0
    cols = np.where(np.arange(n)[:, None] < n // 2, [0.3, 0.45, 0.8], [0.3, 0.3, 0.32])   # blue top, grey trousers
    two = split_garments(lab, known, cols, P)
    assert len(np.unique(two)) == 2 and two[0] != two[-1]


def test_part_fill_keeps_parts_apart():
    import trimesh

    from photo2avatar.post.texture import part_fill

    m = trimesh.creation.box(extents=(1, 2, 1)).subdivide().subdivide().subdivide()
    V = m.vertices
    top = V[:, 1] > 0
    known = V[:, 2] > 0.49                                  # the front face is seen
    labels = np.where(top, 40, 41)
    colors = np.where(top[:, None], [0.2, 0.3, 0.9], [0.3, 0.3, 0.3])
    out, lab = part_fill(m, np.where(known[:, None], colors, 0.0), known, labels, np.full((len(V), 3), 0.5))
    back = V[:, 2] < -0.49
    assert np.allclose(out[back & (V[:, 1] > 0.3)], [0.2, 0.3, 0.9], atol=0.02)
    assert np.allclose(out[back & (V[:, 1] < -0.3)], [0.3, 0.3, 0.3], atol=0.02)
