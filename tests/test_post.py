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
