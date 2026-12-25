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


def photo_of_two_garments():
    """A figure 40 px wide: blue shirt over grey trousers, the border 10 rows lower on the right outline."""
    rgba = np.zeros((300, 100, 4), np.float32)
    rgba[20:280, 30:70, 3] = 1
    rgba[20:280, 30:70, :3] = [0.3, 0.45, 0.8]
    rgba[150:280, 30:50, :3] = rgba[160:280, 50:70, :3] = [0.3, 0.3, 0.3]
    return rgba, np.where(rgba[..., 3] > 0, 4, 0).astype(np.uint8)


def test_tracks_split_at_arms_and_legs():
    from photo2avatar.post.hidden import tracks

    m = np.zeros((30, 40), bool)
    m[0:10, 10:30] = True
    m[10:30, 10:18] = m[10:30, 22:30] = True
    ts, ids = tracks(m)
    assert len(ts) == 3 and len(ts[0].a) == 10 and len(ts[1].a) == 20
    assert ids[20, 12] != ids[20, 25] and ids[20, 20] == -1


def test_materials_follow_the_outline_and_join_across_the_back():
    from photo2avatar.post.hidden import read_materials

    rgba, parts = photo_of_two_garments()
    m = read_materials(rgba, parts, rgba[..., 3] > 0.5)
    assert len(m.colour) == 2 and not m.skin.any()
    top = m.votes(np.array([[50.0, 60.0]])).argmax()
    rows = np.arange(120, 200)
    for x, border in ((31.0, 150), (50.0, 155), (68.0, 160)):
        v = m.votes(np.c_[np.full(len(rows), x), rows.astype(float)]).argmax(1)
        assert v[0] == top and v[-1] != top
        assert (np.diff((v == top).astype(int)) != 0).sum() == 1              # one border, no stray patches
        assert abs(rows[(v == top)].max() - border) <= 3


def test_materials_ignore_one_sided_light():
    from photo2avatar.post.hidden import read_materials

    rgba, parts = photo_of_two_garments()
    rgba[20:280, 30:70, :3] = [0.3, 0.45, 0.8]
    rgba[180:240, 30:50, :3] = np.array([0.3, 0.45, 0.8]) * 0.4                # one side in deep shadow
    rgba[40:90, 60:70, :3] = [0.9, 0.93, 1.0]                                  # a rim light on the other
    assert len(read_materials(rgba, parts, rgba[..., 3] > 0.5).colour) == 1


def test_spread_stops_at_a_crease():
    from photo2avatar.post.hidden import crease_graph, spread

    n = 41                                       # a strip that steps up at x = 0.6 (a hem seen from outside)
    x = np.linspace(0, 1, n)
    z = np.where(x < 0.6, 0.0, 0.05)
    V = np.array([[a, b, c] for b in (0.0, 0.05, 0.1) for a, c in zip(x, z, strict=True)])
    F = [t for r in range(2) for i in range(n - 1) for k in [r * n + i]
         for t in ([k, k + 1, k + n], [k + 1, k + n + 1, k + n])]
    m = trimesh.Trimesh(V, F, process=False)
    seeds = np.where(V[:, 0] < 0.05, 0, np.where(V[:, 0] > 0.95, 1, -1))
    lab = spread(crease_graph(m), seeds)
    assert abs(V[lab == 0, 0].max() - 0.6) < 0.06                               # not halfway, at 0.5


def test_strands_vary_round_the_head_only_gently():
    from photo2avatar.post.hidden import strands

    a = np.linspace(-np.pi, np.pi, 2000)
    P = np.c_[0.09 * np.sin(a), np.full(2000, 1.6), 0.09 * np.cos(a)]
    f = strands(P, (0.0, 0.0), 0.1)
    assert 0.02 < f.std() < 0.15 and abs(f.mean() - 1) < 0.05
    assert np.allclose(strands(np.array([[0.0, 1.7, 0.0]]), (0.0, 0.0), 0.1), 1.0)


def test_photo_weight_sees_the_inside_of_a_layer_poking_through():
    sheet = trimesh.Trimesh([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], [[0, 2, 1]], process=False)     # faces away
    rgba = np.ones((400, 400, 4))
    p = Projection(100.0, 200.0, 200.0)
    at, n = np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, -1.0]])
    assert photo_weight(sheet, at, n, rgba, p)[0][0] > 0.99
    front = trimesh.Trimesh([[-1, -1, 0.1], [1, -1, 0.1], [0, 1, 0.1]], [[0, 1, 2]], process=False)
    assert photo_weight(sheet + front, at, n, rgba, p)[0][0] == 0


def test_overlapping_uv_layers_get_their_own_charts():
    import importlib.util
    from pathlib import Path

    import photo2avatar

    path = Path(photo2avatar.__file__).parent / "blender" / "charts.py"
    spec = importlib.util.spec_from_file_location("charts", path)
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    # a strip of 4 quads folded back onto itself: the UVs of quads 0-1 and 2-3 coincide
    xs = [0, 1, 2, 1, 0]
    quads = [(i, i + 1) for i in range(4)]
    vert = np.array([t for i, j in quads for t in ([i, j, i + 5], [j, j + 5, i + 5])])
    uv_of = np.array([[x, 0.0] for x in xs] + [[x, 1.0] for x in xs], float)
    chart = c.split_overlaps(uv_of[vert], c.links_of(vert, uv_of[vert]))
    assert len(np.unique(chart[:4])) == 1 and len(np.unique(chart[4:])) == 1 and chart[0] != chart[4]
    # a triangle seen edge-on (no width in the UVs) is laid flat, at the others' scale, in a chart of its own
    xyz = np.concatenate([uv_of[vert], np.zeros((8, 3, 1))], 2)
    flat = uv_of[vert].copy()
    flat[7, :, 0] = flat[7, 0, 0]
    out, own = c.lay_flat(flat, xyz, chart)
    a, b = out[7, 1] - out[7, 0], out[7, 2] - out[7, 0]
    assert np.isclose(abs(a[0] * b[1] - a[1] * b[0]) / 2, 0.5) and (own == own[7]).sum() == 1
    assert np.allclose(out[:7], flat[:7])


def test_skin_gain_is_for_pale_skin_only():
    from photo2avatar.post.texture import CHROMA, skin_chroma

    pale, tanned, glow = skin_chroma(np.array([[0.9, 0.8, 0.76], [0.8, 0.6, 0.5], [0.6, 0.25, 0.1]]))
    assert pale > 0.95 * CHROMA and 0.95 < tanned < 1.15 and glow < 0.6


def person_with_arms_down():
    """A striped shirt (12 px repeat) over a green skirt, both arms against the body, hands on the skirt."""
    rgba = np.zeros((600, 300, 4), np.float32)
    rgba[40:560, 90:210, 3] = 1
    rgba[40:560, 90:210, :3] = [0.35, 0.42, 0.33]
    x = np.arange(90, 210)
    shirt = np.where((x // 6 % 2 == 0)[:, None], [0.6, 0.2, 0.3], [0.2, 0.18, 0.2])
    rgba[40:300, 90:210, :3] = shirt
    rgba[300:340, 90:110, :3] = shirt[:20]                                   # the sleeves end lower than the shirt
    rgba[300:340, 190:210, :3] = shirt[-20:]
    pose = {"left_elbow": [100, 200, 1.0], "left_wrist": [100, 335, 1.0], "left_index": [100, 370, 1.0],
            "right_elbow": [200, 200, 1.0], "right_wrist": [200, 335, 1.0], "right_index": [200, 370, 1.0]}
    return rgba, np.where(rgba[..., 3] > 0, 4, 0).astype(np.uint8), pose


def test_sleeve_and_skirt_beside_it_are_read_apart():
    from photo2avatar.post.hidden import read_materials

    rgba, parts, pose = person_with_arms_down()
    m = read_materials(rgba, parts, rgba[..., 3] > 0.5, pose)
    shirt, skirt = (m.votes(np.array([[150.0, y]])).argmax() for y in (150.0, 480.0))
    assert shirt != skirt
    assert m.votes(np.array([[150.0, 320.0]])).argmax() == skirt             # not the cuffs' stripes
    assert m.votes(np.array([[100.0, 320.0]])).argmax() != skirt             # the cuff
    assert m.hands[370, 100] and m.votes(np.array([[100.0, 375.0]])).argmax() == skirt    # behind the hand


def test_stripes_are_found_and_a_plain_garment_has_none():
    from photo2avatar.post.hidden import find_stripes, read_materials

    rgba, parts, _ = person_with_arms_down()
    m = read_materials(rgba, parts, rgba[..., 3] > 0.5)
    got = find_stripes(rgba, parts, m)
    assert len(got) == 1
    s = next(iter(got.values()))
    assert abs(s.period - 12) < 0.6 and s.profile.std() > 0.05
    rgba, parts = photo_of_two_garments()
    assert not find_stripes(rgba, parts, read_materials(rgba, parts, rgba[..., 3] > 0.5))


def test_pattern_tracks_go_on_through_the_armpits_but_not_through_the_crotch():
    from photo2avatar.post.hidden import sleeves_up, tracks

    m = np.zeros((90, 80), bool)
    m[0:30, 10:70] = True                                                    # shoulders
    m[30:60, 10:20] = m[30:60, 24:56] = m[30:60, 60:70] = True               # arm, torso, arm
    ts, ids = sleeves_up(*tracks(m))
    assert ids[10, 40] == ids[45, 40] and ids[10, 12] == ids[45, 12] and ids[10, 68] == ids[45, 68]
    legs = np.zeros((90, 80), bool)
    legs[0:30, 10:70] = True
    legs[30:90, 10:35] = legs[30:90, 45:70] = True
    ts, ids = sleeves_up(*tracks(legs))
    assert ids[10, 20] == ids[10, 60] != ids[60, 20]


def test_spot_on_the_outline_is_mended_and_a_band_stays():
    from photo2avatar.post.hidden import mend_outline

    rgba, parts = photo_of_two_garments()
    solid = rgba[..., 3] > 0.5
    rgba[210:217, 30:36, :3] = [0.8, 0.8, 0.85]
    out = mend_outline(rgba, parts, solid)
    assert np.abs(out[213, 32, :3] - 0.3).max() < 0.05
    assert np.allclose(out[213, 45], rgba[213, 45])
    rgba[210:217, 30:70, :3] = [0.8, 0.8, 0.85]
    assert np.allclose(mend_outline(rgba, parts, solid)[213, 50], rgba[213, 50])


def test_one_sided_light_does_not_turn_a_sleeve_into_skin():
    """Dark hair, a shirt whose right side lies in shade, bare arms: a window lights the person from the left."""
    from photo2avatar.post.hidden import read_materials

    rgba = np.zeros((400, 160, 4), np.float32)
    rgba[20:380, 40:120, 3] = 1
    rgba[20:80, 40:120, :3] = [0.6, 0.42, 0.33]                                # head and neck
    rgba[80:240, 40:120, :3] = [0.23, 0.33, 0.5]                               # the shirt ...
    rgba[80:240, 80:120, :3] = np.array([0.23, 0.33, 0.5]) * 0.7               # ... and its shaded side
    rgba[240:380, 40:120, :3] = [0.22, 0.27, 0.31]
    parts = np.where(rgba[..., 3] > 0, 4, 0).astype(np.uint8)
    parts[20:80, 40:120] = 2
    m = read_materials(rgba, parts, rgba[..., 3] > 0.5)
    left, right = (m.votes(np.array([[x, 160.0]])).argmax() for x in (42.0, 118.0))
    assert left == right and not m.skin[left]


def test_arms_touching_the_shirt_leave_no_band_of_skin_on_the_back():
    from photo2avatar.post.hidden import read_materials

    rgba = np.zeros((400, 200, 4), np.float32)
    skin, shirt = [0.7, 0.5, 0.42], [0.2, 0.35, 0.6]
    rgba[20:380, 60:140] = [*shirt, 1]
    rgba[60:260, 40:60] = rgba[60:260, 140:160] = [*skin, 1]                   # arms ...
    rgba[60:100, 40:60, :3] = rgba[60:100, 140:160, :3] = shirt                # ... with sleeves ...
    rgba[140:260, 60:66] = rgba[148:260, 134:140] = 0                          # ... that come free lower down
    parts = np.where(rgba[..., 3] > 0, 4, 0).astype(np.uint8)
    parts[100:260, 40:60] = parts[100:260, 140:160] = 2
    m = read_materials(rgba, parts, rgba[..., 3] > 0.5)
    assert not m.skin[m.votes(np.array([[100.0, 125.0]])).argmax()]
    assert m.skin[m.votes(np.array([[45.0, 125.0]])).argmax()] and m.skin[m.votes(np.array([[155.0, 125.0]])).argmax()]


def test_hair_past_its_label_is_no_garment():
    from photo2avatar.post.hidden import read_materials

    rgba, parts = photo_of_two_garments()
    rgba[20:80, 30:70, :3] = [0.2, 0.14, 0.12]
    parts[20:80, 32:68] = 1
    m = read_materials(rgba, parts, rgba[..., 3] > 0.5)
    assert len(m.colour) == 2


def test_a_skirt_in_a_stripes_colour_stays_a_skirt():
    from photo2avatar.post.hidden import find_stripes, one_garment, read_materials

    rgba, parts, _ = person_with_arms_down()
    rgba[300:340, 90:110, :3] = rgba[300:340, 190:210, :3] = [0.35, 0.42, 0.33]
    solid = rgba[..., 3] > 0.5
    m = read_materials(rgba, parts, solid)
    one_garment(m, find_stripes(rgba, parts, m))
    votes = m.votes(np.array([[150.0, 150.0], [150.0, 480.0]])).argmax(1)
    assert votes[0] != votes[1]
