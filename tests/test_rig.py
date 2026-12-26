import numpy as np
import pytest

from photo2avatar.rig.fit import graph_laplacian, inside_polygon, sstep, umeyama
from photo2avatar.rig.texture import pick_eye_texture, rasterize


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(50, 3))
    th = 0.4
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    B = 1.7 * A @ R.T + [0.1, -2.0, 0.5]
    s, R2, t = umeyama(A, B)
    assert abs(s - 1.7) < 1e-9 and np.allclose(R2, R) and np.allclose(t, [0.1, -2.0, 0.5])


def test_graph_laplacian_is_a_membrane():
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    K = graph_laplacian(4, tris).toarray()
    assert np.allclose(K, K.T) and np.allclose(K.sum(1), 0)
    assert K[0, 0] == 3 and K[1, 3] == 0                     # 1 and 3 are not joined by an edge


def test_inside_polygon_skips_missing_points_and_grows():
    square = np.array([[0, 0], [1, 0], [np.nan, np.nan], [1, 1], [0, 1]], float)
    pts = np.array([[0.5, 0.5], [1.05, 0.5], [2, 2]])
    assert inside_polygon(pts, square).tolist() == [True, False, False]
    assert inside_polygon(pts, square, grow=0.1).tolist() == [True, True, False]


def test_sstep_ends():
    assert sstep(0, 1, -1) == 0 and sstep(0, 1, 2) == 1 and sstep(0, 1, 0.5) == 0.5


def test_rasterize_lower_left_half():
    uv = np.array([[[0, 0], [1, 0], [0, 1]]], float)          # v up: covers the lower-left half of the image
    tri, bary = rasterize(uv, 64)
    cov = (tri == 0).mean()
    assert 0.45 < cov < 0.56
    assert tri[63, 0] == 0 and tri[0, 63] == -1             # bottom-left in, top-right out
    assert np.allclose(bary[tri == 0].sum(1), 1, atol=1e-4)


def test_rasterize_skips_nan_triangles():
    uv = np.full((1, 3, 2), np.nan)
    tri, _ = rasterize(uv, 16)
    assert (tri == -1).all()


def test_pick_eye_texture():
    cands = {"brown": np.array([0.35, 0.2, 0.12]), "blue": np.array([0.3, 0.45, 0.65]),
             "green": np.array([0.3, 0.45, 0.3])}
    assert pick_eye_texture(np.array([0.12, 0.2, 0.3]), cands) == "blue"     # dark blue still blue
    assert pick_eye_texture(np.array([0.5, 0.3, 0.2]), cands) == "brown"
    assert pick_eye_texture(None, cands) == "brown"


def test_compress_without_node_copies(tmp_path, monkeypatch):
    from photo2avatar import doctor, export

    monkeypatch.setattr(doctor, "find_node", lambda: None)
    src = tmp_path / "a.glb"
    src.write_bytes(b"glTF")
    assert export.compress(src, tmp_path / "b.glb") is False
    assert (tmp_path / "b.glb").read_bytes() == b"glTF"


def test_motions_on_the_template():
    """idle/wave/turn on the template rig (needs Blender and the downloaded template; skipped otherwise)."""
    import json
    from pathlib import Path

    from photo2avatar import blender
    from photo2avatar.doctor import find_blender
    from photo2avatar.rig.template import template_dir

    blend = template_dir() / "template.blend"
    if not find_blender() or not blend.exists():
        pytest.skip("needs Blender and the template")
    here = Path(__file__).resolve().parent
    import subprocess
    out = subprocess.run([find_blender(), "-b", str(blend), "-P", str(here / "blender" / "check_motions.py"), "--",
                          str(Path(blender.__file__).parent / "motions.py")], capture_output=True, text=True,
                         timeout=600).stdout
    line = next(x for x in out.splitlines() if x.startswith("RESULT "))
    r = json.loads(line[7:])
    assert r["made"] == ["idle", "nod", "shake", "wave", "turn", "ok", "handup", "thumbsup", "shrug", "namaste",
                         "walk", "tap"]
    # the waving wrist is a little under the skull's joint (level with the ears), so the hand is beside the head;
    # any higher and the upper arm pulls the shirt up with it
    assert -0.09 < r["hand_above_head"] < 0.04
    assert r["hips_forward_y"] > 0.9                          # halfway through the turn the hips face backwards
    assert r["tracks"]["wave"] == ["Head", "LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm",
                                   "RightHand", "RightShoulder", "Spine2"]
    assert "Head" not in r["tracks"]["turn"]                  # a clip animates only its own bones
    assert r["hands_below_hips"] > 0.03                       # idle lowers the arms (A-pose: above the hips)
    assert r["hands_out"] > 0.12                              # ... beside the body, not into it
    assert r["ok_thumb_front"] > 0.01                      # before the palm, not behind the hand
    assert r["ok_tip_gap"] < 0.02 and r["ok_hand_up"] > -0.05   # OK: thumb meets index, hand at shoulder
    assert r["thumb_up"] > 0.035 and r["fist"] < 0.06          # thumb up, every fingertip at the palm
    assert r["palms_apart"] < 0.06 and r["fingers_up"] > 0.1
    assert r["shrug_wide"] > 0.6 and r["shoulders_up"] > 0.01 and r["handup"] > 0
    assert r["nod_down"] > 0.15                                # the nod tips the face down
    assert r["walk_step"] > 0.02 and r["walk_uneven"] < 0.15 * r["walk_step"]     # the planted foot goes back evenly
    assert r["walk_lift"] < 0.012                              # ... and stays on the floor
    assert r["tap_out"] > 0.4 and abs(r["tap_height"]) < 0.15 and r["tap_first"] > 0.03     # index finger first


def _eye_scene():
    """Two rings of skin points round two eyes, as the arrays eye_blocks takes."""
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    ring = np.c_[0.02 * np.cos(a), 0.012 * np.sin(a), np.zeros(40)]
    V = np.vstack([ring + [-0.032, 0, 0], ring + [0.032, 0, 0]])
    reg = {"eye_ring": np.ones(80, bool), "face": np.ones(80, bool)}
    return V, reg, np.array([[-0.032, 0, -0.01], [0.032, 0, -0.01]])


def test_eye_blocks_scale_and_move_each_eye_as_one_piece():
    from photo2avatar.rig.fit import eye_blocks

    V, reg, c = _eye_scene()
    X = V.copy()
    X[:40] = c[0] + 1.1 * (V[:40] - c[0]) + [0.003, 0.001, -0.002]
    X[40:] += [0.0, 0.0, 0.004]
    right, left = eye_blocks(V, V, X, reg, c, np.ones(80, bool), np.eye(3))
    assert np.isclose(right["k"], 1.1) and np.allclose(right["move"], [0.003, 0.001, -0.002])
    assert np.isclose(left["k"], 1.0) and np.allclose(left["move"], [0.0, 0.0, 0.004])


def test_eye_under_a_fringe_mirrors_the_other():
    from photo2avatar.rig.fit import eye_blocks

    V, reg, c = _eye_scene()
    X = V + [0.002, 0.001, -0.003]
    trust = np.r_[np.zeros(40, bool), np.ones(40, bool)]        # the right eye's ring is hair
    right, left = eye_blocks(V, V, X, reg, c, trust, np.eye(3))
    assert np.allclose(left["move"], [0.002, 0.001, -0.003])
    assert np.allclose(right["move"], [-0.002, 0.001, -0.003])


def test_mouth_lining_goes_back_behind_the_skin():
    from photo2avatar.rig.fit import seat_cavity, skin_depth

    def sheet(z):
        g = np.linspace(-0.03, 0.03, 13)
        x, y = np.meshgrid(g, g)
        i = np.arange(12 * 13).reshape(12, 13)[:, :12].ravel()
        return np.c_[x.ravel(), y.ravel(), np.full(169, z)], np.vstack([np.c_[i, i + 1, i + 13],
                                                                       np.c_[i + 1, i + 14, i + 13]])
    (A, ta), (B, tb) = sheet(0.0), sheet(-0.01)                # skin, and the lining 1 cm behind it
    V, T = np.vstack([A, B]), np.vstack([ta, tb + len(A)])
    cavity = np.r_[np.zeros(len(A), bool), np.ones(len(B), bool)]
    reg = {"face": ~cavity, "lips": np.zeros(len(V), bool), "cavity": cavity}
    X = V.copy()
    X[~cavity, 2] -= 0.015                                      # the fit sank the skin past the lining
    assert seat_cavity(V, X, T, reg, np.eye(3), 1.0) > 0.007
    inner = np.abs(X[cavity][:, :2]).max(1) < 0.028
    d = skin_depth(X[cavity][inner], X, ta, np.array([0.0, 0.0, 1.0]))
    assert (d > 0.0029).all()


def test_ear_flap_is_the_thin_part_only():
    import trimesh

    from photo2avatar.rig import ear_flap

    skull = trimesh.creation.box((0.14, 0.2, 0.18)).subdivide().subdivide().subdivide()
    ear = trimesh.creation.box((0.03, 0.05, 0.005)).subdivide().subdivide()
    ear.apply_translation([0.09, 0, 0])
    m = trimesh.util.concatenate([skull, ear])
    V, N = np.asarray(m.vertices), np.asarray(m.vertex_normals)
    got = ear_flap(V, N, m, V[:, 0] > 0.06)
    assert got[V[:, 0] > 0.08].mean() > 0.9
    assert not got[(V[:, 0] < 0.071) & (np.abs(V[:, 1]) > 0.04)].any()


def test_paint_skin_changes_only_weighted_and_unlike_texels():
    import trimesh
    from PIL import Image

    from photo2avatar.rig.texture import paint_skin, statue_texture

    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    img = np.full((64, 64, 3), 120, np.uint8)
    img[:, 32:] = 30                                             # the right half is hair-dark
    m = trimesh.Trimesh(V, [[0, 1, 2], [0, 2, 3]], process=False)
    m.visual = trimesh.visual.TextureVisuals(uv=V[:, :2], material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(img)))
    ref = np.full((4, 3), 125 / 255)
    paint_skin(m, np.zeros(4), ref)
    assert np.allclose(statue_texture(m) * 255, img, atol=1)
    paint_skin(m, np.ones(4), ref)
    out = statue_texture(m) * 255
    # the skin right beside the hair is painted too: its blurred fringe
    assert np.allclose(out[:, :27], 120, atol=1) and np.allclose(out[:, 34:], 125, atol=2)


def test_tone_texture_scales_in_linear_light(tmp_path):
    from PIL import Image

    from photo2avatar.rig.texture import tone_texture

    Image.new("RGBA", (8, 8), (188, 188, 188, 90)).save(tmp_path / "a.png")      # 188 is 0.5 in linear light
    tone_texture(tmp_path / "a.png", tmp_path / "b.png", (0.5, 0.5, 0.0), 4)
    out = Image.open(tmp_path / "b.png")
    r, g, b, a = out.getpixel((1, 1))
    assert out.size == (4, 4) and abs(r - 137) <= 1 and r == g and b == 0 and a == 90


def test_recolour_eye_keeps_pattern_takes_colour(tmp_path):
    from PIL import Image

    from photo2avatar.rig.texture import IRIS_CENTRES, recolour_eye

    W = 256
    rng = np.random.default_rng(1)
    base = np.full((W, W, 3), 0.85, np.float32)
    ys, xs = np.mgrid[0:W, 0:W]
    for cx, cy in IRIS_CENTRES:
        d = np.hypot((xs + 0.5) / W - cx, (ys + 0.5) / W - cy)
        iris = (d < 0.1) & (d > 0.05)
        base[iris] = np.array([0.45, 0.45, 0.45]) * rng.uniform(0.7, 1.3, (iris.sum(), 1))  # a grey iris
    Image.fromarray((base * 255).astype(np.uint8)).save(tmp_path / "eye.png")
    t = recolour_eye(tmp_path / "eye.png", np.array([0.4, 0.25, 0.15]), tmp_path / "out.png")
    out = np.asarray(Image.open(tmp_path / "out.png"), np.float32) / 255
    d = np.hypot((xs + 0.5) / W - IRIS_CENTRES[0][0], (ys + 0.5) / W - IRIS_CENTRES[0][1])
    ring = (d < 0.09) & (d > 0.06)
    assert t[0] > t[2] and np.median(out[ring][:, 0]) > np.median(out[ring][:, 2]) + 0.03   # brownish now
    d2 = np.hypot((xs + 0.5) / W - IRIS_CENTRES[1][0], (ys + 0.5) / W - IRIS_CENTRES[1][1])
    assert np.allclose(out[(d > 0.2) & (d2 > 0.2)], 0.85, atol=0.01)                  # the white untouched
    lum = out[ring] @ [0.2126, 0.7152, 0.0722]
    assert lum.std() > 0.02                                                              # the pattern kept


def test_a_green_pattern_does_not_turn_brown_eyes_green(tmp_path):
    from PIL import Image

    from photo2avatar.rig.texture import recolour_eye

    Image.fromarray(np.full((128, 128, 3), (70, 130, 80), np.uint8)).save(tmp_path / "eye.png")
    brown = recolour_eye(tmp_path / "eye.png", np.array([0.38, 0.26, 0.2]), tmp_path / "a.png")
    green = recolour_eye(tmp_path / "eye.png", np.array([0.3, 0.33, 0.25]), tmp_path / "b.png")
    assert brown[0] > brown[1] and green[1] > green[0]


def test_dive_shell_takes_the_cut_edge_under_the_template():
    import trimesh

    from photo2avatar.rig import SHELL_DIVE_FADE_M, SHELL_DIVE_M, dive_shell

    # a 6 cm statue sheet facing +z with 2 mm cells; the template face covers its middle, fitted 1 mm in front
    g = np.linspace(-0.03, 0.03, 31)
    xx, yy = np.meshgrid(g, g)
    V = np.c_[xx.ravel(), yy.ravel(), np.zeros(xx.size)]
    i = np.arange(30)[:, None] * 31 + np.arange(30)[None, :]
    F = np.concatenate([np.c_[i.ravel(), i.ravel() + 1, i.ravel() + 32], np.c_[i.ravel(), i.ravel() + 32,
                                                                                 i.ravel() + 31]])
    statue = trimesh.Trimesh(V, F, process=False)
    body = trimesh.Trimesh(V + [0, 0, 0.001], F, process=False)
    c = statue.triangles_center
    keep = np.abs(c[:, :2]).max(1) > 0.01                       # a square hole in the middle
    out = dive_shell(statue, keep, body).vertices
    used = np.unique(F[keep])
    rim = used[np.abs(V[used, :2]).max(1) <= 0.0101]
    assert np.allclose(out[rim, 2], 0.001 - SHELL_DIVE_M)       # the edge sits SHELL_DIVE_M behind the face
    far = used[np.abs(V[used, :2]).max(1) > 0.01 + SHELL_DIVE_FADE_M]
    assert np.allclose(out[far], V[far])                         # the rest of the statue is untouched
    assert (out[:, 2] <= 1e-12).all()                            # nothing is pulled forward


def test_neck_column_drops_the_shoulder_flaps():
    from photo2avatar.rig import neck_column

    neck = np.array([0.0, 1.4, 0.0])
    V = np.array([[0.0, 1.38, 0.05], [0.15, 1.38, -0.03], [0.15, 1.6, 0.0]])     # throat, shoulder, ear height
    assert neck_column(V, neck).tolist() == [True, False, True]


def test_hands_under_sleeves_take_the_hands_own_colour_not_tanned_legs():
    from photo2avatar.rig import hand_skin

    rgba = np.zeros((400, 200, 4))
    rgba[20:380, 50:150] = [0.3, 0.3, 0.6, 1]
    parts = np.where(rgba[..., 3] > 0, 4, 0)
    rgba[250:380, 60:140, :3] = [0.7, 0.45, 0.35]
    parts[250:380, 60:140] = 2
    rgba[180:210, 50:75, :3] = [0.85, 0.75, 0.7]
    parts[180:210, 50:75] = 2
    pose = {"left_elbow": [62, 100, 1.0], "left_wrist": [62, 178, 1.0], "left_index": [62, 205, 1.0]}
    rgb, bare = hand_skin(rgba, parts, pose)
    assert np.allclose(rgb, [0.85, 0.75, 0.7]) and not bare


def test_the_lips_edge_has_no_black_line_from_the_closed_mouth():
    from photo2avatar.rig import lip_rim

    T = np.array([[0, 1, 2], [1, 2, 3], [3, 4, 5]])
    mouth = np.array([True, False, False, False, False, False])
    lips = np.array([False, False, False, True, False, False])
    assert lip_rim(T, mouth, lips).tolist() == [0, 1, 1, 1, 0, 0]
