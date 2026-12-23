import numpy as np
import pytest

from photo2avatar.rig.fit import graph_laplacian, inside_polygon, sstep, umeyama
from photo2avatar.rig.template import bone_axes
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


def test_bone_axes_read_without_running(tmp_path):
    f = tmp_path / "addon.py"
    f.write_text("import bpy\nraise SystemExit('must not run')\nBONE_AXES_DATA_A = {'Head': [0.0, 0.0, 1.0]}\n")
    assert bone_axes(f) == {"Head": [0.0, 0.0, 1.0]}
    f.write_text("X = 1\n")
    with pytest.raises(ValueError):
        bone_axes(f)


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
    assert r["made"] == ["idle", "nod", "shake", "wave", "turn", "ok"]
    assert r["hand_above_head"] > 0.05                        # the waving hand is up
    assert r["hips_forward_y"] > 0.9                          # halfway through the turn the hips face backwards
    assert r["tracks"]["wave"] == ["Head", "LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm",
                                   "RightHand", "RightShoulder", "Spine2"]
    assert "Head" not in r["tracks"]["turn"]                  # a clip animates only its own bones
    assert r["hands_below_hips"] > 0.03                       # idle lowers the arms (A-pose: above the hips)
    assert r["hands_out"] > 0.12                              # ... beside the body, not into it
    assert r["ok_tip_gap"] < 0.02 and r["ok_hand_up"] > -0.05   # OK: thumb meets index, hand at shoulder
    assert r["nod_down"] > 0.15                                # the nod tips the face down


def test_sphere_fit():
    from photo2avatar.rig.fit import _sphere

    rng = np.random.default_rng(0)
    d = rng.normal(size=(200, 3))
    d = d[d[:, 2] > 0]                                       # only the front cap, like the eye's cornea
    P = np.array([0.03, 1.55, 0.12]) + 0.012 * d / np.linalg.norm(d, axis=1, keepdims=True)
    c, r = _sphere(P)
    assert np.allclose(c, [0.03, 1.55, 0.12], atol=1e-6) and abs(r - 0.012) < 1e-6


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
