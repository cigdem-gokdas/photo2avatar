import numpy as np
from PIL import Image

from photo2avatar.rig import shoes


def _person(feet_label, feet_rgb=(0.1, 0.2, 0.6), h=200, w=80):
    """A standing person: clothes (label 4) down to the feet, the bottom 6 rows `feet_label`."""
    rgba = np.zeros((h, w, 4), np.float32)
    parts = np.zeros((h, w), np.uint8)
    rgba[10:190, 20:60] = [0.5, 0.5, 0.5, 1.0]
    parts[10:190, 20:60] = 4
    rgba[184:190, 20:60, :3] = feet_rgb
    parts[184:190, 20:60] = feet_label
    return rgba, parts


def test_shoe_colour_from_the_feet():
    rgba, parts = _person(shoes.SHOES)
    assert np.allclose(shoes.shoe_colour(rgba, parts), [0.1, 0.2, 0.6])


def test_no_shoes_on_bare_or_hidden_feet():
    assert shoes.shoe_colour(*_person(shoes.BODY_SKIN)) is None     # bare feet
    assert shoes.shoe_colour(*_person(4)) is None                   # a long dress, feet not seen
    seen = {f"{s}_foot_index": [0, 0, 0.9] for s in ("left", "right")}
    assert np.allclose(shoes.shoe_colour(*_person(4), seen), [0.1, 0.2, 0.6])       # boots labelled as clothes
    assert shoes.shoe_colour(*_person(shoes.BODY_SKIN), seen) is None
    rgba, parts = _person(shoes.SHOES)
    parts[:150] = shoes.SHOES                                        # label 5 high up (a bag) is not shoes
    parts[184:190] = 4
    assert shoes.shoe_colour(rgba, parts) is None


def test_obj_quads_split_and_sock_dropped(tmp_path):
    obj = tmp_path / "s.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\n"
                   "vt 0.1 0.5\nvt 0.5 0.5\nvt 0.5 0.9\nvt 0.8 0.05\nvt 0.9 0.05\nvt 0.9 0.1\n"
                   "f 1/1 2/2 3/3 4/1\nf 5/4 6/5 7/6\n")
    V, uv, F = shoes.load_obj(obj)
    assert len(V) == 7 and F.tolist() == [[0, 1, 2], [0, 2, 3], [4, 5, 6]] and uv.shape == (3, 3, 2)
    V, uv, F = shoes.drop_sock(V, uv, F)
    assert F.tolist() == [[0, 1, 2], [0, 2, 3]] and len(uv) == 2


def test_fit_shoe_lands_on_the_template_foot():
    # template feet: the base feet in metres, 5 % smaller, standing on y = 0
    rng = np.random.default_rng(0)
    lo, hi = shoes.BASE_FOOT_LO, shoes.BASE_FOOT_HI
    foot = lo + rng.random((400, 3)) * (hi - lo)
    foot = np.vstack([foot, lo, hi])
    base = np.vstack([foot, foot * [-1, 1, 1]])
    k, floor = 0.95, base[:, 1].min()
    body = (base - [0, floor, 0]) * shoes.DM * k
    shoe = np.vstack([lo + [0.1, -0.2, 0.0], (lo + hi) / 2])        # sole point below the foot, a middle point
    shoe = np.vstack([shoe, shoe * [-1, 1, 1]])
    out = shoes.fit_shoe(shoe, body)
    want = (shoe - [0, floor, 0]) * shoes.DM * k
    assert np.allclose(out, want, atol=1e-9)


def test_shoe_weights_pass_from_foot_to_toes():
    V = np.array([[0.1, 0.05, -0.05], [0.1, 0.02, 0.115], [0.1, 0.02, 0.2], [-0.1, 0.02, 0.2]])
    heads = {"Left": [0.1, 0.08, 0.0], "Right": [-0.1, 0.08, 0.0]}
    toes = {"Left": [0.1, 0.02, 0.12], "Right": [-0.1, 0.02, 0.12]}
    W = shoes.shoe_weights(V, heads, toes)
    total = sum(W.values())
    assert np.allclose(total, 1)
    assert W["LeftFoot"][0] == 1 and W["LeftToeBase"][2] == 1 and W["RightToeBase"][3] == 1
    assert 0 < W["LeftToeBase"][1] < 1 and W["LeftFoot"][3] == 0


def test_shoe_texture_takes_the_colour(tmp_path):
    base = np.full((64, 64, 3), 230, np.uint8)
    base[:8] = 40                                                    # a dark sole stripe keeps some detail
    Image.fromarray(base).save(tmp_path / "b.png")
    shoes.shoe_texture(tmp_path / "b.png", tmp_path / "o.png", np.array([0.1, 0.2, 0.6]), size=64)
    out = np.asarray(Image.open(tmp_path / "o.png"), float)
    upper, sole = out[32, 32], out[2, 32]
    assert upper[2] > upper[1] > upper[0]                            # blue
    assert sole.sum() < upper.sum() and sole.sum() > 0.3 * upper.sum()
