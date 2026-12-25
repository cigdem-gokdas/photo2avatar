"""Under the jaw: one surface instead of two that cross."""

import numpy as np
import trimesh

from photo2avatar.rig.jaw import END, END_DIVE, clean_neck, settle, spare, to_end


def tube(r=0.05, rows=31, cols=48, height=0.12):
    """An open neck: vertices, faces, and the row of each vertex (0 at the bottom)."""
    a = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    y = np.linspace(0, height, rows)
    V = np.array([[r * np.sin(t), h, r * np.cos(t)] for h in y for t in a])
    q = np.array([[i * cols + j, i * cols + (j + 1) % cols, (i + 1) * cols + (j + 1) % cols, (i + 1) * cols + j]
                  for i in range(rows - 1) for j in range(cols)])
    return V, np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), np.repeat(np.arange(rows), cols)


def masks(n, zone):
    no = np.zeros(n, bool)
    return {"keep": ~no, "cavity": no, "mouth": no, "oval_d": np.where(zone, -0.02, 0.02)}


def test_the_neck_lies_on_the_statue_and_ends_under_it():
    V, F, row = tube()
    zone = row < 20                                            # the rest is the face, which stays
    statue = trimesh.Trimesh(*tube(r=0.056)[:2], process=False)
    out = settle(V, F, zone, masks(len(V), zone), statue)
    r = np.hypot(out[:, 0], out[:, 2])
    assert np.allclose(out[~zone], V[~zone])
    assert np.abs(r[(row > 4) & (row < 14)] - 0.056).max() < 0.0015
    assert r[row == 0].max() < 0.056 - 0.5 * END_DIVE          # its open end does not stick out
    assert np.abs(np.diff(r.reshape(31, -1), axis=0)).max() < 0.004


def test_an_end_that_stands_off_the_statue_is_taken_in():
    """Nothing to lay the zone on (hair hangs over it): the end still has to go under, or it shows as a dark lip."""
    V, F, row = tube()
    zone = row < 20
    statue = trimesh.Trimesh(*tube(r=0.046)[:2], process=False)
    out = settle(V, F, zone, masks(len(V), zone), statue, lambda P: np.ones(len(P), bool))
    assert np.hypot(out[row == 0, 0], out[row == 0, 2]).max() < 0.046 - 0.5 * END_DIVE


def test_distance_to_the_open_end():
    V, F, row = tube()
    zone = row < 20
    d = to_end(V, F, np.ones(len(V), bool), zone)
    assert np.allclose(d[row == 0], 0)
    assert (d[row == 10] > END).all()                          # the upper opening is not in the zone
    ball = trimesh.creation.icosphere(subdivisions=2)
    every = np.ones(len(ball.vertices), bool)
    assert np.isinf(to_end(ball.vertices, ball.faces, every, every)).all()


def neck_texture(stained):
    n = 40
    x, y = np.meshgrid(np.linspace(0, 0.1, n), np.linspace(0, 0.1, n))
    V = np.c_[x.ravel(), y.ravel(), np.zeros(n * n)]
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    T = np.vstack([np.c_[i, i + 1, i + n + 1], np.c_[i, i + n + 1, i + n]])
    img = np.full((128, 128, 3), (0.6, 0.45, 0.35))
    img[stained] = (0.05, 0.03, 0.03)
    return img, V, T, (V[:, :2] / 0.1)[T]


def test_stains_take_the_skin_round_about_and_a_beard_stays():
    spot = np.zeros((128, 128), bool)
    spot[50:62, 50:62] = True
    img, V, T, uv = neck_texture(spot)
    out = clean_neck(img, T, uv, V, np.ones(len(V), bool))
    assert np.abs(out[3:-3, 3:-3] - (0.6, 0.45, 0.35)).max() < 0.03
    beard = np.zeros((128, 128), bool)
    beard[:100] = True
    img, V, T, uv = neck_texture(beard)
    out = clean_neck(img, T, uv, V, np.ones(len(V), bool))
    assert np.abs(out[:80] - img[:80]).max() < 0.03


def test_a_beard_only_on_the_chin_and_jaw_stays():
    beard = np.zeros((128, 128), bool)
    beard[:45] = True                                          # texture rows from the top: large y
    img, V, T, uv = neck_texture(beard)
    chin = V[:, 1] > 0.08
    assert np.allclose(clean_neck(img, T, uv, V, ~chin, chin), img)
    assert not np.allclose(clean_neck(img, T, uv, V, ~chin), img)


class Neck:
    """As much of a template as `spare` looks at."""

    def __init__(self, V):
        self.data = {"body/verts": V}

    def landmarks(self):
        return np.zeros((478, 3))


def test_the_template_keeps_only_the_neck_that_lies_on_skin():
    V, F, row = tube()
    front = V[:, 2] > 0
    reg = {**masks(len(V), ~front), "chin_y": 0.1}
    statue = trimesh.Trimesh(*tube(r=0.056)[:2], process=False)
    out = spare(V, F, Neck(V), reg, front, statue)
    low = V[:, 1] < 0.09
    assert out[low & ~front].all()                             # the statue has a nape of its own
    assert not out[front & (row > 1)].any()
    under_hair = spare(V, F, Neck(V), reg, front, statue, lambda P: P[:, 0] > 0.02)
    assert under_hair[low & front & (V[:, 0] > 0.022)].all()
