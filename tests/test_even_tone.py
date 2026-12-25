"""The face's front and sides get one light; what is fine, or held, stays."""

import numpy as np
import trimesh

from photo2avatar.post.beard import pores
from photo2avatar.rig.texture import bilinear, even_tone

SKIN = np.array([0.72, 0.52, 0.42])


def head(n=70):
    """The front half of a ball of a head's size, unrolled on the texture."""
    a, b = np.meshgrid(np.linspace(0.02, 0.98, n), np.linspace(0.02, 0.98, n))
    u, v = a.ravel(), b.ravel()
    x, y = (u - 0.5) * np.pi, (v - 0.5) * np.pi * 0.9
    X = 0.09 * np.c_[np.sin(x) * np.cos(y), np.sin(y), np.cos(x) * np.cos(y)]
    i = np.arange(n * n).reshape(n, n)
    p, q, r, s = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
    T = np.r_[np.c_[p, q, r], np.c_[q, s, r]]
    assert trimesh.Trimesh(X, T, process=False).face_normals[:, 2].mean() > 0
    return X, T, np.c_[u, v][T]


def shaded(size=256):
    """Skin with a darker, greener front, a soft edge round it, and one thin line."""
    y, x = np.mgrid[:size, :size] / size
    k = np.clip((0.2 - np.hypot(x - 0.5, y - 0.5)) / 0.06, 0, 1)[..., None]
    img = SKIN * (1 - k) + SKIN * [0.72, 0.8, 0.72] * k
    img[126:128, 100:156] *= 0.7
    return img


def step(img):
    at = lambda x, y: np.log(img[y - 3:y + 4, x - 3:x + 4].mean((0, 1)))    # noqa: E731
    return np.abs(at(128, 150) - at(60, 150)).max()


def test_the_step_between_front_and_sides_shrinks_and_a_line_stays():
    X, T, uv = head()
    img = shaded()
    out = even_tone(img, X, T, uv, np.ones(len(X), bool))
    assert step(out) < 0.6 * step(img)
    line = [np.log(i[126:128, 110:146].mean() / i[116:120, 110:146].mean()) for i in (img, out)]
    assert abs(line[0] - line[1]) < 0.05


def test_what_is_held_stays():
    X, T, uv = head()
    img = shaded()
    assert np.allclose(even_tone(img, X, T, uv, np.ones(len(X), bool), np.ones(len(X))), img, atol=1e-6)


def test_grain_is_faint_and_has_the_photos_roughness():
    rng = np.random.default_rng(0)
    a = np.ones((200, 200, 4), np.float32)
    a[..., :3] = SKIN * (1 + rng.normal(0, 0.03, (200, 200, 1)))
    P = rng.uniform(-0.05, 0.05, (3000, 3))
    a[60:63, :, :3] *= 0.5                             # a strand of hair across the cheek
    f = np.log(pores(a, np.ones((200, 200), bool), P, 2000.0, 0.08))
    assert 0.01 < f.std() < 0.04 and np.abs(f).max() <= 0.0801 and (f < -0.075).mean() < 0.02
    assert bilinear(a, np.array([[5.0, 5.0]])).shape == (1, 4)


def test_the_statue_beside_the_head_moves_along():
    X, T, uv = head()
    img = shaded()
    low = X[T].mean(1)[:, 1] < 0
    whole = even_tone(img, X, T, uv, np.ones(len(X), bool))
    from PIL import Image

    used = np.unique(T[low])
    at = np.zeros((len(X), 2))
    at[T.ravel()] = uv.reshape(-1, 2)
    new = np.zeros(len(X), int)
    new[used] = np.arange(len(used))
    look = trimesh.visual.TextureVisuals(uv=at[used], material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray((img * 255).astype(np.uint8))))
    shell = trimesh.Trimesh(X[used], new[T[low]], visual=look, process=False)
    even_tone(img, X, T, uv, np.ones(len(X), bool), shell=shell)
    got = np.asarray(shell.visual.material.baseColorTexture) / 255
    assert np.abs(got[150:230, 40:216] - whole[150:230, 40:216]).max() < 0.02
    assert np.abs(got[20:100] - img[20:100]).max() < 0.01             # not on the shell: as it was


def test_lips_keep_their_red():
    X, T, uv = head()
    img = shaded()
    img[140:150, 112:144] = SKIN * [0.85, 0.5, 0.6]
    out = even_tone(img, X, T, uv, np.ones(len(X), bool))
    red = [np.log(i[143:147, 118:138, 0].mean() / i[143:147, 118:138, 1].mean()) for i in (img, out)]
    assert red[1] > 0.9 * red[0]
