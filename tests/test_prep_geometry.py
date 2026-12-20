import math

import numpy as np

from photo2avatar.prep import geometry as g


def test_rotation_levels_eyes():
    left, right = np.array([100.0, 100.0]), np.array([200.0, 120.0])
    roll = g.eye_roll(left, right)
    assert roll > 0
    R = g.rotation_about((150, 110), -roll)
    a, b = g.apply(R, np.array([left, right]))
    assert abs(a[1] - b[1]) < 1e-9                      # level
    assert np.allclose(g.apply(R, np.array([[150, 110]])), [[150, 110]])   # centre fixed


def test_square_crop_and_matrix():
    cx, cy, side = g.square_crop((100, 50, 300, 450), fill=0.8)
    assert (cx, cy, side) == (200, 250, 500)
    M = g.crop_matrix(cx, cy, side, 1000)
    assert np.allclose(g.apply(M, np.array([[200, 250], [-50, 0], [450, 500]])), [[500, 500], [0, 0], [1000, 1000]])


def test_pil_coeffs_inverse():
    M = g.crop_matrix(10, 20, 40, 80) @ g.rotation_about((5, 5), 0.3)
    a, b, c, d, e, f = g.pil_coeffs(M)
    src = np.array([7.0, 9.0])
    ox, oy = g.apply(M, src[None])[0]
    assert np.allclose([a * ox + b * oy + c, d * ox + e * oy + f], src)


def test_angles_from_matrix():
    t = math.radians(25)
    yaw_m = np.eye(4)
    yaw_m[:3, :3] = [[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]]
    yaw, pitch, roll = g.angles_from_matrix(yaw_m * np.r_[2, 2, 2, 1][:, None])   # scale is ignored
    assert abs(yaw - 25) < 1e-6 and abs(pitch) < 1e-6 and abs(roll) < 1e-6
