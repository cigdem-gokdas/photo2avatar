"""Our skeleton: the bone table, where bones go and how weights are settled (no Blender needed)."""

import numpy as np

from photo2avatar.blender import skeleton as K


def joints():
    """A stick figure (Blender axes: z up, facing -y, its left side at +x)."""
    J = {"neck": [0, 0, 1.4], "head": [0, -0.04, 1.5], "head-2": [0, -0.04, 1.65]}
    J |= {f"spine-{k}": [0, 0.02, 1.3 - 0.08 * k] for k in (1, 2, 3, 4)}
    for s, x in (("l", 1), ("r", -1)):
        J |= {f"{s}-{n}": [x * p[0], p[1], p[2]] for n, p in {
            "eye": (0.03, -0.12, 1.55), "eye-target": (0.03, -1.0, 1.55), "clavicle": (0.02, 0, 1.34),
            "shoulder": (0.17, 0, 1.32), "elbow": (0.33, 0, 1.12), "hand": (0.45, -0.1, 0.95),
            "upper-leg": (0.1, 0, 0.87),
            "knee": (0.12, 0, 0.48), "ankle": (0.14, 0, 0.07), "foot-1": (0.14, -0.12, 0.01),
            "foot-2": (0.14, -0.2, 0.01)}.items()}
        J |= {f"{s}-finger-{f}-{j}": [x * (0.45 + 0.01 * f), -0.12 - 0.015 * f, 0.9 - 0.03 * j]
              for f in range(1, 6) for j in range(1, 5)}
    return {k: np.array(v, float) for k, v in J.items()}


def test_every_parent_comes_first_and_sides_mirror():
    seen = set()
    for name, (parent, _, _) in K.table().items():
        assert parent == "" or parent in seen
        seen.add(name)
    assert {n.replace("Left", "Right") for n in seen} == {n.replace("Left", "Right") for n in seen if "Left" not in n}
    assert len(seen) == 67


def test_bones_meet_and_the_back_is_divided():
    B = K.place(joints())
    for a, b in (("LeftArm", "LeftForeArm"), ("LeftForeArm", "LeftHand"), ("Spine", "Spine1"), ("Spine2", "Neck")):
        assert np.allclose(B[a][1], B[b][0])
    z = [B[n][0][2] for n in ("Hips", "Spine", "Spine1", "Spine2", "Neck")]
    assert z == sorted(z) and min(np.diff(z)) > 0.05
    assert np.allclose(B["RightArm"][0] * [-1, 1, 1], B["LeftArm"][0])


def test_weights_head_wrist_and_fingers():
    B = K.place(joints())
    chin = np.array([0, -0.1, 1.44])
    idx, mid = B["LeftHandIndex2"], B["LeftHandMiddle2"]
    P = np.array([[0, -0.12, 1.47], [0, 0.0, 1.41], B["LeftForeArm"][0] * 0.6 + B["LeftForeArm"][1] * 0.4,
                  B["LeftHand"][1], (idx[0] + idx[1]) / 2, (mid[0] + mid[1]) / 2])
    names = ["Head", "Neck", "LeftForeArm", "LeftHand", "LeftHandIndex2", "LeftHandMiddle2"]
    W = K.settle_weights({n: np.full(len(P), 1 / len(names)) for n in names}, P, B, chin)
    assert np.allclose(sum(W.values()), 1)
    assert W["Head"][0] == 1                               # the chin follows the head only
    assert W["Head"][1] < 0.6
    assert sum(W[n][2] for n in names if n.startswith("LeftHand")) < 0.01
    assert W["LeftHandMiddle2"][4] < 0.01 < W["LeftHandIndex2"][4]


def test_facing_is_mirrored():
    for n in K.table():
        if n.startswith("Left"):
            a, b = K.facing(n), K.facing(n.replace("Left", "Right"))
            assert (a[0], a[1], a[2]) == (-b[0], b[1], b[2])
