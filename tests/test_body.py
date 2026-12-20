import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from photo2avatar.post.align import Projection  # noqa: E402
from photo2avatar.prep.body import pose_warnings  # noqa: E402
from photo2avatar.rig import body  # noqa: E402


def test_rotation_between_maps_a_to_b():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a, b = rng.normal(size=3), rng.normal(size=3)
        R = body._rotation_between(a, b)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
        assert np.allclose(R @ (a / np.linalg.norm(a)), b / np.linalg.norm(b), atol=1e-9)
    R = body._rotation_between(np.array([0, 1.0, 0]), np.array([0, -1.0, 0]))
    assert np.allclose(R @ [0, 1.0, 0], [0, -1.0, 0])


def test_joint_depth_is_the_middle_of_the_limb():
    # a 10 cm thick box: the joint's depth is its middle, whatever x/y
    box = trimesh.creation.box(extents=[0.4, 1.0, 0.1])
    box.apply_translation([0, 0.5, 0.2])
    proj = Projection(s=100.0, cx=50.0, cy=100.0)
    pose = {"left_elbow": [*proj.px(np.array([[0.05, 0.6, 0]]))[0], 0.9]}
    J = body.joints_3d(box, pose, proj)
    assert J["left_elbow"] == pytest.approx([0.05, 0.6, 0.2], abs=1e-6)


def test_hidden_joints_are_skipped():
    box = trimesh.creation.box(extents=[0.4, 1.0, 0.1])
    proj = Projection(s=100.0, cx=50.0, cy=100.0)
    assert body.joints_3d(box, {"left_knee": [50.0, 50.0, 0.1]}, proj) == {}


def test_feet_come_from_the_mesh():
    # a foot: a box from the ankle forward along +z, lying on the floor
    foot = trimesh.creation.box(extents=[0.08, 0.06, 0.25]).subdivide().subdivide()
    foot.apply_translation([0.1, 0.03, 0.06])
    J = {"left_ankle": np.array([0.1, 0.08, 0.0]), "left_foot_index": np.array([0.1, -0.05, -0.3])}
    body.fix_feet(foot, J)
    toe, heel = J["left_foot_index"], J["left_heel"]
    assert toe[2] > heel[2]                  # toes in front of the heel
    assert toe[1] >= 0 and heel[1] >= 0      # nothing below the floor


def test_place_limbs_puts_bones_on_joints():
    names = ["Hips", "Spine", "Spine1", "Spine2", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
             "LeftHandIndex1", "LeftButtock", "RightButtock", "LeftBreast", "RightBreast"]
    parents = {"Spine": "Hips", "Spine1": "Spine", "Spine2": "Spine1", "LeftShoulder": "Spine2",
               "LeftArm": "LeftShoulder", "LeftForeArm": "LeftArm", "LeftHand": "LeftForeArm",
               "LeftHandIndex1": "LeftHand", "LeftButtock": "Hips", "RightButtock": "Hips",
               "LeftBreast": "Spine1", "RightBreast": "Spine1"}
    th = np.array([[0, 1.0, 0], [0, 1.1, 0], [0, 1.2, 0], [0, 1.3, 0], [0.02, 1.45, 0], [0.15, 1.45, 0],
                   [0.35, 1.25, 0], [0.5, 1.1, 0], [0.55, 1.05, 0], [0.1, 0.95, -0.05], [-0.1, 0.95, -0.05],
                   [0.1, 1.25, 0.05], [-0.1, 1.25, 0.05]])
    tt = th + [0, 0.05, 0]
    tt[5], tt[6], tt[7], tt[8] = th[6], th[7], th[8], th[8] + [0.03, -0.03, 0]
    heads, tails = th.copy(), tt.copy()
    J = {"left_shoulder": np.array([0.16, 1.4, 0]), "left_elbow": np.array([0.2, 1.1, 0]),
         "left_wrist": np.array([0.22, 0.85, 0.02]), "left_index": np.array([0.22, 0.75, 0.03]),
         "left_hip": np.array([0.09, 0.9, 0]), "right_hip": np.array([-0.09, 0.9, 0])}
    placed = body.place_limbs(names, parents, heads, tails, th, tt, 1.0, J)
    assert placed == ["LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"]
    i = names.index
    assert np.allclose(heads[i("LeftArm")], J["left_shoulder"])
    assert np.allclose(tails[i("LeftArm")], J["left_elbow"])
    assert np.allclose(heads[i("LeftHand")], J["left_wrist"])
    # the finger follows the hand, pointing down the arm like the hand
    d = heads[i("LeftHandIndex1")] - heads[i("LeftHand")]
    assert d[1] < 0 and np.linalg.norm(d) == pytest.approx(np.linalg.norm(th[8] - th[7]))
    assert np.allclose(heads[i("Hips")], [0, 0.9, 0])


def test_pose_warnings():
    good = {"left_shoulder": [60, 40, 1], "right_shoulder": [40, 40, 1], "left_hip": [56, 100, 1],
            "right_hip": [44, 100, 1], "left_wrist": [75, 100, 1], "right_wrist": [25, 100, 1]}
    assert pose_warnings(good) == []
    raised = dict(good, left_wrist=[70, 10, 1])
    assert any("raised" in w for w in pose_warnings(raised))
    hidden = dict(good, right_wrist=[25, 100, 0.1])
    assert any("hidden" in w for w in pose_warnings(hidden))


def test_arms_touching_and_hand_mask():
    from photo2avatar.post.texture import mask_hands
    from photo2avatar.prep.body import arms_touching, pose_warnings

    alpha = np.zeros((200, 200), np.float32)
    alpha[20:190, 80:120] = 1                     # torso
    alpha[60:120, 120:140] = 1                    # left arm against it
    alpha[60:120, 50:60] = 1                      # right arm apart (gap at 60..80)
    pose = {"left_hip": [110, 130, 1], "right_hip": [90, 130, 1],
            "left_wrist": [130, 110, 1], "left_elbow": [130, 80, 1], "left_index": [130, 125, 1],
            "right_wrist": [55, 110, 1], "right_elbow": [55, 80, 1], "right_index": [55, 125, 1],
            "left_shoulder": [120, 50, 1], "right_shoulder": [80, 50, 1]}
    assert arms_touching(pose, alpha) == ["left"]
    assert any("left arm touches" in w for w in pose_warnings(pose, alpha))
    rgba = np.ones((200, 200, 4), np.float32)
    m = mask_hands(rgba, pose)
    assert m[125, 130, 3] == 0 and m[125, 55, 3] == 0 and m[20, 100, 3] == 1


def test_hand_skin_prefers_bare_forearms():
    from photo2avatar.rig import hand_skin

    rgba = np.ones((100, 100, 4), np.float32)
    rgba[..., :3] = [0.2, 0.2, 0.6]               # sleeves
    parts = np.full((100, 100), 4, np.uint8)
    parts[:10] = 3                                # face skin
    rgba[:10, :, :3] = [0.9, 0.7, 0.6]
    pose = {"left_elbow": [50, 20, 1], "left_wrist": [50, 80, 1]}
    rgb, bare = hand_skin(rgba, parts, pose)
    assert not bare and np.allclose(rgb, [0.9, 0.7, 0.6])
    parts[20:80, 40:60] = 2                       # bare forearm
    rgba[20:80, 40:60, :3] = [0.6, 0.45, 0.4]
    rgb, bare = hand_skin(rgba, parts, pose)
    assert bare and np.allclose(rgb, [0.6, 0.45, 0.4])
