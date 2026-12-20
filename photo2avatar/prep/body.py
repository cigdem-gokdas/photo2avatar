"""Body joints with MediaPipe Pose (33 landmarks) for full-body photos."""

from __future__ import annotations

import atexit
import functools

import numpy as np
from PIL import Image

from .. import models
from .face import _mp_image

# MediaPipe pose landmark indices; "LEFT" = the subject's left
POSE = {
    "nose": 0, "left_shoulder": 11, "right_shoulder": 12, "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16, "left_index": 19, "right_index": 20, "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26, "left_ankle": 27, "right_ankle": 28, "left_heel": 29, "right_heel": 30,
    "left_foot_index": 31, "right_foot_index": 32,
}


@functools.lru_cache(maxsize=1)
def _landmarker():
    from mediapipe.tasks.python import BaseOptions, vision

    task = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(models.fetch("pose-landmarker"))), num_poses=1))
    atexit.register(task.close)
    return task


def detect_pose(img: Image.Image) -> dict | None:
    """{name: [x_px, y_px, visibility]} for the named joints, or None if no person is found."""
    res = _landmarker().detect(_mp_image(img))
    if not res.pose_landmarks:
        return None
    W, H = img.size
    lms = res.pose_landmarks[0]
    return {k: [round(lms[i].x * W, 2), round(lms[i].y * H, 2), round(float(lms[i].visibility or 0), 3)]
            for k, i in POSE.items()}


def arms_touching(pose: dict, alpha: np.ndarray) -> list[str]:
    """Sides whose arm touches the body: no background between the wrist (and the elbow) and the hips' middle,
    along the row through the joint. The image-to-3D shape then fuses arm and body there."""
    out = []
    H, W = alpha.shape
    mid = (pose["left_hip"][0] + pose["right_hip"][0]) / 2
    for side in ("left", "right"):
        for joint in ("wrist", "elbow"):
            x, y, vis = pose[f"{side}_{joint}"]
            if vis < 0.5 or not (0 <= y < H):
                continue
            xs = np.arange(int(min(x, mid)), int(max(x, mid)) + 1).clip(0, W - 1)
            if len(xs) > 3 and (alpha[int(y), xs] > 0.5).all():
                out.append(side)
                break
    return out


def pose_warnings(pose: dict, alpha: np.ndarray | None = None) -> list[str]:
    """Photo poses that make a poor skeleton: hidden joints, arms against the body, raised arms."""
    out = []
    if alpha is not None:
        for side in arms_touching(pose, alpha):
            out.append(f"the {side} arm touches the body in the photo; arms a little away from the sides give "
                       "cleaner arms (where they touch, arm and body are one surface)")
    low = [k for k, v in pose.items() if v[2] < 0.5 and k != "nose"]
    if low:
        out.append("some joints are hidden or outside the photo (" + ", ".join(sorted(low)[:4]) + "); "
                   "a head-to-toe photo with arms and legs visible works best")
    P = {k: np.array(v[:2]) for k, v in pose.items()}
    shoulders = np.linalg.norm(P["left_shoulder"] - P["right_shoulder"])
    for side in ("left", "right"):
        hip, wrist = P[f"{side}_hip"], P[f"{side}_wrist"]
        if alpha is None and abs(wrist[0] - hip[0]) < 0.12 * shoulders and wrist[1] > P[f"{side}_shoulder"][1]:
            out.append(f"the {side} arm touches the body; arms a little away from the sides give cleaner arms")
        if wrist[1] < P[f"{side}_shoulder"][1]:
            out.append(f"the {side} arm is raised; arms down and slightly out work best")
    return out
