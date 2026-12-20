"""2D geometry for photo preparation: roll correction and square crops as 3x3 affine matrices.

Points are (x, y) pixels, x right, y down. A matrix maps source pixels to output pixels.
"""

from __future__ import annotations

import math

import numpy as np


def apply(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, float)
    return pts[..., :2] @ M[:2, :2].T + M[:2, 2]


def eye_roll(image_left_eye, image_right_eye) -> float:
    """Angle (radians) of the line between the eyes; 0 when level, positive when the image-right eye is lower."""
    d = np.asarray(image_right_eye, float) - np.asarray(image_left_eye, float)
    return math.atan2(d[1], d[0])


def rotation_about(center, angle: float) -> np.ndarray:
    """Rotate by `angle` radians about `center` (positive turns +x towards +y)."""
    c, s = math.cos(angle), math.sin(angle)
    cx, cy = center
    return np.array([[c, -s, cx - c * cx + s * cy],
                     [s, c, cy - s * cx - c * cy],
                     [0, 0, 1.0]])


def square_crop(bbox, fill: float = 0.9) -> tuple[float, float, float]:
    """Square (cx, cy, side) around bbox = (x0, y0, x1, y1) so the box's longer side fills `fill` of it."""
    x0, y0, x1, y1 = bbox
    side = max(x1 - x0, y1 - y0) / fill
    return (x0 + x1) / 2, (y0 + y1) / 2, side


def crop_matrix(cx: float, cy: float, side: float, out_size: int) -> np.ndarray:
    """Map the square (cx, cy, side) onto [0, out_size]²."""
    k = out_size / side
    return np.array([[k, 0, out_size / 2 - k * cx],
                     [0, k, out_size / 2 - k * cy],
                     [0, 0, 1.0]])


def pil_coeffs(M: np.ndarray) -> tuple[float, ...]:
    """PIL's Image.transform(AFFINE) wants the output->input mapping, first two rows."""
    Mi = np.linalg.inv(M)
    return tuple(Mi[:2].ravel())


def angles_from_matrix(m: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees from a 4x4 head pose (MediaPipe canonical face: y up, z to camera)."""
    R = np.asarray(m, float)[:3, :3]
    R = R / np.cbrt(abs(np.linalg.det(R)))          # remove scale
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, R[0, 2]))))
    pitch = math.degrees(math.atan2(-R[1, 2], R[2, 2]))
    roll = math.degrees(math.atan2(-R[0, 1], R[0, 0]))
    return yaw, pitch, roll
