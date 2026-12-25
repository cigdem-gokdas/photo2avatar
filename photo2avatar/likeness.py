"""Does the finished avatar look like the photo? Its face is drawn from the front and the same detector that read the
photo reads it again: features at other places mean another face."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SIZE, EYES_PX = 768, 160          # the drawing, and how far apart the eyes are in it
FAR = 0.05                        # mean distance of the features, in eye distances, from which it may be another face
RIGHT_IRIS, LEFT_IRIS = 468, 473


def distance(photo: np.ndarray, avatar: np.ndarray) -> float:
    """Mean distance of two faces' landmarks (n, 2) in eye distances, laid over each other as well as they go."""
    a, b = photo - photo.mean(0), avatar - avatar.mean(0)
    u, s, vt = np.linalg.svd(b.T @ a)
    turn = u @ np.diag([1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    grow = (s * [1.0, np.sign(np.linalg.det(u @ vt))]).sum() / (b ** 2).sum()
    eyes = np.linalg.norm(photo[LEFT_IRIS] - photo[RIGHT_IRIS])
    return float(np.linalg.norm(grow * b @ turn - a, axis=1).mean() / eyes)


def check(out: Path) -> float | None:
    """The distance for a finished build folder, or None when no face is found in the drawing."""
    from PIL import Image

    from . import blender
    from .prep.face import detect_face

    photo = np.array(json.loads((out / "prep" / "face.json").read_text())["landmarks"], float)[:, :2]
    work = out / "avatar" / "work"
    with np.load(work / "fit.npz") as f:
        eyes = f["eyes/verts"]
    x, y, _ = eyes.mean(0)
    apart = 2 * np.abs(eyes[:, 0] - x).mean()
    s, y = EYES_PX / apart, y - 0.4 * apart                       # the nose in the middle
    png = work / "likeness.png"
    blender.run("render_front.py", out / "avatar" / "avatar.glb", png, s, SIZE / 2 - s * x, SIZE / 2 + s * y, SIZE,
                "--textured")
    face = detect_face(Image.open(png))
    return None if face is None else distance(photo, face.landmarks[:, :2])
