"""Face landmarks and person-part labels with MediaPipe."""

from __future__ import annotations

import atexit
import functools
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .. import models

# MediaPipe selfie_multiclass labels
PARTS = {0: "background", 1: "hair", 2: "body_skin", 3: "face_skin", 4: "clothes", 5: "accessories"}

# landmark indices (MediaPipe face mesh, 478 points with irises); "right" = the subject's right
RIGHT_IRIS, LEFT_IRIS = 468, 473
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
             176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


@dataclass
class Face:
    landmarks: np.ndarray        # (478, 3) pixels; z in the same scale as x, negative towards the camera
    pose: np.ndarray             # 4x4 head pose
    n_faces: int

    @property
    def box(self) -> tuple[float, float, float, float]:
        p = self.landmarks
        return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())

    @property
    def width(self) -> float:
        x0, _, x1, _ = self.box
        return x1 - x0

    @property
    def center(self) -> np.ndarray:
        x0, y0, x1, y1 = self.box
        return np.array([(x0 + x1) / 2, (y0 + y1) / 2])

    def eyes_image_order(self) -> tuple[np.ndarray, np.ndarray]:
        """(image-left eye, image-right eye) iris centres; the subject's right eye is on the image's left."""
        r, l_ = self.landmarks[RIGHT_IRIS, :2], self.landmarks[LEFT_IRIS, :2]
        return (r, l_) if r[0] <= l_[0] else (l_, r)


def _mp_image(img: Image.Image):
    import mediapipe as mp

    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(img.convert("RGB"))))


@functools.lru_cache(maxsize=1)
def _landmarker():
    from mediapipe.tasks.python import BaseOptions, vision

    task = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(models.fetch("face-landmarker"))),
        num_faces=4, output_facial_transformation_matrixes=True))
    atexit.register(task.close)              # closing in __del__ at interpreter exit prints tracebacks
    return task


@functools.lru_cache(maxsize=1)
def _segmenter():
    from mediapipe.tasks.python import BaseOptions, vision

    task = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(models.fetch("selfie-multiclass"))),
        output_category_mask=True, output_confidence_masks=False))
    atexit.register(task.close)
    return task


def detect_face(img: Image.Image) -> Face | None:
    """The largest face in the image, or None."""
    res = _landmarker().detect(_mp_image(img))
    if not res.face_landmarks:
        return None
    W, H = img.size
    faces = [np.array([(p.x * W, p.y * H, p.z * W) for p in lms]) for lms in res.face_landmarks]
    areas = [np.ptp(f[:, 0]) * np.ptp(f[:, 1]) for f in faces]
    i = int(np.argmax(areas))
    pose = np.array(res.facial_transformation_matrixes[i]) if res.facial_transformation_matrixes else np.eye(4)
    return Face(faces[i], pose, len(faces))


def detect_face_zoomed(img: Image.Image, alpha: np.ndarray, size: int = 768) -> Face | None:
    """Look for a face that is too small to find in the whole photo (full-body shots): crop the top of the
    person's silhouette, enlarge it and search there; landmarks come back in the photo's pixels."""
    ys, xs = np.nonzero(alpha > 0.5)
    if len(xs) == 0:
        return None
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    h = y1 - y0
    for frac in (0.18, 0.3, 0.5):            # head, head and shoulders, upper body
        side = max(frac * h, 0.6 * frac * h + 0.2 * (x1 - x0), 64)
        top = max(0.0, y0 - 0.1 * side)
        # centre on the silhouette's top part (the head), not on outstretched arms
        band = xs[ys < y0 + frac * h * 0.5]
        cx = (band.min() + band.max()) / 2 if len(band) else (x0 + x1) / 2
        box = (int(max(0, cx - side / 2)), int(top),
               int(min(img.width, cx + side / 2)), int(min(img.height, top + side)))
        crop = img.crop(box)
        k = size / max(crop.size)
        if k <= 1.05:
            continue
        face = detect_face(crop.resize((round(crop.width * k), round(crop.height * k)), Image.LANCZOS))
        if face is not None:
            lm = face.landmarks.copy()
            lm /= k
            lm[:, 0] += box[0]
            lm[:, 1] += box[1]
            return Face(lm, face.pose, face.n_faces)
    return None


def part_labels(img: Image.Image) -> np.ndarray:
    """(H, W) uint8 labels, see PARTS."""
    mask = _segmenter().segment(_mp_image(img)).category_mask.numpy_view()
    lab = np.asarray(mask, np.uint8).reshape(mask.shape[:2])
    if lab.shape != (img.height, img.width):
        lab = np.asarray(Image.fromarray(lab).resize(img.size, Image.NEAREST))
    return lab
