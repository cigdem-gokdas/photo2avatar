"""End-to-end photo preparation on the synthetic examples; skipped until the models are downloaded."""

import json
from pathlib import Path

import pytest
from PIL import Image

from photo2avatar import models

ROOT = Path(__file__).resolve().parents[1]
have_models = all((models.models_dir() / f"{m.filename}.verified").exists() for m in models.MODELS.values())
pytestmark = pytest.mark.skipif(not have_models, reason="prep models not downloaded (run photo2avatar prep once)")


@pytest.mark.parametrize("name, roll, objects", [("ayla", 0.0, True), ("deniz", 8.0, False)])
def test_prepare_example(tmp_path, name, roll, objects):
    from photo2avatar.prep import prepare

    r = prepare(ROOT / "examples" / "inputs" / f"{name}.jpg", tmp_path)
    assert abs(r.roll_deg - roll) < 1.5                  # the camera roll used when rendering
    assert (r.removed_fraction > 0.02) == objects        # the table + cup are masked
    assert r.warnings == []
    person = Image.open(tmp_path / "person.png")
    assert person.mode == "RGBA" and person.size == (1024, 1024)
    meta = json.loads((tmp_path / "face.json").read_text())
    lm = meta["landmarks"]
    assert len(lm) == 478
    right_iris, left_iris = lm[468], lm[473]
    assert abs(right_iris[1] - left_iris[1]) < 3         # eyes level in the output


def test_the_face_can_come_from_another_photo(tmp_path):
    """The same photo, made dark, gets its light back on the face from the good one; the hair stays its own."""
    import numpy as np

    from photo2avatar.prep.borrow import borrow_face
    from photo2avatar.prep.face import detect_face

    good = Image.open(ROOT / "examples" / "inputs" / "ayla.jpg").convert("RGB")
    dark = tmp_path / "dark.png"
    good.point(lambda v: v * 0.55).save(dark)
    made = Image.open(borrow_face(dark, ROOT / "examples" / "inputs" / "ayla.jpg", tmp_path / "out.png"))
    assert made.size == good.size
    lm = detect_face(good).landmarks
    x, y = lm[[50, 280, 9, 195], :2].round().astype(int).T
    a, b = np.asarray(good, float)[y, x], np.asarray(made, float)[y, x]
    assert np.abs(a - b).max() < 12
    assert np.abs(detect_face(made).landmarks[:, :2] - lm[:, :2]).max() < 0.03 * np.ptp(lm[:, 0])
