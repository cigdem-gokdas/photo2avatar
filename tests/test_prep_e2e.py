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
