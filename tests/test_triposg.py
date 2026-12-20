import json

import numpy as np
import pytest
from PIL import Image

from photo2avatar.backends import triposg


def test_condition_image_pads_on_white(tmp_path):
    rgba = np.zeros((100, 100, 4), np.uint8)
    rgba[20:80, 40:60] = (10, 20, 30, 255)            # 60 tall, 20 wide
    Image.fromarray(rgba, "RGBA").save(tmp_path / "p.png")
    img = triposg.condition_image(tmp_path / "p.png")
    assert img.mode == "RGB" and img.size == (72, 72)  # 60 * (1 + 2 * 0.1)
    a = np.asarray(img)
    assert (a[0, 0] == 255).all() and (a[36, 36] == (10, 20, 30)).all()


def test_condition_image_rejects_empty(tmp_path):
    Image.new("RGBA", (8, 8)).save(tmp_path / "e.png")
    with pytest.raises(ValueError):
        triposg.condition_image(tmp_path / "e.png")


def test_convert_fp16(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file

    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "vae").mkdir(parents=True)
    (src / ".cache").mkdir()
    (src / ".cache" / "junk").write_text("x")
    (src / "model_index.json").write_text(json.dumps({"a": 1}))
    save_file({"w": torch.ones(3, dtype=torch.float32), "i": torch.arange(3)}, src / "vae" / "m.safetensors")
    triposg.convert_fp16(src, dst)
    t = load_file(dst / "vae" / "m.safetensors")
    assert t["w"].dtype == torch.float16 and t["i"].dtype == torch.int64
    assert (dst / "model_index.json").exists() and not (dst / ".cache").exists()
