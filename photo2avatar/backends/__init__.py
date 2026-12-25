"""3D generation backends.

Every backend turns one prepared photo into a textured or untextured mesh. The pipeline after it
(Blender clean-up, face rig, export) is the same for all of them. This module only describes them;
TripoSG runs locally (backends/triposg.py, backends/tsg); every backend can run on its Hugging Face Space
(backends/hf_space.py).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BackendSpec:
    name: str
    title: str
    outputs: str
    vram_gb: int                     # rough minimum to generate the shape locally
    texture_vram_gb: int | None      # rough minimum for its own texturing stage, if it has one
    license: str                     # of the weights
    code_license: str                # of the inference code that runs
    license_note: str = ""
    local: bool = False              # runs on this machine; otherwise only through `--where hf`


BACKENDS: dict[str, BackendSpec] = {
    "triposg": BackendSpec(
        "triposg", "TripoSG", "shape", 8, None, "MIT", "MIT (photo2avatar's own implementation)",
        "weights by VAST-AI (MIT); networks and sampler reimplemented in photo2avatar", local=True,
    ),
    "hunyuan": BackendSpec(
        "hunyuan", "Hunyuan3D-2.1", "shape + PBR texture", 10, 21, "Tencent Hunyuan Community",
        "Tencent Hunyuan Community", "not licensed for use in the EU, the UK or South Korea",
    ),
    "trellis": BackendSpec("trellis", "TRELLIS", "shape + texture", 16, None, "MIT", "MIT"),
    "trellis2": BackendSpec("trellis2", "TRELLIS.2", "shape + texture", 24, None, "MIT", "MIT"),
}

DEFAULT_BACKEND = "triposg"
