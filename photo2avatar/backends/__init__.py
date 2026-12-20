"""3D generation backends.

Every backend turns one prepared photo into a textured or untextured mesh. The pipeline after it
(Blender clean-up, face rig, export) is the same for all of them. This module only describes them;
the implementations arrive in later milestones.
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
    code_license: str                # of the inference code we download and run
    license_note: str = ""


BACKENDS: dict[str, BackendSpec] = {
    "triposg": BackendSpec(
        "triposg", "TripoSG", "shape", 8, None, "MIT", "partly Tencent Hunyuan / FlashVDM Community",
        "inference code not licensed for use in the EU, the UK or South Korea",
    ),
    "hunyuan": BackendSpec(
        "hunyuan", "Hunyuan3D-2.1", "shape + PBR texture", 10, 21, "Tencent Hunyuan Community",
        "Tencent Hunyuan Community", "not licensed for use in the EU, the UK or South Korea",
    ),
    "trellis": BackendSpec("trellis", "TRELLIS", "shape + texture", 16, None, "MIT", "MIT"),
}

DEFAULT_BACKEND = "triposg"
