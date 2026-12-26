"""TripoSG backend: prepared photo -> untextured mesh.

The networks and the sampler are photo2avatar's own (backends/tsg, MIT), written from the TripoSG paper and
the checkpoint; only the weights are TripoSG's, downloaded on first use, pinned:
  weights  huggingface.co/VAST-AI/TripoSG @ WEIGHTS_REVISION (MIT)
DINOv2 (inside the weights folder, Apache-2.0) is run with Hugging Face transformers.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .. import paths

WEIGHTS_REPO = "VAST-AI/TripoSG"
WEIGHTS_REVISION = "2c1c516d22d58db486a058d98d31bb6177344e06"

LICENSE_NOTICE = "TripoSG weights: MIT (VAST-AI). Networks and sampler: photo2avatar (MIT)."
PAD = 0.1                       # TripoSG's own preprocessing: 10% padding around the object, white background
OCTREE_DEPTH = 9                # 513³ surface extraction (refined near the surface only)


@dataclass
class GenerateResult:
    mesh: str
    condition: str
    seed: int
    steps: int
    guidance: float
    vertices: int
    faces: int
    seconds: float
    peak_vram_gb: float
    field_queries: int
    implementation: str = "photo2avatar"
    weights_revision: str = WEIGHTS_REVISION
    license: str = LICENSE_NOTICE


def weights_dir() -> Path:
    return paths.cache_dir() / "weights" / "TripoSG-fp16"


def convert_fp16(src: Path, dst: Path) -> None:
    """Copy a diffusers folder, storing every floating-point tensor as fp16, one tensor at a time.

    The published weights are fp32 (~7.5 GB); loading them peaked at ~7 GB of RAM before the cast.
    """
    import shutil

    from safetensors import safe_open
    from safetensors.torch import save_file

    for f in src.rglob("*"):
        rel = f.relative_to(src)
        if f.is_dir() or rel.parts[0] == ".cache" or rel.name == ".complete":   # huggingface_hub bookkeeping
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix != ".safetensors":
            shutil.copy2(f, out)
            continue
        tensors = {}
        with safe_open(f, framework="pt") as sf:
            meta = sf.metadata()
            for k in sf.keys():
                t = sf.get_tensor(k)
                tensors[k] = t.half() if t.is_floating_point() else t
                del t
        save_file(tensors, out, metadata=meta)
        del tensors


def ensure_weights() -> Path:
    """fp16 copy of the pinned weights; the fp32 download is deleted after conversion."""
    import shutil

    from huggingface_hub import snapshot_download

    d = weights_dir()
    if (d / ".complete").exists() and (d / ".complete").read_text().strip() == WEIGHTS_REVISION:
        return d
    raw = paths.cache_dir() / "weights" / "TripoSG"
    print(f"photo2avatar: fetching TripoSG weights @ {WEIGHTS_REVISION[:12]} (~7.5 GB, MIT)", file=sys.stderr)
    snapshot_download(WEIGHTS_REPO, revision=WEIGHTS_REVISION, local_dir=raw)
    print("photo2avatar: converting TripoSG weights to fp16", file=sys.stderr)
    if d.exists():
        shutil.rmtree(d)
    convert_fp16(raw, d)
    (d / ".complete").write_text(WEIGHTS_REVISION)
    shutil.rmtree(raw)
    return d


def condition_image(person_png: str | Path) -> Image.Image:
    """The RGB image TripoSG is trained on: object on white, cropped to its box, padded to a square."""
    rgba = Image.open(person_png).convert("RGBA")
    a = np.asarray(rgba)[..., 3]
    ys, xs = np.nonzero(a > 0)
    if len(xs) == 0:
        raise ValueError(f"{person_png} is fully transparent")
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop = rgba.crop((x0, y0, x1, y1))
    w, h = crop.size
    side = round(max(w, h) * (1 + 2 * PAD))
    out = Image.new("RGB", (side, side), (255, 255, 255))
    out.paste(crop, ((side - w) // 2, (side - h) // 2), crop)
    return out


_NET = None


def load_pipeline():
    """The networks, on the CPU until `generate` needs each of them."""
    global _NET
    if _NET is None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("TripoSG needs a CUDA GPU (run `photo2avatar doctor`)")
        from .tsg.pipeline import load_networks

        _NET = load_networks(ensure_weights())
    return _NET


def unload() -> None:
    """Free the networks (RAM and VRAM) before the Blender stages."""
    global _NET
    if _NET is None:
        return
    import contextlib
    import ctypes
    import gc

    import torch

    _NET = None
    gc.collect()
    torch.cuda.empty_cache()
    with contextlib.suppress(OSError, AttributeError):       # glibc keeps freed gigabytes to itself unless asked
        ctypes.CDLL(None).malloc_trim(0)


def generate(person_png: str | Path, out_dir: str | Path, seed: int = 42, steps: int = 50,
             guidance: float = 7.0) -> GenerateResult:
    """person.png from `prep` -> out_dir/raw.glb (+ condition.png, generate.json)."""
    import torch
    import trimesh

    from .tsg.pipeline import extract, image_features, sample

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cond = condition_image(person_png)
    cond.save(out / "condition.png")
    net = load_pipeline()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    latents = sample(net, image_features(net, cond), seed=seed, steps=steps, guidance=guidance)
    verts, faces = extract(net, latents, depth=OCTREE_DEPTH)
    peak = torch.cuda.max_memory_allocated() / 1e9
    torch.cuda.empty_cache()
    mesh = trimesh.Trimesh(verts, faces, process=False)
    mesh.merge_vertices()                    # marching cubes emits unshared corners
    mesh.export(out / "raw.glb")
    res = GenerateResult(str(out / "raw.glb"), str(out / "condition.png"), seed, steps, guidance,
                         len(mesh.vertices), len(mesh.faces), round(time.time() - t, 1), round(peak, 2),
                         int(extract.stats["queries"]))
    (out / "generate.json").write_text(json.dumps({"backend": "triposg", **asdict(res)}, indent=1))
    return res
