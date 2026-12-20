"""TripoSG backend: prepared photo -> untextured mesh.

Neither TripoSG's code nor its weights are part of photo2avatar. Both are downloaded on first use, pinned:
  code     github.com/VAST-AI-Research/TripoSG @ CODE_COMMIT (checked against CODE_SHA256)
  weights  huggingface.co/VAST-AI/TripoSG @ WEIGHTS_REVISION (MIT)
The inference code is partly under the Tencent Hunyuan and FlashVDM Community Licenses, which do not apply
in the EU, the UK or South Korea (see the NOTICE file next to the downloaded code).
"""

from __future__ import annotations

import io
import json
import sys
import tarfile
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .. import paths
from ..models import sha256_of

CODE_COMMIT = "fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c"
CODE_URL = f"https://codeload.github.com/VAST-AI-Research/TripoSG/tar.gz/{CODE_COMMIT}"
CODE_SHA256 = "3d06f11eb795bcabea7863e670e9cea02f96bfc6ec3e6db20e015e5710653682"
WEIGHTS_REPO = "VAST-AI/TripoSG"
WEIGHTS_REVISION = "2c1c516d22d58db486a058d98d31bb6177344e06"

LICENSE_NOTICE = (
    "TripoSG: weights are MIT; its inference code is partly under the Tencent Hunyuan / FlashVDM Community "
    "Licenses, which are not valid in the EU, the UK or South Korea. Downloaded separately, not part of "
    "photo2avatar."
)
PAD = 0.1                       # TripoSG's own preprocessing: 10% padding around the object, white background
OCTREE_DEPTH = 9                # 512³ surface extraction
FLASH_MIN_VRAM_GB = 12          # the faster flash decoder peaks at ~8.5 GB at depth 9; below this use hierarchical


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
    decoder: str
    peak_vram_gb: float
    code_commit: str = CODE_COMMIT
    weights_revision: str = WEIGHTS_REVISION
    license: str = LICENSE_NOTICE


def code_dir() -> Path:
    return paths.cache_dir() / "code" / f"TripoSG-{CODE_COMMIT[:12]}"


def ensure_code() -> Path:
    """Download and unpack TripoSG's `triposg` package (only that, plus LICENSE/NOTICE); put it on sys.path."""
    root = code_dir()
    if not (root / ".complete").exists():
        print(f"photo2avatar: fetching TripoSG code @ {CODE_COMMIT[:12]}\n  {LICENSE_NOTICE}", file=sys.stderr)
        req = urllib.request.Request(CODE_URL, headers={"User-Agent": "photo2avatar"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        tmp = root.with_suffix(".tar.gz")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(data)
        if sha256_of(tmp) != CODE_SHA256:
            tmp.unlink()
            raise OSError("TripoSG code archive checksum mismatch; not unpacking it")
        tmp.unlink()
        prefix = f"TripoSG-{CODE_COMMIT}/"
        keep = ("triposg/", "LICENSE", "NOTICE")
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            members = []
            for m in tf.getmembers():
                if not m.name.startswith(prefix):
                    continue
                rel = m.name[len(prefix):]
                if rel.startswith(keep) and (m.isfile() or m.isdir()):
                    m.name = rel
                    members.append(m)
            tf.extractall(root, members=members, filter="data")
        (root / ".complete").write_text(CODE_COMMIT)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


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


_PIPE = None


def load_pipeline():
    global _PIPE
    if _PIPE is None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("TripoSG needs a CUDA GPU (run `photo2avatar doctor`)")
        ensure_code()
        from triposg.pipelines.pipeline_triposg import TripoSGPipeline

        # loading straight to fp16 halves peak RAM (fp32 weights are ~7.5 GB)
        _PIPE = TripoSGPipeline.from_pretrained(str(ensure_weights()), torch_dtype=torch.float16)
        _PIPE.to(torch.float16)              # also the buffers that are not in the checkpoint
        _PIPE.vae.to("cuda")
    return _PIPE


def unload() -> None:
    """Free the pipeline (RAM and VRAM) before the Blender stages."""
    global _PIPE
    if _PIPE is None:
        return
    import gc

    import torch

    _PIPE = None
    gc.collect()
    torch.cuda.empty_cache()


def pick_decoder() -> str:
    import torch

    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    return "flash" if round(total) >= FLASH_MIN_VRAM_GB else "hierarchical"


def generate(person_png: str | Path, out_dir: str | Path, seed: int = 42, steps: int = 50,
             guidance: float = 7.0, decoder: str = "auto") -> GenerateResult:
    """person.png from `prep` -> out_dir/raw.glb (+ condition.png, generate.json)."""
    import torch
    import trimesh

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cond = condition_image(person_png)
    cond.save(out / "condition.png")
    pipe = load_pipeline()
    decoder = pick_decoder() if decoder == "auto" else decoder
    big = (pipe.transformer, pipe.image_encoder_dinov2)
    for m in big:
        m.to("cuda")

    def free_after_denoising(p, i, t_, kw):
        # surface extraction only needs the VAE: give the transformer's ~3.5 GB back first
        if i == steps - 1:
            for m in big:
                m.to("cpu")
            torch.cuda.empty_cache()
        return {}

    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    with torch.no_grad():
        verts, faces = pipe(
            image=cond, generator=torch.Generator(device="cuda").manual_seed(seed),
            num_inference_steps=steps, guidance_scale=guidance, callback_on_step_end=free_after_denoising,
            use_flash_decoder=decoder == "flash", flash_octree_depth=OCTREE_DEPTH,
            hierarchical_octree_depth=OCTREE_DEPTH,
        ).samples[0]
    peak = torch.cuda.max_memory_allocated() / 1e9
    torch.cuda.empty_cache()
    mesh = trimesh.Trimesh(np.asarray(verts, np.float32), np.ascontiguousarray(faces), process=False)
    mesh.merge_vertices()                    # the extractor emits unshared corners
    mesh.export(out / "raw.glb")
    res = GenerateResult(str(out / "raw.glb"), str(out / "condition.png"), seed, steps, guidance,
                         len(mesh.vertices), len(mesh.faces), round(time.time() - t, 1), decoder, round(peak, 2))
    (out / "generate.json").write_text(json.dumps({"backend": "triposg", **asdict(res)}, indent=1))
    return res
