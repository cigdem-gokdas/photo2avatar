"""Image -> mesh with the TripoSG weights, using photo2avatar's own networks (model.py, MIT).

  1. DINOv2-large features of the condition image (Hugging Face transformers, Apache-2.0).
  2. Rectified-flow sampling: x runs from noise (t = 1000) to the shape latent (t = 0) in equal steps,
     x <- x + (t - t_next) / 1000 * v, with classifier-free guidance against all-zero image features.
  3. Surface extraction: the decoder's field on a coarse grid, refined only near the surface, then
     marching cubes (scikit-image) at the zero level.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import DiT, ShapeDecoder

BOUND = 1.005                   # the field is decoded in [-BOUND, BOUND]^3
N_LATENTS = 2048


def _load(module: torch.nn.Module, file: Path, skip: tuple[str, ...] = ()) -> torch.nn.Module:
    from safetensors.torch import load_file

    sd = {k: v for k, v in load_file(str(file)).items() if not k.startswith(skip)}
    module.load_state_dict(sd, strict=True, assign=True)      # take the tensors over, no second copy
    return module


@dataclass
class Networks:
    dit: DiT
    decoder: ShapeDecoder
    image_encoder: torch.nn.Module
    image_processor: object


def load_networks(weights: str | Path, dtype=torch.float16) -> Networks:
    """All on the CPU; `generate` moves each to the GPU while it is needed."""
    import json

    from transformers import BitImageProcessor, Dinov2Model

    w = Path(weights)
    with torch.device("meta"):
        dit = DiT(**json.loads((w / "transformer" / "config.json").read_text()))
        dec = ShapeDecoder(**json.loads((w / "vae" / "config.json").read_text()))
    dit = _load(dit, w / "transformer" / "diffusion_pytorch_model.safetensors")
    dec = _load(dec, w / "vae" / "diffusion_pytorch_model.safetensors", skip=("encoder.", "quant."))
    enc = Dinov2Model.from_pretrained(str(w / "image_encoder_dinov2"), torch_dtype=dtype)
    proc = BitImageProcessor.from_pretrained(str(w / "feature_extractor_dinov2"))
    return Networks(dit.to(dtype).eval(), dec.to(dtype).eval(), enc.eval(), proc)


@torch.no_grad()
def image_features(net: Networks, image, device="cuda") -> torch.Tensor:
    px = net.image_processor(images=image, return_tensors="pt").pixel_values
    net.image_encoder.to(device)
    out = net.image_encoder(px.to(device, net.image_encoder.dtype)).last_hidden_state
    net.image_encoder.to("cpu")
    return out


@torch.no_grad()
def sample(net: Networks, ctx: torch.Tensor, seed: int = 42, steps: int = 50, guidance: float = 7.0,
           device="cuda", callback=None) -> torch.Tensor:
    """Shape latents (1, 2048, 64) for image features ctx (1, 257, 1024)."""
    dit = net.dit.to(device)
    dtype = next(dit.parameters()).dtype
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((1, N_LATENTS, dit.proj_in.in_features), generator=g, device=device, dtype=dtype)
    ctx2 = torch.cat([torch.zeros_like(ctx), ctx]).to(dtype)
    ts = torch.linspace(1000.0, 0.0, steps + 1, device=device)
    for i in range(steps):
        t, t_next = ts[i], ts[i + 1]
        v = dit(torch.cat([x, x]), t.expand(2), ctx2)
        v = v[0:1] + guidance * (v[1:2] - v[0:1])
        x = x + ((t - t_next) / 1000.0).to(dtype) * v
        if callback:
            callback(i, steps)
    dit.to("cpu")
    return x


def _grid_points(res: int, device) -> torch.Tensor:
    a = torch.linspace(-BOUND, BOUND, res, device=device)
    return torch.stack(torch.meshgrid(a, a, a, indexing="ij"), -1)


@torch.no_grad()
def extract(net: Networks, latents: torch.Tensor, depth: int = 9, coarse_depth: int = 7, chunk: int = 100_000,
            near_level: float = 2.0, device="cuda") -> tuple[np.ndarray, np.ndarray]:
    """Zero level of the decoder field as (vertices, faces), vertices in [-BOUND, BOUND]^3.

    The field is evaluated on a (2^coarse_depth + 1)^3 grid; each finer level is interpolated from the one
    before and evaluated again only at points next to a sign change, so a 513^3 grid costs a few million
    queries instead of 135 million.
    """
    from skimage.measure import marching_cubes

    dec = net.decoder.to(device)
    kv = dec.latent_context(latents.to(device, next(dec.parameters()).dtype))

    def field(p: torch.Tensor) -> torch.Tensor:
        out = torch.empty(len(p), device=device, dtype=torch.float32)
        for i in range(0, len(p), chunk):
            out[i:i + chunk] = dec.query(kv, p[None, i:i + chunk].to(kv[0].dtype))[0].float()
        return out

    res = 2 ** coarse_depth + 1
    vol = field(_grid_points(res, device).view(-1, 3)).view(res, res, res)
    queries = res ** 3
    for _ in range(depth - coarse_depth):
        # cells of this level with both signs among their corners, grown by one cell, carried to the next;
        # also cells with a corner close to zero: a thin layer (a shirt over the body) can fit between two
        # coarse samples without changing their sign
        pos = (vol > 0)[None, None].half()
        near = (vol.abs() < near_level)[None, None].half()
        mixed = (F.max_pool3d(pos, 2, 1) != -F.max_pool3d(-pos, 2, 1)) | (F.max_pool3d(near, 2, 1) > 0)
        mixed = F.max_pool3d(mixed.half(), 3, 1, 1)
        res = 2 * res - 1
        vol = F.interpolate(vol[None, None], size=(res, res, res), mode="trilinear", align_corners=True)[0, 0]
        band = F.interpolate(mixed, size=(res - 1,) * 3, mode="nearest")
        band = F.max_pool3d(band, 2, 1, 1)[0, 0] > 0                            # cells -> their corners
        del pos, mixed
        idx = band.nonzero()
        del band
        for i in range(0, len(idx), 4 * chunk):
            j = idx[i:i + 4 * chunk]
            vol[j[:, 0], j[:, 1], j[:, 2]] = field(j.float() / (res - 1) * (2 * BOUND) - BOUND)
        queries += len(idx)
        del idx
    self_stats = {"queries": queries, "resolution": res}
    net.decoder.to("cpu")
    kv = None                    # free the cached keys/values
    torch.cuda.empty_cache()
    extract.stats = self_stats
    for d in range(3):                       # the surface closes where a shape runs out of the box
        for end in (0, -1):
            vol.select(d, end).clamp_(min=1.0)
    grid = vol.cpu().numpy()
    del vol
    if not grid.min() < 0 < grid.max():
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.int64)
    v, f, _, _ = marching_cubes(grid, 0.0)
    return (v * (2 * BOUND / (res - 1)) - BOUND).astype(np.float32), f.astype(np.int64)
