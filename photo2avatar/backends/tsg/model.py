"""TripoSG networks, written for photo2avatar (MIT).

An independent implementation of the networks in "TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale
Rectified Flow Models" (Li et al., 2025, arXiv:2502.06608) that loads the published MIT weights
(huggingface.co/VAST-AI/TripoSG). It was written from the paper, the checkpoint's configs and tensor names
and shapes, and the inputs and outputs of the original modules observed as black boxes; the original
inference code was not used as a source.

  DiT     latent tokens (2048 x 64) -> velocity; a time token is prepended, image features (DINOv2) enter
          through cross-attention, the second half of the blocks gets long skips from the first half.
  decoder latent tokens -> self-attention stack -> one cross-attention from Fourier-encoded query points
          -> one scalar per point (the shape's field, inside > threshold).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class LayerNorm32(nn.LayerNorm):
    """LayerNorm computed in float32 whatever the activations are."""

    def forward(self, x):
        w = self.weight.float() if self.weight is not None else None
        b = self.bias.float() if self.bias is not None else None
        return F.layer_norm(x.float(), self.normalized_shape, w, b, self.eps).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


class Attention(nn.Module):
    """Multi-head attention; checkpoint names: to_q/to_k/to_v (no bias), to_out.0, optional norm_q/norm_k."""

    def __init__(self, dim: int, heads: int, kv_dim: int | None = None, qk_norm: bool = False,
                 kv_norm: bool = False):
        super().__init__()
        kv_dim = kv_dim or dim
        self.heads = heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(kv_dim, dim, bias=False)
        self.to_v = nn.Linear(kv_dim, dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim)])
        if qk_norm:
            self.norm_q = RMSNorm(dim // heads)
            self.norm_k = RMSNorm(dim // heads)
        self.norm_cross = LayerNorm32(kv_dim, eps=1e-5) if kv_norm else None

    def kv(self, ctx):
        """Keys and values from ctx. The checkpoint's per-head layout: [k_h | v_h] are consecutive slices of
        the concatenated projections (cross-attention), [q_h | k_h | v_h] for self-attention."""
        if self.norm_cross is not None:
            ctx = self.norm_cross(ctx)
        b, n, _ = ctx.shape
        kv = torch.cat([self.to_k(ctx), self.to_v(ctx)], -1).view(b, n, self.heads, -1).transpose(1, 2)
        k, v = kv.chunk(2, -1)
        if hasattr(self, "norm_k"):
            k = self.norm_k(k)
        return k, v

    def forward(self, x, ctx=None, kv=None):
        b, n, d = x.shape
        if ctx is None and kv is None:
            qkv = torch.cat([self.to_q(x), self.to_k(x), self.to_v(x)], -1).view(b, n, self.heads, -1)
            q, k, v = qkv.transpose(1, 2).chunk(3, -1)
            if hasattr(self, "norm_q"):
                q, k = self.norm_q(q), self.norm_k(k)
        else:
            q = self.to_q(x).view(b, n, self.heads, -1).transpose(1, 2)
            if hasattr(self, "norm_q"):
                q = self.norm_q(q)
            k, v = kv if kv is not None else self.kv(ctx)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.to_out[0](o.transpose(1, 2).reshape(b, n, d))


class GELUProj(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.proj = nn.Linear(dim, hidden)

    def forward(self, x):
        return F.gelu(self.proj(x))


class FeedForward(nn.Module):
    """Checkpoint names: net.0.proj (dim -> 4 dim, GELU), net.2 (back to dim)."""

    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        self.net = nn.ModuleList([GELUProj(dim, dim * mult), nn.Identity(), nn.Linear(dim * mult, dim)])

    def forward(self, x):
        return self.net[2](self.net[0](x))


class DiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ctx_dim: int, skip: bool):
        super().__init__()
        if skip:
            self.skip_linear = nn.Linear(2 * dim, dim)
            self.skip_norm = LayerNorm32(dim, eps=1e-6)
        self.norm1 = LayerNorm32(dim, eps=1e-6)
        self.attn1 = Attention(dim, heads, qk_norm=True)
        self.norm2 = LayerNorm32(dim, eps=1e-6)
        self.attn2 = Attention(dim, heads, kv_dim=ctx_dim, qk_norm=True)
        self.norm3 = LayerNorm32(dim, eps=1e-6)
        self.ff = FeedForward(dim)

    def forward(self, x, ctx, skip=None, ctx_kv=None):
        if skip is not None:
            x = self.skip_norm(self.skip_linear(torch.cat([skip, x], -1)))
        x = x + self.attn1(self.norm1(x))
        x = x + self.attn2(self.norm2(x), ctx, kv=ctx_kv)
        return x + self.ff(self.norm3(x))


def timestep_features(t: torch.Tensor, dim: int) -> torch.Tensor:
    """[sin | cos] of t at frequencies 10000^(-i/(dim/2)), i = 0 .. dim/2 - 1."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class TimeMLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, hidden)
        self.linear_2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.linear_2(F.gelu(self.linear_1(x)))


class DiT(nn.Module):
    """config.json: in_channels 64, width 2048, num_layers 21, num_attention_heads 16, cross_attention_dim 1024."""

    def __init__(self, in_channels=64, width=2048, num_layers=21, num_attention_heads=16,
                 cross_attention_dim=1024, **_):
        super().__init__()
        self.width = width
        self.time_proj = TimeMLP(width, 4 * width)
        self.proj_in = nn.Linear(in_channels, width)
        half = num_layers // 2
        self.blocks = nn.ModuleList(
            DiTBlock(width, num_attention_heads, cross_attention_dim, skip=i > half) for i in range(num_layers))
        self.norm_out = LayerNorm32(width, eps=1e-6)
        self.proj_out = nn.Linear(width, in_channels)

    def forward(self, x, t, ctx):
        """x (B, N, 64) latents, t (B,) in [0, 1000], ctx (B, 257, 1024) image features -> (B, N, 64)."""
        temb = self.time_proj(timestep_features(t, self.width).to(x.dtype))[:, None]
        h = torch.cat([temb, self.proj_in(x)], 1)
        half = len(self.blocks) // 2
        skips = []
        for i, blk in enumerate(self.blocks):
            h = blk(h, ctx, skip=skips.pop() if i > half else None)
            if i < half:
                skips.append(h)
        return self.proj_out(self.norm_out(h)[:, 1:])


def fourier_features(p: torch.Tensor, n_freq: int = 8) -> torch.Tensor:
    """xyz followed by sin and cos of xyz * 2^k, k = 0 .. n_freq - 1 (3 + 6 n_freq values)."""
    f = 2.0 ** torch.arange(n_freq, device=p.device, dtype=torch.float32)
    a = (p.float()[..., :, None] * f).flatten(-2)          # x f0..f7, y f0..f7, z f0..f7
    return torch.cat([p.float(), torch.sin(a), torch.cos(a)], -1).to(p.dtype)


class DecoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int, cross: bool):
        super().__init__()
        if cross:
            self.norm2 = LayerNorm32(dim, eps=1e-5)
            self.attn2 = Attention(dim, heads, kv_norm=True)
        else:
            self.norm1 = LayerNorm32(dim, eps=1e-5)
            self.attn1 = Attention(dim, heads)
        self.norm3 = LayerNorm32(dim, eps=1e-5)
        self.ff = FeedForward(dim)

    def forward(self, x, kv=None):
        if hasattr(self, "attn1"):
            x = x + self.attn1(self.norm1(x))
        else:
            x = x + self.attn2(self.norm2(x), kv=kv)
        return x + self.ff(self.norm3(x))


class Decoder(nn.Module):
    def __init__(self, width=1024, heads=8, layers=16, n_freq=8):
        super().__init__()
        self.n_freq = n_freq
        self.blocks = nn.ModuleList(DecoderBlock(width, heads, cross=i == layers) for i in range(layers + 1))
        self.proj_query = nn.Linear(3 + 6 * n_freq, width)
        self.norm_out = nn.LayerNorm(width)
        self.proj_out = nn.Linear(width, 1)


class ShapeDecoder(nn.Module):
    """The decoding half of the VAE (vae/config.json: latent_channels 64, width_decoder 1024,
    num_layers_decoder 16, num_attention_heads 8, embed_frequency 8). The encoder is not needed."""

    def __init__(self, latent_channels=64, width_decoder=1024, num_layers_decoder=16, num_attention_heads=8,
                 embed_frequency=8, **_):
        super().__init__()
        self.post_quant = nn.Linear(latent_channels, width_decoder)
        self.decoder = Decoder(width_decoder, num_attention_heads, num_layers_decoder, embed_frequency)

    def latent_context(self, z):
        """Latents (B, N, 64) -> keys/values of the final cross-attention, computed once per shape."""
        h = self.post_quant(z)
        for blk in self.decoder.blocks[:-1]:
            h = blk(h)
        return self.decoder.blocks[-1].attn2.kv(h)

    def query(self, kv, points):
        """Field value at points (B, P, 3) in [-1, 1]^3: negative inside, positive outside (the trained
        head predicts the opposite sign; it is flipped here)."""
        d = self.decoder
        q = d.proj_query(fourier_features(points, d.n_freq).to(kv[0].dtype))
        q = d.blocks[-1](q, kv=kv)
        return -d.proj_out(d.norm_out(q))[..., 0]
