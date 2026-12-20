import math

import pytest

torch = pytest.importorskip("torch")
M = pytest.importorskip("photo2avatar.backends.tsg.model")


def test_timestep_features_sin_then_cos():
    f = M.timestep_features(torch.tensor([1000.0]), 8)
    assert f.shape == (1, 8)
    assert f[0, 0].item() == pytest.approx(math.sin(1000.0), abs=1e-4)
    assert f[0, 4].item() == pytest.approx(math.cos(1000.0), abs=1e-4)


def test_fourier_features_layout():
    p = torch.tensor([[0.5, -0.25, 1.0]])
    f = M.fourier_features(p, n_freq=8)
    assert f.shape == (1, 51)
    assert torch.equal(f[0, :3], p[0])
    assert f[0, 3 + 1].item() == pytest.approx(math.sin(0.5 * 2), abs=1e-6)       # x at 2^1
    assert f[0, 3 + 8].item() == pytest.approx(math.sin(-0.25), abs=1e-6)         # y at 2^0
    assert f[0, 27 + 8 + 2].item() == pytest.approx(math.cos(-0.25 * 4), abs=1e-6)  # cos, y at 2^2


def test_checkpoint_names_and_shapes():
    """Small configs, same layout as the published checkpoint."""
    dit = M.DiT(in_channels=8, width=64, num_layers=5, num_attention_heads=4, cross_attention_dim=32)
    names = dict(dit.named_parameters())
    assert names["blocks.3.skip_linear.weight"].shape == (64, 128) and "blocks.2.skip_linear.weight" not in names
    assert names["blocks.0.attn1.norm_q.weight"].shape == (16,)
    assert names["blocks.0.ff.net.0.proj.weight"].shape == (256, 64)
    assert names["time_proj.linear_1.weight"].shape == (256, 64)
    dec = M.ShapeDecoder(latent_channels=8, width_decoder=32, num_layers_decoder=2, num_attention_heads=4)
    names = dict(dec.named_parameters())
    assert names["decoder.proj_query.weight"].shape == (32, 51)
    assert "decoder.blocks.2.attn2.norm_cross.weight" in names and "decoder.blocks.1.attn1.to_q.weight" in names


def test_forward_shapes():
    torch.manual_seed(0)
    dit = M.DiT(in_channels=8, width=64, num_layers=5, num_attention_heads=4, cross_attention_dim=32).eval()
    with torch.no_grad():
        v = dit(torch.randn(2, 10, 8), torch.tensor([1000.0, 500.0]), torch.randn(2, 7, 32))
    assert v.shape == (2, 10, 8) and torch.isfinite(v).all()
    dec = M.ShapeDecoder(latent_channels=8, width_decoder=32, num_layers_decoder=2, num_attention_heads=4).eval()
    with torch.no_grad():
        kv = dec.latent_context(torch.randn(1, 10, 8))
        y = dec.query(kv, torch.rand(1, 100, 3) * 2 - 1)
    assert y.shape == (1, 100) and torch.isfinite(y).all()


def test_self_attention_head_layout():
    """Per head, q, k and v are consecutive slices of the concatenated projections."""
    torch.manual_seed(0)
    a = M.Attention(8, 2).eval()
    x = torch.randn(1, 5, 8)
    qkv = torch.cat([a.to_q(x), a.to_k(x), a.to_v(x)], -1).view(1, 5, 2, 12)
    q, k, v = (qkv[..., i * 4:(i + 1) * 4].transpose(1, 2) for i in range(3))
    o = torch.softmax(q @ k.transpose(-1, -2) / 2.0, -1) @ v
    ref = a.to_out[0](o.transpose(1, 2).reshape(1, 5, 8))
    with torch.no_grad():
        assert torch.allclose(a(x), ref, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="diso needs CUDA")
def test_extract_sphere():
    import numpy as np

    from photo2avatar.backends.tsg import pipeline as P

    class Sphere(torch.nn.Module):
        def latent_context(self, z):
            return (z, z)

        def query(self, kv, p):
            return p.float().norm(dim=-1) - 0.5

    net = P.Networks(None, Sphere(), None, None)
    net.decoder.parameters = lambda: iter([torch.zeros(1, dtype=torch.float32, device="cuda")])
    v, f = P.extract(net, torch.zeros(1, 1, 1), depth=6, coarse_depth=4)
    r = np.linalg.norm(v, axis=1)
    assert len(f) > 1000 and abs(r.mean() - 0.5) < 0.01


@pytest.mark.skipif(not torch.cuda.is_available(), reason="diso needs CUDA")
def test_extract_thin_shell_between_coarse_samples():
    """A 0.08 thick slab between two planes of a 9^3 grid (x = 0.126, 0.377) must still come out."""
    import numpy as np

    from photo2avatar.backends.tsg import pipeline as P

    class Shell(torch.nn.Module):
        def latent_context(self, z):
            return (z, z)

        def query(self, kv, p):
            return (p.float()[..., 0] - 0.19).abs() - 0.04

    net = P.Networks(None, Shell(), None, None)
    net.decoder.parameters = lambda: iter([torch.zeros(1, dtype=torch.float32, device="cuda")])
    v, f = P.extract(net, torch.zeros(1, 1, 1), depth=6, coarse_depth=3)
    x = v[:, 0]
    assert (np.abs(x - 0.15) < 0.01).sum() > 500 and (np.abs(x - 0.23) < 0.01).sum() > 500
    _, missed = P.extract(net, torch.zeros(1, 1, 1), depth=6, coarse_depth=3, near_level=0.0)
    assert len(missed) == 0                          # sign changes alone do not see it
