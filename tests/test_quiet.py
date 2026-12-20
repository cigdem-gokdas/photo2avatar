from photo2avatar._quiet import is_noise


def test_noise_lines():
    assert is_noise(b"INFO: [accelerator_registry.cc:43] DestroyAccelerator\n")
    assert is_noise(b"\x1b[0;93m2026 [W:onnxruntime:Default, device_discovery.cc:164] GPU device discovery failed\n")
    assert not is_noise(b"photo2avatar prep: no face found\n")
    assert not is_noise(b"Traceback (most recent call last):\n")
