"""Foreground matte with BiRefNet (portrait weights, ONNX)."""

from __future__ import annotations

import functools

import numpy as np
from PIL import Image

from .. import models

SIZE = 1024
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@functools.lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    if hasattr(ort, "preload_dlls"):          # CUDA/cuDNN from the nvidia-* wheels
        try:
            ort.preload_dlls()
        except Exception:
            pass
    avail = ort.get_available_providers()
    # 1024² BiRefNet needs >5 GB VRAM; on 8 GB cards a growing arena spills into shared memory
    # (10x slower), so allocate exactly and give memory back after every run (see _run_options)
    cuda = ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})
    providers = [cuda] if "CUDAExecutionProvider" in avail else []
    providers.append("CPUExecutionProvider")
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.enable_cpu_mem_arena = False         # lower peak RAM on the CPU fallback
    return ort.InferenceSession(str(models.fetch("birefnet-portrait")), opts, providers=providers)


def _run_options():
    import onnxruntime as ort

    ro = ort.RunOptions()
    if "CUDAExecutionProvider" in _session().get_providers():
        ro.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
    return ro


def matte(img: Image.Image) -> np.ndarray:
    """Alpha in [0, 1] at the image's size."""
    sess = _session()
    x = np.asarray(img.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC), np.float32) / 255
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
    logits = sess.run(None, {sess.get_inputs()[0].name: x}, _run_options())[0][0, 0]
    a = 1 / (1 + np.exp(-logits.astype(np.float32)))
    return np.asarray(Image.fromarray(a, "F").resize(img.size, Image.BILINEAR)).clip(0, 1)
