"""Model files: downloaded on first use into the cache, checked against a pinned SHA-256."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import paths


@dataclass(frozen=True)
class ModelFile:
    filename: str
    url: str
    sha256: str
    size: int
    license: str


MODELS: dict[str, ModelFile] = {
    "birefnet-portrait": ModelFile(
        "BiRefNet-portrait-epoch_150.onnx",
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-portrait-epoch_150.onnx",
        "1ba1c8ff5a7bbfadc8d8d13fb11d7be793f91f23d9d466549e37a854f6668f99", 972666916, "MIT (BiRefNet)",
    ),
    "face-landmarker": ModelFile(
        "face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff", 3758596, "Apache-2.0 (MediaPipe)",
    ),
    "pose-landmarker": ModelFile(
        "pose_landmarker_heavy.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/"
        "pose_landmarker_heavy.task",
        "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b", 30664242, "Apache-2.0 (MediaPipe)",
    ),
    "selfie-multiclass": ModelFile(
        "selfie_multiclass_256x256.tflite",
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/"
        "selfie_multiclass_256x256.tflite",
        "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0", 16371837, "Apache-2.0 (MediaPipe)",
    ),
}

# TalkingHead's MPFB rig (Mika Suominen): bone layout and weights are CC0, the add-on (read only for its bone
# axis table) is MIT. Pinned to one commit.
_TH = "https://raw.githubusercontent.com/met4citizen/TalkingHead/7dfb8c08d76ade04d399c9f93347d606cfa426f1/blender/MPFB/"
MODELS.update({
    "talkinghead-rig": ModelFile(
        "talkinghead.mpfbskel", _TH + "talkinghead.mpfbskel",
        "a3965c8298137dbc07cadcd0863974fc2e523a62245cf4719b5f266d9cbad058", 80119, "CC0 (TalkingHead MPFB rig)",
    ),
    "talkinghead-weights": ModelFile(
        "talkinghead.mhw", _TH + "talkinghead.mhw",
        "8d0175a31e2255a322efbcd051a2a0c738a552168feaa28a3975d6be22c8af0e", 2922565, "CC0 (TalkingHead MPFB rig)",
    ),
    "talkinghead-addon": ModelFile(
        "talkinghead-addon.py", _TH + "talkinghead-addon.py",
        "5afe86034e916b229eb026283f07399e22680f54d2109628234d96e5bd7f9669", 31920, "MIT (TalkingHead)",
    ),
})


def models_dir() -> Path:
    return paths.cache_dir() / "models"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, size: int) -> None:
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    req = urllib.request.Request(url, headers={"User-Agent": "photo2avatar"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            done, last = 0, -1
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                pct = int(100 * done / size) if size else 0
                if sys.stderr.isatty() and pct != last:
                    print(f"\r  downloading {dest.name}: {pct}%", end="", file=sys.stderr, flush=True)
                    last = pct
        if sys.stderr.isatty():
            print(file=sys.stderr)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def fetch(key: str) -> Path:
    """Path to a verified local copy of a model, downloading it the first time."""
    m = MODELS[key]
    dest = models_dir() / m.filename
    stamp = dest.with_name(dest.name + ".verified")
    if dest.exists() and stamp.exists() and stamp.read_text().strip() == m.sha256 and dest.stat().st_size == m.size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size != m.size:
        if shutil.disk_usage(dest.parent).free < m.size * 1.1:
            raise OSError(f"not enough disk space for {m.filename} ({m.size / 1e9:.1f} GB) in {dest.parent}")
        print(f"photo2avatar: fetching {m.filename} ({m.size / 1e6:.0f} MB, {m.license})", file=sys.stderr)
        _download(m.url, dest, m.size)
    got = sha256_of(dest)
    if got != m.sha256:
        dest.unlink()
        raise OSError(f"{m.filename}: checksum mismatch (got {got[:12]}…, want {m.sha256[:12]}…); deleted, retry")
    stamp.write_text(m.sha256)
    return dest
