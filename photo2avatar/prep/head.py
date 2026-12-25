"""Optional: a head fitted to the photo with Google's GNM (Apache-2.0, code and weights), for the face's relief.

GNM needs Python 3.12 and packages of its own, so it lives in a separate environment (`photo2avatar setup-head`) and
runs as a separate process (gnm_worker.py). Without it, or if it fails, the face gets the template head's relief."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .. import paths

GNM_COMMIT = "69a73d4e70c0daacdb2af9e71cc8e52260868781"
GNM_PACKAGE = f"google-gnm[predict] @ git+https://github.com/google/GNM.git@{GNM_COMMIT}"
NEED_GB = 6.2                # memory the fit takes at its peak
TIMEOUT_S = 1200             # the first run also downloads the models (2 GB)
GRAZING = 0.15               # cosine below which skin is too edge-on to be hit reliably
DEPTH_JUMP = 0.004           # m between a landmark's ray hit and the skin round it: the ray slipped past the edge
MAX_MISFIT = 0.06            # of the face's width: a fitted head further off the photo's landmarks is not used


class HeadError(RuntimeError):
    pass


def env_dir() -> Path:
    return paths.cache_dir() / "gnm-env"


def env_python() -> Path:
    return env_dir() / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def installed() -> bool:
    mark = env_dir() / ".complete"
    return env_python().exists() and mark.exists() and mark.read_text().strip() == GNM_COMMIT


def install() -> None:
    """Make GNM's own environment (about 3 GB; the models, 2 GB, come with the first head)."""
    uv = shutil.which("uv")
    if not uv:
        raise HeadError("uv is needed to set this up: https://docs.astral.sh/uv/")
    env_dir().parent.mkdir(parents=True, exist_ok=True)
    for cmd in (["venv", "--python", "3.12", "--allow-existing", str(env_dir())],
                ["pip", "install", "--python", str(env_python()), GNM_PACKAGE]):
        if subprocess.run([uv, *cmd]).returncode:
            raise HeadError(f"`uv {cmd[0]}` failed")
    (env_dir() / ".complete").write_text(GNM_COMMIT)


def free_memory_gb() -> float | None:
    """Memory and swap a new process can still get; None where that is not known."""
    try:
        with open("/proc/meminfo") as f:
            kb = dict((x.split(":")[0], int(x.split()[1])) for x in f)
        return (kb["MemAvailable"] + kb["SwapFree"]) / 1024**2
    except (OSError, KeyError, ValueError, IndexError):
        return None


def landmarks_on_head(V: np.ndarray, F: np.ndarray, skin: np.ndarray, ears: np.ndarray, lm2: np.ndarray,
                      lm3: np.ndarray, photo: np.ndarray) -> tuple[np.ndarray, float]:
    """The photo's 478 landmarks on the fitted head, y up and z towards the viewer, and how far off they are at most
    (share of the face's width).

    V, F: the head as the camera sees it (camera at the origin); skin, ears: vertex masks; lm2, lm3: GNM's own
    landmarks in the photo's pixels and in space, which give the camera; photo: MediaPipe's, in pixels."""
    import trimesh
    from scipy.spatial import cKDTree

    V, lm2, lm3 = (np.asarray(x, float) for x in (V, lm2, lm3))
    cam = [np.linalg.lstsq(np.c_[lm3[:, k] / lm3[:, 2], np.ones(len(lm3))], lm2[:, k], rcond=None)[0] for k in (0, 1)]
    F = F[skin[F].all(1)]
    head = trimesh.Trimesh(V, F, process=False)
    ray = np.c_[[(photo[:, k] - cam[k][1]) / cam[k][0] for k in (0, 1)]].T
    ray = np.c_[ray, np.ones(len(ray))] * np.sign(np.median(V[:, 2]))
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    at = np.full((len(photo), 3), np.nan)
    hit, i, _ = head.ray.intersects_location(np.zeros_like(ray), ray, multiple_hits=False)
    at[i] = hit
    # near the outline a ray grazes the cheek or slips past it: there the nearest skin that faces the camera counts
    facing = (head.vertex_normals * -V / np.linalg.norm(V, axis=1, keepdims=True)).sum(1)
    if np.median(facing[skin & (np.abs(V[:, 2]) < np.percentile(np.abs(V[skin, 2]), 20))]) < 0:
        facing = -facing
    front = np.nonzero(skin & ~ears & (facing > GRAZING))[0]
    if len(front) == 0:
        raise HeadError("the fitted head does not face the camera")
    px = np.c_[[cam[k][0] * V[front, k] / V[front, 2] + cam[k][1] for k in (0, 1)]].T
    far, j = cKDTree(px).query(photo[:, :2])
    near = V[front[j]]
    off = ~np.isfinite(at).all(1) | (np.abs(at[:, 2] - near[:, 2]) > DEPTH_JUMP)
    off[468:] = False                                 # the irises are not on the skin
    at[off] = near[off]
    up = -np.sign(cam[1][0] * np.median(V[:, 2]))     # pixels count downwards
    toward = -np.sign(np.median(V[:, 2]))
    misfit = float(far[:468].max() / np.ptp(photo[:468, 0]))
    return np.c_[up * toward * at[:, 0], up * at[:, 1], toward * at[:, 2]], misfit


def fit_head(prep_dir: str | Path) -> float:
    """Fit a head to prep_dir's person.png and write head.npz beside it (~2 minutes on the CPU); returns the misfit."""
    from . import matting

    prep = Path(prep_dir)
    out = prep / "head.npz"
    out.unlink(missing_ok=True)
    if not installed():
        raise HeadError("GNM is not set up: run `photo2avatar setup-head`")
    matting._session.cache_clear()                    # the cut-out is done; its model need not take memory now
    free = free_memory_gb()
    if free is not None and free < NEED_GB:
        raise HeadError(f"the fit needs {NEED_GB:.0f} GB of memory, {free:.1f} GB are free")
    raw = prep / "gnm.npz"
    raw.unlink(missing_ok=True)
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "TF_CPP_MIN_LOG_LEVEL": "3"}
    env.pop("PYTHONPATH", None)
    try:
        p = subprocess.run([str(env_python()), str(Path(__file__).with_name("gnm_worker.py")),
                            str(prep / "person.png"), str(raw)], capture_output=True, text=True, timeout=TIMEOUT_S,
                           env=env)
    except subprocess.TimeoutExpired:
        raise HeadError(f"no result after {TIMEOUT_S // 60} minutes") from None
    if p.returncode or not raw.exists():
        if p.returncode in (-9, 137):
            raise HeadError("the fit ran out of memory")
        raise HeadError("the fit failed: " + ((p.stderr or p.stdout).strip().splitlines() or ["no message"])[-1])
    d = np.load(raw)
    photo = np.array(json.loads((prep / "face.json").read_text())["landmarks"], float)
    at, misfit = landmarks_on_head(d["V"], d["F"], d["skin"], d["ears"], d["lm2"], d["lm3"], photo)
    raw.unlink()
    if misfit > MAX_MISFIT:
        raise HeadError(f"the fitted head is off the photo by {100 * misfit:.0f}% of the face's width")
    np.savez(out, landmarks=at, misfit=misfit)
    return misfit
