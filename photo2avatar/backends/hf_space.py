"""Remote shape generation on public Hugging Face Spaces (`--runner hf`), for machines without a big GPU.

The prepared photo is uploaded to the model authors' own demo Space and the returned GLB is used as the
raw shape; its texture, if any, is ignored (the photo is projected later anyway). The Spaces run on shared
ZeroGPU hardware with a daily quota per user: log in with `HF_TOKEN` for a larger one. Each Space keeps
the license of its model (see the README table): Hunyuan3D-2.1 is not licensed in the EU, the UK or
South Korea, whoever runs it.

Note that this sends the photo to a third-party service.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

SPACES = {
    "triposg": "VAST-AI/TripoSG",
    "trellis": "trellis-community/TRELLIS",
    "trellis2": "microsoft/TRELLIS.2",
    "hunyuan": "tencent/Hunyuan3D-2.1",
}


@dataclass
class RemoteResult:
    mesh: str
    condition: str
    backend: str
    space: str
    seed: int
    vertices: int
    faces: int
    seconds: float
    orientation_score: float = 0.0


def _client(space: str):
    try:
        from gradio_client import Client
    except ImportError as e:
        raise RuntimeError("the hf runner needs gradio_client: `uv sync --extra hf`") from e
    return Client(space, token=os.environ.get("HF_TOKEN") or None, verbose=False)


def _call(backend: str, image: Path, seed: int) -> str:
    from gradio_client import handle_file

    c = _client(SPACES[backend])
    if backend == "triposg":
        # TripoSG's own preprocessing is what condition_image() already did (object on white, padded)
        return c.predict(handle_file(str(image)), seed, 50, 7.0, True, 200_000, api_name="/image_to_3d")
    if backend == "trellis":
        try:
            c.predict(api_name="/start_session")
        except Exception:  # noqa: BLE001 - older revisions of the Space have no session endpoint
            pass
        prompt = c.predict(handle_file(str(image)), api_name="/preprocess_image")
        out = c.predict(handle_file(prompt), [], seed, 7.5, 12, 3.0, 12, "stochastic", 0.5, 1024,
                        api_name="/generate_and_extract_glb")
        return out[2] or out[1]
    if backend == "trellis2":                 # untested to the end: it asks for more GPU time than a free account has
        c.predict(api_name="/start_session")
        prompt = c.predict(handle_file(str(image)), api_name="/preprocess_image")
        out = c.predict(image=handle_file(prompt["path"] if isinstance(prompt, dict) else prompt), seed=seed,
                        resolution="1024", decimation_target=300_000, texture_size=1024, api_name="/generate_glb")
        return out[0] if isinstance(out, (list, tuple)) else out
    if backend == "hunyuan":
        out = c.predict(handle_file(str(image)), None, None, None, None, 30, 5.0, seed, 384, True, 8000, False,
                        api_name="/shape_generation")
        return out[0]
    raise ValueError(f"unknown backend {backend!r}; choose from {', '.join(SPACES)}")


def generate(condition_png: str | Path, out_dir: str | Path, backend: str, seed: int = 42) -> RemoteResult:
    """Prepared condition image -> out_dir/raw.glb via the backend's public Space."""
    import trimesh

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    path = _call(backend, Path(condition_png), seed)
    shutil.copy(path, out / "space.glb")
    from .orient import find_rotation, normalise

    scene = trimesh.load(out / "space.glb", force="scene")
    raw = scene.to_geometry() if hasattr(scene, "to_geometry") else scene.dump(concatenate=True)
    raw = trimesh.Trimesh(raw.vertices, raw.faces, process=False)
    raw.merge_vertices()
    R, score = find_rotation(raw)
    if score == 0:
        raise RuntimeError(f"no face found on the shape {SPACES[backend]} returned ({out / 'space.glb'})")
    mesh = trimesh.Trimesh(normalise(raw.vertices, R), raw.faces, process=False)
    mesh.export(out / "raw.glb")
    res = RemoteResult(str(out / "raw.glb"), str(condition_png), backend, SPACES[backend], seed,
                       len(mesh.vertices), len(mesh.faces), round(time.time() - t, 1), round(score, 3))
    (out / "generate.json").write_text(json.dumps({"runner": "hf", **asdict(res)}, indent=1))
    return res
