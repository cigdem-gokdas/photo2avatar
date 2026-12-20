"""Final GLB: meshopt geometry + WebP textures with glTF-Transform (MIT), run through npx."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

GLTF_TRANSFORM = "@gltf-transform/cli@4.5.1"
# keep the scene graph as it is: players look the skeleton up by name ("Armature", "Hips", ...)
KEEP = ["--flatten", "false", "--join", "false", "--simplify", "false", "--instance", "false",
        "--palette", "false"]


def compress(src: str | Path, dst: str | Path, timeout: float = 600) -> bool:
    """Write a compressed copy of src to dst; without Node.js copy it unchanged and return False."""
    src, dst = Path(src), Path(dst)
    from .doctor import find_node

    node = find_node()
    npx = shutil.which("npx", path=str(Path(node).parent)) if node else None
    if not npx:
        shutil.copy(src, dst)
        return False
    cmd = [npx, "--yes", GLTF_TRANSFORM, "optimize", str(src), str(dst), "--compress", "meshopt",
           "--texture-compress", "webp", *KEEP]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0 or not dst.exists():
        tail = "\n".join((p.stdout + p.stderr).strip().splitlines()[-8:])
        raise RuntimeError(f"glTF-Transform failed:\n{tail}")
    return True
