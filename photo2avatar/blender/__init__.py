"""Headless Blender scripts and a helper to run them."""

from __future__ import annotations

import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


class BlenderError(RuntimeError):
    pass


def run(script: str, *args: str, timeout: float = 1800, blend: str | Path | None = None) -> str:
    """Run one of this folder's scripts in background Blender (on `blend` if given); stdout on success."""
    from ..doctor import find_blender

    exe = find_blender()
    if not exe:
        raise BlenderError("Blender not found (run `photo2avatar doctor`)")
    cmd = [exe, "-b", "--factory-startup", *([str(blend)] if blend else []), "-P", str(HERE / script), "--",
           *map(str, args)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise BlenderError(f"{script} timed out after {timeout:.0f} s") from e
    if p.returncode != 0 or "Traceback" in p.stderr or "Traceback" in p.stdout:
        tail = "\n".join((p.stdout + p.stderr).strip().splitlines()[-15:])
        raise BlenderError(f"{script} failed:\n{tail}")
    return p.stdout


def render_views(mesh: str | Path, png: str | Path, size: int = 512, textured: bool = False) -> Path:
    run("render_views.py", mesh, png, "--size", str(size), *(["--textured"] if textured else []))
    return Path(png)
