# /// script
# requires-python = ">=3.10"
# dependencies = ["mcp>=2.3,<3", "pillow>=10"]
# ///
"""photo2avatar MCP server: check_setup, install, build_avatar, preview_avatar.

A small stdio server (only `mcp` and Pillow). The heavy work runs in a full photo2avatar install, found in
this order:
  1. PHOTO2AVATAR_PROJECT: a clone where `uv sync --extra triposg` (or `--extra hf`) has run;
  2. $CLAUDE_PLUGIN_DATA/photo2avatar: the clone the `install` tool makes;
  3. `photo2avatar` on PATH.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from mcp.server.mcpserver import Image, MCPServer

REPO = "https://github.com/cigdem-gokdas/photo2avatar"
PREVIEW_WIDTH = 1024
NOISE = ("INFO:", "W0000", "I0000", "WARNING: All log messages", "Downloading", "Resolved", "Prepared",
         "Installed", "Uninstalled", "Building", "Built", "Audited")

mcp = MCPServer("photo2avatar", instructions=(
    "Turns one photo of a person into a rigged, talking 3D avatar (GLB). Call check_setup "
    "first on a new machine; install sets up the heavy part once; build_avatar takes ~3 minutes; "
    "preview_avatar serves a page where the avatar talks."))
_VIEWERS: dict[str, tuple[subprocess.Popen, str]] = {}


def plugin_clone() -> Path | None:
    data = os.environ.get("CLAUDE_PLUGIN_DATA")
    return Path(data) / "photo2avatar" if data else None


def project() -> Path | None:
    if env := os.environ.get("PHOTO2AVATAR_PROJECT"):
        return Path(env).expanduser()
    clone = plugin_clone()
    if clone and (clone / "pyproject.toml").exists():
        return clone
    return None


def command(extra: str | None = "triposg") -> list[str]:
    """extra: which optional dependency set `uv run` syncs (None: leave the environment alone)."""
    if p := project():
        return ["uv", "run", "--project", str(p), *(["--extra", extra] if extra else []), "photo2avatar"]
    if exe := shutil.which("photo2avatar"):
        return [exe]
    raise RuntimeError("photo2avatar is not installed yet: call the `install` tool (or set "
                       "PHOTO2AVATAR_PROJECT to a clone where `uv sync --extra triposg` has run).")


def env() -> dict[str, str]:
    """This server's own uv environment must not leak into the project's `uv run`."""
    return {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}


def has_cuda_toolchain() -> bool:
    """An NVIDIA GPU and nvcc: what building the `triposg` extra (diso) needs."""
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    nvcc = shutil.which("nvcc") or (home and os.access(Path(home) / "bin" / "nvcc", os.X_OK))
    return bool(shutil.which("nvidia-smi") and nvcc)


def run(args: list[str], cwd: Path, timeout: int, last: int = 60, extra: str | None = "triposg") -> tuple[int, str]:
    p = subprocess.run(command(extra) + args, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env())
    lines = [ln for ln in (p.stdout + p.stderr).splitlines()
             if not ln.lstrip().startswith(NOISE) and "onnxruntime" not in ln]
    return p.returncode, "\n".join(lines[-last:])


def preview(png: Path) -> Image | None:
    if not png.exists():
        return None
    from PIL import Image as PILImage

    im = PILImage.open(png).convert("RGB")
    if im.width > PREVIEW_WIDTH:
        im = im.resize((PREVIEW_WIDTH, round(im.height * PREVIEW_WIDTH / im.width)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return Image(data=buf.getvalue(), format="jpeg")


@mcp.tool()
def check_setup() -> str:
    """Check this machine for photo2avatar (GPU, CUDA toolkit, Blender + MPFB, Node.js, disk, RAM). Each
    failing check says how to fix it. Call first on a new machine and after a failed build."""
    try:
        code, out = run(["doctor", "--json"], Path.cwd(), 600, last=100_000, extra=None)
    except RuntimeError as e:
        return str(e)
    except subprocess.TimeoutExpired:
        return "doctor did not finish within 10 minutes (is `uv` still downloading packages?): try again."
    try:
        checks, _ = json.JSONDecoder().raw_decode(out[out.index("["):])
    except ValueError:
        return out
    lines = [f"[{c['status']}] {c['name']}: {c['detail']}" + (f"\n    fix: {c['hint']}" if c.get("hint") else "")
             for c in checks]
    return f"install: {project() or shutil.which('photo2avatar')}\n" + "\n".join(lines)


@mcp.tool()
def install(update: bool = False) -> str:
    """Clone photo2avatar into the plugin's data folder and install it with uv. With an NVIDIA GPU and the CUDA
    toolkit (nvcc) it also installs PyTorch and compiles one CUDA extension (several minutes, ~6 GB); without,
    only the Hugging Face client (build_avatar with where="hf"). Model weights (~7.5 GB) download on the
    first build. Blender, MPFB and Node.js are separate: check_setup says how to get them.
    update: pull the latest version first if already cloned."""
    clone = plugin_clone()
    if clone is None:
        return "CLAUDE_PLUGIN_DATA is not set: clone the repo yourself and set PHOTO2AVATAR_PROJECT."
    if not shutil.which("uv"):
        return ("uv is missing: install it from https://docs.astral.sh/uv/ "
                "(curl -LsSf https://astral.sh/uv/install.sh | sh).")
    log = []
    try:
        if not (clone / ".git").exists():
            clone.parent.mkdir(parents=True, exist_ok=True)
            p = subprocess.run(["git", "clone", "--depth", "1", REPO, str(clone)], capture_output=True, text=True,
                               timeout=600)
            log.append(p.stdout + p.stderr)
            if p.returncode:
                return "git clone failed:\n" + "\n".join(log)
        elif update:
            p = subprocess.run(["git", "-C", str(clone), "pull", "--ff-only"], capture_output=True, text=True,
                               timeout=600)
            log.append(p.stdout + p.stderr)
        extras = ["hf"] + (["triposg"] if has_cuda_toolchain() else [])
        flags = [a for x in extras for a in ("--extra", x)]
        p = subprocess.run(["uv", "sync", *flags], cwd=clone, capture_output=True, text=True, timeout=3600, env=env())
    except subprocess.TimeoutExpired as e:
        return f"install timed out: {e}"
    tail = "\n".join((p.stdout + p.stderr).splitlines()[-25:])
    if p.returncode:
        return f"uv sync failed (exit {p.returncode}):\n{tail}"
    note = "" if "triposg" in extras else (" No NVIDIA GPU or nvcc found, so the local `triposg` extra was skipped: "
                                          "build with where=\"hf\", or install the CUDA toolkit and run install again.")
    return f"installed in {clone} (extras: {', '.join(extras)}).{note} Next: check_setup.\n{tail}"


@mcp.tool()
def build_avatar(image_path: str, out_dir: str = "", where: str = "local", backend: str = "triposg",
                 seed: int = 42, pose: str = "auto", light: float = 1.0, head: str = "auto") -> list:
    """Turn one photo of a person into a rigged, talking avatar.glb: Mixamo skeleton with eye bones, 52 ARKit
    and 15 viseme blendshapes, ~3 MB, with its own motions. ~3 minutes on an 8 GB NVIDIA GPU.

    image_path: the photo (one person, face visible, roughly frontal).
    out_dir: output folder (default: out/<photo name> next to the photo).
    where: "local" (this GPU) or "hf": the shape is made on the model's public Hugging Face Space, which
        uploads the photo to a third party. Use "hf" only when the user has agreed to that.
    backend: "triposg"; with where="hf" also "trellis", "trellis2" (untested) or "hunyuan" (Hunyuan3D's license
        does not cover the EU, the UK or South Korea).
    pose: full bodies: "auto" keeps the photo's pose when an arm or a leg touches something, "keep" always,
        "free" makes the limbs movable even then (seams can tear).
    light: brighter colours for a photo taken in the shade, e.g. 2.
    head: "gnm" fits a head to the photo for the face's own relief (needs `photo2avatar setup-head` once, 6 GB of
        RAM, 2 more minutes), "template" does not, "auto" does when it is set up.
    Returns the log, the output paths and a preview (front, three-quarter, side, back)."""
    img = Path(image_path).expanduser().resolve()
    if not img.is_file():
        return [f"no such file: {img}"]
    out = Path(out_dir).expanduser().resolve() if out_dir else img.parent / "out" / img.stem
    args = ["build", str(img), "-o", str(out), "--where", where, "--backend", backend, "--seed", str(seed),
            "--pose", pose, "--light", str(light), "--head", head]
    try:
        code, log = run(args, img.parent, 3600, extra="triposg" if where == "local" else "hf")
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        return [f"build did not run: {e}"]
    if code != 0:
        return [f"build failed (exit {code}):\n{log}\n\nTry check_setup."]
    result: list = [f"{log}\n\navatar: {out / 'avatar.glb'}\nfolder: {out}\n"
                    "Next: preview_avatar(folder) to see and hear it talk."]
    if im := preview(out / "avatar" / "views.png"):
        result.append(im)
    return result


class _NoProc:
    """Stand-in for a viewer this server did not start (nothing to stop)."""

    def poll(self):
        return None

    def terminate(self):
        pass


def _info(url: str) -> dict | None:
    try:
        return json.loads(urllib.request.urlopen(url + "info.json", timeout=1).read())
    except (OSError, ValueError):
        return None


def _serves(url: str, out: Path) -> bool:
    """Is the viewer at `url` showing this folder?"""
    return (info := _info(url)) is not None and info.get("folder") == str(out)


def _free_port(port: int, out: Path) -> int:
    """`port` if it is free or already serves `out`, else the next free one."""
    import socket

    for p in range(port, port + 50):
        if _serves(f"http://127.0.0.1:{p}/", out):
            return p
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return port


@mcp.tool()
def preview_avatar(folder: str, port: int = 8765, open_browser: bool = True) -> list:
    """Start the local viewer for a built avatar folder (from build_avatar): photo | statue | talking
    avatar; type a sentence in English or Turkish and it speaks with lip sync. Stays up while this session
    runs. Returns the address and a still preview."""
    out = Path(folder).expanduser().resolve()
    if not (out / "avatar.glb").exists():
        return [f"{out / 'avatar.glb'} not found: run build_avatar first"]
    key = str(out)
    proc_url = _VIEWERS.get(key)
    if proc_url is None or proc_url[0].poll() is not None:
        port = _free_port(port, out)
        url = f"http://127.0.0.1:{port}/"
        if not _serves(url, out):               # else something already serves this very folder: reuse it
            logfile = out / "viewer.log"
            try:
                args = ["view", str(out), "--port", str(port)] + ([] if open_browser else ["--no-browser"])
                with open(logfile, "w") as log:
                    proc = subprocess.Popen(command() + args, stdout=subprocess.DEVNULL, stderr=log, env=env())
            except (RuntimeError, OSError) as e:
                return [str(e)]
            for _ in range(120):                # `uv run` may need a moment the first time
                if proc.poll() is not None:
                    return [f"viewer stopped: {logfile.read_text()[-800:]}"]
                if _serves(url, out):
                    break
                time.sleep(0.5)
            else:
                proc.terminate()
                return [f"viewer did not answer on {url} (log: {logfile})"]
            _VIEWERS[key] = (proc, url)
        else:
            _VIEWERS[key] = (_NoProc(), url)
        proc_url = _VIEWERS[key]
    result: list = [f"viewer: {proc_url[1]} (serves only this folder's photo, statue and avatar)"]
    if im := preview(out / "avatar" / "views.png"):
        result.append(im)
    return result


def main() -> None:
    try:
        mcp.run()
    finally:
        for proc, _ in _VIEWERS.values():
            proc.terminate()


if __name__ == "__main__":
    sys.exit(main())
