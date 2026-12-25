"""`photo2avatar doctor`: check that this machine can run the pipeline, and say what to fix."""

from __future__ import annotations

import glob
import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from . import paths
from .backends import BACKENDS, DEFAULT_BACKEND

OK, WARN, FAIL = "ok", "warn", "fail"

MIN_BLENDER = (4, 2)
MIN_NODE = 20
MPFB_PACKS = ("makehuman_system_assets", "faceunits01", "visemes02")
MPFB_PACK_URLS = {
    "makehuman_system_assets": "https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html",
    "faceunits01": "https://static.makehumancommunity.org/assets/assetpacks/faceunits01.html",
    "visemes02": "https://static.makehumancommunity.org/assets/assetpacks/visemes02.html",
}
DISK_FAIL_GB, DISK_WARN_GB = 15, 60
RAM_WARN_GB = 12


@dataclass
class Check:
    name: str
    status: str
    detail: str
    hint: str = ""


Runner = Callable[[Sequence[str]], "str | None"]


def run(cmd: Sequence[str], timeout: float = 60) -> str | None:
    """stdout of a command, or None if it is missing, fails or hangs."""
    try:
        p = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout if p.returncode == 0 else None


def is_wsl() -> bool:
    return "microsoft" in platform.uname().release.lower()


# ---------------------------------------------------------------- parsers


def parse_nvidia_smi(out: str) -> list[tuple[str, int, str]]:
    """Lines of `name, memory.total (MiB), driver_version` -> [(name, MiB, driver)]."""
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            gpus.append((parts[0], int(float(parts[1])), parts[2]))
        except ValueError:
            continue
    return gpus


def parse_version(text: str, prefix: str = "") -> tuple[int, ...] | None:
    m = re.search(re.escape(prefix) + r"v?(\d+)\.(\d+)(?:\.(\d+))?", text)
    return tuple(int(g) for g in m.groups() if g is not None) if m else None


def vram_gb(mib: int) -> int:
    """Marketed size: an "8 GB" card reports ~8188 MiB."""
    return round(mib / 1024)


# ---------------------------------------------------------------- checks


def check_python() -> Check:
    v = sys.version_info
    ok = v >= (3, 10)
    hint = "" if ok else "Python 3.10 or newer is required."
    return Check("Python", OK if ok else FAIL, platform.python_version(), hint)


def check_gpu(runner: Runner = run) -> tuple[Check, int | None]:
    out = runner(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    gpus = parse_nvidia_smi(out) if out else []
    if not gpus:
        hint = ("Local generation needs an NVIDIA GPU. "
                "Without one, generation has to run remotely (Hugging Face or Colab).")
        if is_wsl():
            hint += " On WSL, install the NVIDIA driver on the Windows side; nvidia-smi then works inside WSL."
        return Check("NVIDIA GPU", WARN, "not found (nvidia-smi missing or failing)", hint), None
    name, mib, driver = max(gpus, key=lambda g: g[1])
    extra = f" (+{len(gpus) - 1} more)" if len(gpus) > 1 else ""
    return Check("NVIDIA GPU", OK, f"{name}, {vram_gb(mib)} GB VRAM, driver {driver}{extra}"), mib


def check_backends(vram_mib: int | None) -> Check:
    if vram_mib is None:
        return Check("Local backends", WARN, "none (no GPU)",
                     "Generate the shape remotely with `--where hf`, or use notebooks/colab.ipynb.")
    have = vram_gb(vram_mib)
    parts = []
    remote = [b.name for b in BACKENDS.values() if not b.local]
    for b in (b for b in BACKENDS.values() if b.local):
        if have >= b.vram_gb:
            tex = "" if b.texture_vram_gb is None or have >= b.texture_vram_gb else \
                f", texturing needs {b.texture_vram_gb} GB"
            parts.append(f"{b.name} yes{tex}")
        else:
            parts.append(f"{b.name} no (needs {b.vram_gb} GB)")
    default_ok = have >= BACKENDS[DEFAULT_BACKEND].vram_gb
    if remote:
        parts.append(f"{', '.join(remote)} via `--where hf`")
    hint = "" if default_ok else f"The default backend ({DEFAULT_BACKEND}) needs about " \
        f"{BACKENDS[DEFAULT_BACKEND].vram_gb} GB of VRAM; use `--where hf` or notebooks/colab.ipynb instead."
    return Check("Local backends", OK if default_ok else WARN, "; ".join(parts), hint)


def find_nvcc() -> str | None:
    cands = []
    if home := os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"):
        cands.append(os.path.join(home, "bin", "nvcc"))
    if p := shutil.which("nvcc"):
        cands.append(p)
    cands += sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True)
    return next((c for c in cands if os.access(c, os.X_OK)), None)


def check_cuda_toolkit(runner: Runner = run) -> Check:
    nvcc = find_nvcc()
    out = runner([nvcc, "--version"]) if nvcc else None
    if not out:
        return Check("CUDA toolkit", WARN, "nvcc not found",
                     "Some backends compile CUDA extensions on install. Install the CUDA toolkit "
                     "(on WSL use NVIDIA's wsl-ubuntu repository, which does not touch the driver) and set CUDA_HOME.")
    v = parse_version(out, "release ")
    ver = ".".join(map(str, v)) if v else "?"
    on_path = shutil.which("nvcc") is not None
    return Check("CUDA toolkit", OK, f"{ver} ({nvcc})",
                 "" if on_path else "nvcc is not on PATH; set CUDA_HOME and add $CUDA_HOME/bin to PATH.")


def check_torch() -> Check:
    if importlib.util.find_spec("torch") is None:
        return Check("PyTorch", WARN, "not installed in this environment",
                     "Needed for local generation; it is installed together with a backend.")
    try:
        import torch
    except Exception as e:  # broken installs raise all sorts of things
        return Check("PyTorch", FAIL, f"import failed: {e}")
    if not torch.cuda.is_available():
        return Check("PyTorch", WARN, f"{torch.__version__}, CUDA not available",
                     "Install a CUDA build of PyTorch that matches your driver.")
    return Check("PyTorch", OK, f"{torch.__version__}, CUDA {torch.version.cuda}")


def check_triposg() -> Check:
    missing = [m for m in ("torch", "transformers", "diso", "trimesh") if importlib.util.find_spec(m) is None]
    if missing:
        return Check("TripoSG", WARN, f"packages missing: {', '.join(missing)}",
                     "Install the backend: `uv sync --extra triposg` in a clone (needs the CUDA toolkit to "
                     "compile diso).")
    from .backends import triposg

    mark = triposg.weights_dir() / ".complete"
    cached = mark.exists() and mark.read_text().strip() == triposg.WEIGHTS_REVISION
    return Check("TripoSG", OK, "installed, " + ("weights cached" if cached else "weights will download on first "
                                                 "run (~7.5 GB)"))


def check_head(free: float | None = None) -> Check:
    from .prep import head

    if not head.installed():
        return Check("GNM head (optional)", OK, "not set up; `photo2avatar setup-head` gives faces their own relief")
    ram = total_ram_gb() if free is None else free
    if ram is not None and ram < head.NEED_GB:
        return Check("GNM head (optional)", WARN, f"set up, but the fit needs {head.NEED_GB:.0f} GB of RAM",
                     "Without it the template head's relief is used.")
    return Check("GNM head (optional)", OK, "set up")


def check_onnx_gpu() -> Check:
    if importlib.util.find_spec("onnxruntime") is None:
        return Check("ONNX Runtime", FAIL, "not installed", "Reinstall photo2avatar.")
    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass
    if "CUDAExecutionProvider" in ort.get_available_providers():
        return Check("ONNX Runtime", OK, f"{ort.__version__}, CUDA")
    return Check("ONNX Runtime", WARN, f"{ort.__version__}, CPU only",
                 "Background removal runs on the CPU: slow, and it needs about 8 GB of RAM.")


def check_gles() -> Check:
    """MediaPipe's native library links libGLESv2 even when it runs on the CPU."""
    if not sys.platform.startswith("linux"):
        return Check("GLES library", OK, "not needed on this OS")
    import ctypes

    try:
        ctypes.CDLL("libGLESv2.so.2")
    except OSError:
        return Check("GLES library", FAIL, "libGLESv2.so.2 missing (MediaPipe needs it)",
                     "Debian/Ubuntu: sudo apt-get install libgles2 libegl1")
    return Check("GLES library", OK, "libGLESv2.so.2")


def find_blender() -> str | None:
    """PHOTO2AVATAR_BLENDER, then PATH, then the usual install folders."""
    if env := os.environ.get("PHOTO2AVATAR_BLENDER"):
        return env
    if p := shutil.which("blender"):
        return p
    cands = glob.glob(os.path.expanduser("~/opt/blender-*/blender")) + glob.glob("/opt/blender*/blender")
    cands += glob.glob("/Applications/Blender.app/Contents/MacOS/Blender")
    cands += glob.glob(r"C:\Program Files\Blender Foundation\Blender */blender.exe")
    return max(cands, key=lambda c: parse_version(c) or ()) if cands else None


def check_blender(runner: Runner = run) -> tuple[Check, tuple[int, ...] | None]:
    exe = find_blender()
    if not exe:
        return Check("Blender", FAIL, "not found",
                     f"Install Blender {MIN_BLENDER[0]}.{MIN_BLENDER[1]}+ from blender.org "
                     "and put it on PATH, or set PHOTO2AVATAR_BLENDER."), None
    out = runner([exe, "-b", "--factory-startup", "--version"])
    v = parse_version(out or "", "Blender ")
    if v is None:
        return Check("Blender", FAIL, f"{exe} does not run in background mode",
                     "On Linux, missing system libraries are the usual cause: run `ldd` on it and install "
                     "what is 'not found' (e.g. libsm6 libice6 libxi6 libxkbcommon0 libgl1)."), None
    ok = v[:2] >= MIN_BLENDER
    return Check("Blender", OK if ok else FAIL, f"{'.'.join(map(str, v))} ({exe})",
                 "" if ok else f"Blender {MIN_BLENDER[0]}.{MIN_BLENDER[1]} or newer is required."), v


def check_mpfb(blender_version: tuple[int, ...] | None) -> Check:
    install = ("Install it with `blender -b --online-mode --command extension install --enable mpfb`, "
               "then unzip these CC0 asset packs into MPFB's user data folder: ")
    if blender_version is None:
        return Check("MPFB + assets", FAIL, "cannot check without Blender")
    ext = paths.blender_user_dir(blender_version[:2]) / "extensions"
    addon = [Path(p).parent for p in glob.glob(str(ext / "*" / "mpfb" / "__init__.py"))]
    if not addon:
        return Check("MPFB + assets", FAIL, f"MPFB extension not installed ({ext})",
                     install + ", ".join(MPFB_PACK_URLS.values()))
    repo = addon[0].parent.name
    data = ext / ".user" / repo / "mpfb" / "data"
    missing = [p for p in MPFB_PACKS if not (data / "packs" / f"{p}.json").exists()]
    if missing:
        return Check("MPFB + assets", FAIL, f"asset packs missing: {', '.join(missing)}",
                     f"Unzip them into {data}: " + ", ".join(MPFB_PACK_URLS[p] for p in missing))
    return Check("MPFB + assets", OK, f"extension + {', '.join(MPFB_PACKS)}")


def find_node() -> str | None:
    """A usable Node.js: inside WSL the Windows install on /mnt is skipped."""
    exe = shutil.which("node")
    return None if exe and is_wsl() and exe.startswith("/mnt/") else exe


def check_node(runner: Runner = run) -> Check:
    exe = shutil.which("node")
    hint = f"Install Node.js {MIN_NODE}+ (needed to optimise the GLB with gltf-transform)."
    if not exe:
        return Check("Node.js", WARN, "not found", hint)
    if is_wsl() and exe.startswith("/mnt/"):
        return Check("Node.js", WARN, f"{exe} is the Windows install",
                     "Inside WSL, install a Linux Node.js and put it before /mnt/c on PATH.")
    v = parse_version(runner([exe, "--version"]) or "")
    if v is None or v[0] < MIN_NODE:
        return Check("Node.js", WARN, f"{'.'.join(map(str, v)) if v else '?'} ({exe})", hint)
    return Check("Node.js", OK, f"{'.'.join(map(str, v))} ({exe})")


def check_ffmpeg(runner: Runner = run) -> Check:
    exe = shutil.which("ffmpeg")
    out = runner([exe, "-version"]) if exe else None
    if not out:
        return Check("ffmpeg", WARN, "not found", "Needed for preview videos and speech audio.")
    return Check("ffmpeg", OK, out.splitlines()[0].split(" Copyright")[0])


def free_gb(path: Path) -> float:
    return shutil.disk_usage(paths.existing_parent(path)).free / 1e9


def check_disk(cache: Path | None = None, wsl: bool | None = None) -> Check:
    cache = cache or paths.cache_dir()
    wsl = is_wsl() if wsl is None else wsl
    free = free_gb(cache)
    detail = f"{free:.0f} GB free at {paths.existing_parent(cache)}"
    # WSL's virtual disk reports its maximum size; the real limit is the Windows drive holding it
    if wsl and os.path.isdir("/mnt/c"):
        host = free_gb(Path("/mnt/c"))
        if host < free:
            free = host
            detail += f"; Windows drive C: (usually holds the WSL disk) has {host:.0f} GB"
    hint = f"Model weights need {DISK_WARN_GB}-80 GB. Set PHOTO2AVATAR_HOME to a bigger drive if needed."
    if free < DISK_FAIL_GB:
        return Check("Disk", FAIL, detail, hint)
    return Check("Disk", WARN if free < DISK_WARN_GB else OK, detail, hint if free < DISK_WARN_GB else "")


def total_ram_gb() -> float | None:
    try:
        with open("/proc/meminfo") as f:
            kb = int(next(line for line in f if line.startswith("MemTotal")).split()[1])
        return kb / 1024 / 1024
    except (OSError, StopIteration, ValueError):
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (ValueError, OSError, AttributeError):
        return None


def check_ram(ram: float | None = None, wsl: bool | None = None) -> Check:
    ram = total_ram_gb() if ram is None else ram
    wsl = is_wsl() if wsl is None else wsl
    if ram is None:
        return Check("RAM", WARN, "unknown")
    if ram >= RAM_WARN_GB:
        return Check("RAM", OK, f"{ram:.1f} GB")
    hint = "Loading models and baking textures can run out of memory."
    if wsl:
        hint += " WSL gets half of Windows' RAM by default: raise it with `memory=12GB` under [wsl2] " \
                "in %UserProfile%\\.wslconfig, then run `wsl --shutdown`."
    return Check("RAM", WARN, f"{ram:.1f} GB", hint)


def run_checks(runner: Runner = run) -> list[Check]:
    gpu, vram = check_gpu(runner)
    blender, bver = check_blender(runner)
    return [
        check_python(), gpu, check_backends(vram), check_cuda_toolkit(runner), check_torch(), check_triposg(),
        check_head(), check_onnx_gpu(),
        check_gles(),
        blender, check_mpfb(bver), check_node(runner), check_ffmpeg(runner), check_disk(), check_ram(),
    ]


# ---------------------------------------------------------------- output

_TAG = {OK: ("OK", "32"), WARN: ("WARN", "33"), FAIL: ("FAIL", "31")}


def render(checks: list[Check], color: bool = False) -> str:
    def tag(status: str) -> str:
        text, code = _TAG[status]
        text = f"{text:<4}"
        return f"\033[{code}m{text}\033[0m" if color else text
    w = max(len(c.name) for c in checks)
    lines = ["photo2avatar doctor", ""]
    for c in checks:
        lines.append(f"  {tag(c.status)}  {c.name:<{w}}  {c.detail}")
        if c.hint and c.status != OK:
            lines.append(f"  {'':4}  {'':<{w}}  -> {c.hint}")
    n = {s: sum(c.status == s for c in checks) for s in _TAG}
    lines += ["", f"{n[OK]} ok, {n[WARN]} warning(s), {n[FAIL]} problem(s)"]
    return "\n".join(lines)
