"""Where things live: the model cache and Blender's per-user folders."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def cache_dir() -> Path:
    """Model weights and other downloads. Override with PHOTO2AVATAR_HOME."""
    if env := os.environ.get("PHOTO2AVATAR_HOME"):
        return Path(env).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "photo2avatar"


def blender_user_dir(version: tuple[int, int]) -> Path:
    """Blender's per-user resource folder for a major.minor version (holds extensions/)."""
    if env := os.environ.get("BLENDER_USER_RESOURCES"):
        return Path(env).expanduser()
    ver = f"{version[0]}.{version[1]}"
    if sys.platform == "win32":
        return Path(os.environ["APPDATA"]) / "Blender Foundation" / "Blender" / ver
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Blender" / ver
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "blender" / ver


def existing_parent(path: Path) -> Path:
    """The path itself or its nearest parent that exists (for disk-space checks before first run)."""
    path = path.absolute()
    while not path.exists() and path != path.parent:
        path = path.parent
    return path
