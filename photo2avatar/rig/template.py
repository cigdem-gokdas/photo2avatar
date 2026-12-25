"""The template head (MPFB human + our skeleton), built once with Blender and cached with its face landmarks."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import blender, paths

VERSION = "v4"
# front render used to find the template's own landmarks (glTF metres; the template face is ~0.25 m tall)
LM_SCALE, LM_CENTER_Y, LM_SIZE = 3400.0, 1.56, 1024


@dataclass
class Template:
    dir: Path
    data: dict                     # template.npz arrays
    lm_tri: np.ndarray             # (478,) body triangle per landmark, -1 when missing
    lm_bary: np.ndarray            # (478, 3)
    head_uv: np.ndarray            # (body triangles, 3, 2) UVs of the kept head, NaN elsewhere

    @property
    def blend(self) -> Path:
        return self.dir / "template.blend"

    @property
    def mpfb_data(self) -> Path:
        return Path(json.loads((self.dir / "mpfb.json").read_text())["mpfb_data"])

    def mesh(self, role: str) -> tuple[np.ndarray, np.ndarray]:
        return self.data[f"{role}/verts"].astype(float), self.data[f"{role}/tris"]

    def landmarks(self, verts: np.ndarray | None = None) -> np.ndarray:
        """(478, 3) landmark positions on the body mesh (NaN where the template render missed one)."""
        v = self.data["body/verts"].astype(float) if verts is None else verts
        t = self.data["body/tris"]
        out = np.full((len(self.lm_tri), 3), np.nan)
        ok = self.lm_tri >= 0
        out[ok] = np.einsum("ij,ijk->ik", self.lm_bary[ok], v[t[self.lm_tri[ok]]])
        return out


def template_dir() -> Path:
    return paths.cache_dir() / "template" / VERSION


def _landmarks(d: Path, data: dict) -> tuple[np.ndarray, np.ndarray]:
    import trimesh
    from PIL import Image

    from ..post.align import Projection, landmarks_3d
    from ..prep.face import detect_face

    body = trimesh.Trimesh(data["body/verts"], data["body/tris"], process=False)
    eyes = trimesh.Trimesh(data["eyes/verts"], data["eyes/tris"], process=False)
    trimesh.util.concatenate([body, eyes]).export(d / "face.glb")
    proj = Projection(LM_SCALE, LM_SIZE / 2, LM_SIZE / 2 + LM_SCALE * LM_CENTER_Y)
    blender.run("render_front.py", d / "face.glb", d / "front.png", proj.s, proj.cx, proj.cy, LM_SIZE)
    face = detect_face(Image.open(d / "front.png").convert("RGB"))
    if face is None:
        raise RuntimeError("no face found on the template render")
    pts = landmarks_3d(body, face.landmarks[:, :2], proj)
    ok = np.isfinite(pts[:, 0])
    tri = np.full(len(pts), -1)
    bary = np.zeros((len(pts), 3))
    _, dist, t = trimesh.proximity.closest_point(body, pts[ok])
    tri[ok] = t
    bary[ok] = trimesh.triangles.points_to_barycentric(body.triangles[t], pts[ok])
    return tri, bary


def ensure_template(force: bool = False) -> Template:
    d = template_dir()
    done = d / "landmarks.npz"
    if force or not done.exists():
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        blender.run("template.py", d)
        data = dict(np.load(d / "template.npz"))
        tri, bary = _landmarks(d, data)
        from .fit import regions

        reg = regions(Template(d, data, tri, bary, np.zeros(0)))
        np.savez(d / "masks.npz", keep=reg["keep"], face=reg["inside"])
        blender.run("template_uv.py", d / "masks.npz", d / "head_uv.npz", blend=d / "template.blend")
        np.savez(done, tri=tri, bary=bary)
    data = dict(np.load(d / "template.npz"))
    lm = np.load(done)
    return Template(d, data, lm["tri"], lm["bary"], np.load(d / "head_uv.npz")["uv"])
