"""Texture from one photo: project it where the surface faces the camera, fill the rest along the surface.

Visible = the front ray from the point to the camera is free, the normal faces the camera and the photo's
alpha is solid there. Everything else (back, sides, under the chin) gets a harmonic fill of the visible
colours over the mesh, so the back of the hair stays hair-coloured and the back of a shirt shirt-coloured.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

FACING = (0.15, 0.45)        # n·view: below the first no photo colour, above the second full photo colour
SOURCE_FACING = 0.35         # fill sources must face the camera more: grazing samples carry background
SOURCE_ERODE_PX = 5          # ... and sit this far inside the cut-out
EPS = 1e-3                   # ray start offset along the normal (m)
HAIR = 1                     # prep part label
CHROMA = 1.6                 # photo -> albedo colour gain, see to_albedo


def to_albedo(rgb: np.ndarray, chroma: float | None = None) -> np.ndarray:
    """Photo colours -> albedo for real-time viewers: colour away from grey is scaled in linear light, brightness
    kept. A photo's colours are already lit and tone mapped (camera curve, often a filmic look); lit again
    by a viewer's lights and tone mapper (TalkingHead: ACES) they lose most of their colour, so skin came out
    chalk-white (face saturation 0.13 in the photo, 0.025 on screen; TalkingHead's own avatars keep 0.09)."""
    k = CHROMA if chroma is None else chroma
    a = np.asarray(rgb, np.float64).clip(0, 1)
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    L = (lin @ [0.2126, 0.7152, 0.0722])[..., None]
    lin = (L + (lin - L) * k).clip(0, 1)
    out = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return out.clip(0, 1).astype(np.asarray(rgb).dtype if np.asarray(rgb).dtype.kind == "f" else np.float64)


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def bilinear(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Sample (H, W, C) at float pixel positions (pixel centres at integer + 0.5)."""
    H, W = img.shape[:2]
    x = np.clip(uv[:, 0] - 0.5, 0, W - 1.001)
    y = np.clip(uv[:, 1] - 0.5, 0, H - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


class PhotoSource:
    """Colours from the original photo (prep/source.jpg) for pixel positions in person.png's frame."""

    def __init__(self, prep_dir):
        import json
        from pathlib import Path

        prep_dir = Path(prep_dir)
        meta = json.loads((prep_dir / "face.json").read_text())
        self.img = np.asarray(Image.open(prep_dir / "source.jpg").convert("RGB"), np.float32) / 255
        self.Minv = np.linalg.inv(np.array(meta["transform"], float))
        self.scale = float(meta.get("source_scale", 1.0))

    def px(self, uv: np.ndarray) -> np.ndarray:
        """person.png pixels -> source.jpg pixels."""
        uv = np.asarray(uv, float)
        return (uv @ self.Minv[:2, :2].T + self.Minv[:2, 2]) * self.scale

    def sample(self, uv: np.ndarray) -> np.ndarray:
        return bilinear(self.img, self.px(uv))

    @classmethod
    def load(cls, prep_dir):
        from pathlib import Path

        return cls(prep_dir) if (Path(prep_dir) / "source.jpg").exists() else None


def mask_hands(rgba: np.ndarray, pose: dict) -> np.ndarray:
    """Copy of rgba with the hands' discs made transparent: in a full-body photo a hand often lies on a hip or
    the clothes, and the rig replaces the generated hands anyway, so the surface under them is better filled
    from the clothes around than painted with the hand."""
    out = rgba.copy()
    H, W = rgba.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    for side in ("left", "right"):
        w, i = pose.get(f"{side}_wrist"), pose.get(f"{side}_index")
        if not w or not i or min(w[2], i[2]) < 0.3:
            continue
        w, i = np.array(w[:2]), np.array(i[:2])
        c = i                                   # the index knuckle: the disc reaches wrist and fingertips
        r = max(1.6 * float(np.linalg.norm(i - w)), 6.0)
        out[..., 3][(xx - c[0]) ** 2 + (yy - c[1]) ** 2 < r * r] = 0
    return out


def photo_weight(mesh: trimesh.Trimesh, P: np.ndarray, N: np.ndarray, rgba: np.ndarray,
                 proj) -> tuple[np.ndarray, np.ndarray]:
    """(weight in [0, 1], photo colour) for surface points P with normals N."""
    w = smoothstep(*FACING, N[:, 2])
    cand = np.nonzero(w > 0)[0]
    blocked = np.zeros(len(P), bool)
    if len(cand):
        o = P[cand] + N[cand] * EPS
        blocked[cand] = mesh.ray.intersects_any(o, np.tile([0.0, 0.0, 1.0], (len(cand), 1)))
    uv = proj.px(P)
    s = bilinear(rgba, uv)
    w = w * ~blocked * smoothstep(0.85, 0.98, s[:, 3])
    return w, s[:, :3]


def harmonic_fill(mesh: trimesh.Trimesh, colors: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Solve L x = 0 on unknown vertices with known ones fixed (uniform Laplacian)."""
    n = len(mesh.vertices)
    e = mesh.edges_unique
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    u, k = np.nonzero(~known)[0], np.nonzero(known)[0]
    out = colors.copy()
    if len(u) and len(k):
        Luu = L[u][:, u].tocsc() + sp.identity(len(u)) * 1e-9
        rhs = -(L[u][:, k] @ colors[k])
        out[u] = np.column_stack([spsolve(Luu, rhs[:, c]) for c in range(colors.shape[1])])
    return out.clip(0, 1)


def welded(m: trimesh.Trimesh, tol: float = 1e-6) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Mesh with coincident vertices merged, and the old -> new vertex index."""
    key = np.round(np.asarray(m.vertices) / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    return trimesh.Trimesh(np.asarray(m.vertices)[first], inv[m.faces], process=False), inv


def make_texture(low: trimesh.Trimesh, dense: trimesh.Trimesh, texpos: np.ndarray, texnrm: np.ndarray,
                 rgba: np.ndarray, proj, parts: np.ndarray | None = None,
                 hair_above_y: float | None = None) -> tuple[np.ndarray, dict]:
    """low: decimated mesh with UVs; occlusion is tested against it too, because the baked texel positions lie
    on it (testing them against the dense mesh blocked concave spots such as eye sockets, where the decimated
    surface sits a few millimetres behind the dense one). `dense` is unused and kept for API stability.

    rgba: person.png as float (H, W, 4) in [0, 1]; proj: anything with px(points) -> pixels (Projection,
    FaceWarp); parts: prep's part labels in the same frame.
    Hidden surface above `hair_above_y` (the brows) is filled from hair only, so the top and back of the
    head do not turn into a blend of hair and forehead. Returns (tex, tex, 3) float and stats.
    """
    # 1. vertex colours, photo where visible, harmonic fill elsewhere. UV seams split vertices, so this runs
    #    on a copy welded by position: otherwise every UV island would be filled on its own
    weld, _ = welded(low)
    occ = weld
    src = rgba.copy()
    src[..., 3] = ndimage.minimum_filter(rgba[..., 3], size=2 * SOURCE_ERODE_PX + 1)
    vn = weld.vertex_normals
    vw, vc = photo_weight(occ, weld.vertices, vn, src, proj)
    known = (vw > 0.5) & (vn[:, 2] > SOURCE_FACING)
    seed = np.where(known[:, None], vc, 0.0)
    vcol = harmonic_fill(weld, seed, known)
    hair_n = 0
    if parts is not None and hair_above_y is not None:
        uv = np.round(proj.px(weld.vertices)).astype(int)
        H_, W_ = parts.shape
        lab = parts[uv[:, 1].clip(0, H_ - 1), uv[:, 0].clip(0, W_ - 1)]
        hair_src = known & (lab == HAIR)
        hair_n = int(hair_src.sum())
        if hair_n > 50:
            target = ~known & (weld.vertices[:, 1] > hair_above_y)
            vcol[target] = harmonic_fill(weld, np.where(hair_src[:, None], vc, 0.0), hair_src)[target]
    # 2. per texel: photo where visible, blended into the interpolated fill
    H, W = texpos.shape[:2]
    ok = np.isfinite(texpos[..., 0])
    P, N = texpos[ok].astype(float), texnrm[ok].astype(float)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    tw, tc = photo_weight(occ, P, N, rgba, proj)
    d, j = cKDTree(weld.vertices).query(P, k=4)
    wi = 1 / (d + 1e-5)
    fill = (vcol[j] * wi[..., None]).sum(1) / wi.sum(1, keepdims=True)
    col = tw[:, None] * tc + (1 - tw[:, None]) * fill
    tex = np.zeros((H, W, 3))
    tex[ok] = col
    # 3. bleed into unused texels so mip-maps and seams do not pick up black
    if (~ok).any():
        _, (iy, ix) = ndimage.distance_transform_edt(~ok, return_indices=True)
        tex = tex[iy, ix]
    stats = {"visible_vertices": float(known.mean()), "photo_texels": float((tw > 0.5).mean()),
             "hair_sources": hair_n}
    return to_albedo(tex.clip(0, 1)), stats


def save_png(tex: np.ndarray, path) -> None:
    Image.fromarray((tex * 255 + 0.5).astype(np.uint8)).save(path)
