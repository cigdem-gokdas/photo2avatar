"""Shoes for full bodies: image-to-3D feet are flat flippers or sock-like stumps, so (as with the hands) the
statue's feet are cut below the ankle and a template shoe takes their place, tinted to the photo's shoes.

The shoe is MPFB's CC0 sneaker `shoes05` (MakeHuman clothes, released as CC0 in 2020 by Data Collection AB,
Joel Palmius and Jonas Hauquier) without its sock. Its .obj sits on MakeHuman's base mesh (decimetres, y up,
face towards +z, like glTF); it is moved onto the template's own feet by their bounding boxes and skinned to
Foot / ToeBase here; assemble.py moves it onto the fitted foot bones.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SHOE_ASSET = "shoes05"          # MPFB CC0 white sneaker: a neutral texture to tint
SHOES, BODY_SKIN = 5, 2         # parts.png labels
FEET_ZONE = 0.05                # the feet: this share of the person's height above their lowest pixel
MIN_SHOE_PX = 60
FEW_SHOES = 0.1                 # of the feet's pixels: fewer labelled as shoes is a wrong label
SOCK_UV = (0.74, 0.2)           # the asset's sock: faces with every u above / v below these
# the base mesh's left foot (x > 0) below 0.72 dm above its sole: bounding box in decimetres, measured on
# MakeHuman's hm08 base.obj (the mesh the asset was made on); the right foot mirrors it
BASE_FOOT_LO = np.array([1.7399, -8.1676, -0.5165])
BASE_FOOT_HI = np.array([2.7033, -7.4536, 1.9117])
FOOT_BOX_H = 0.072              # m above the template's sole: the part of the foot the box covers
DM = 0.1                        # MakeHuman units (decimetres) -> metres
DETAIL = 0.3                    # how much of the asset's own light/dark pattern stays (1 = all)


def shoe_colour(rgba: np.ndarray, parts: np.ndarray, pose: dict | None = None) -> np.ndarray | None:
    """Median sRGB colour of the shoes at the bottom of the photo's person, or None when the feet are bare
    (more skin than shoe there) or no shoes show (feet cut off, hidden under a dress). Boots and shoes in the
    trousers' colour are often labelled as clothes: where `pose` sees a foot, they count as shoes."""
    ok = rgba[..., 3] > 0.9
    rows = np.nonzero(ok.any(1))[0]
    if not len(rows):
        return None
    y0, y1 = rows.min(), rows.max()
    zone = ok.copy()
    zone[: int(y1 - FEET_ZONE * (y1 - y0))] = False
    shoe, skin = zone & (parts == SHOES), zone & (parts == BODY_SKIN)
    foot = pose and any(pose[f"{s}_foot_index"][2] > 0.5 for s in ("left", "right"))
    if foot and shoe.sum() < max(MIN_SHOE_PX, FEW_SHOES * zone.sum()):
        shoe = zone & (parts != BODY_SKIN)
    if shoe.sum() < MIN_SHOE_PX or skin.sum() > shoe.sum():
        return None
    return np.median(rgba[shoe][:, :3], 0)


def load_obj(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(positions, UVs per face corner (F, 3, 2), triangles (F, 3)) of an .obj with UVs, quads split."""
    V, VT, F, FT = [], [], [], []
    for line in Path(path).read_text().splitlines():
        s = line.split()
        if not s:
            continue
        if s[0] == "v":
            V.append([float(x) for x in s[1:4]])
        elif s[0] == "vt":
            VT.append([float(x) for x in s[1:3]])
        elif s[0] == "f":
            c = [x.split("/") for x in s[1:]]
            for k in range(1, len(c) - 1):          # fan
                tri = (c[0], c[k], c[k + 1])
                F.append([int(x[0]) - 1 for x in tri])
                FT.append([int(x[1]) - 1 if len(x) > 1 and x[1] else 0 for x in tri])
    VT = np.array(VT or [[0.0, 0.0]], float)
    return np.array(V, float), VT[np.array(FT)], np.array(F, np.int64)


def drop_sock(V: np.ndarray, uv: np.ndarray, F: np.ndarray):
    """The asset's sock (its own corner of the texture) goes: the statue's leg or trousers stay above."""
    sock = (uv[..., 0].min(1) > SOCK_UV[0]) & (uv[..., 1].max(1) < SOCK_UV[1])
    return V, uv[~sock], F[~sock]


def foot_box(V: np.ndarray, side: float, height: float) -> tuple[np.ndarray, np.ndarray]:
    """Bounding box of one foot (x sign `side`) below `height` above the mesh's sole."""
    floor = V[:, 1].min()
    f = V[(V[:, 1] < floor + height) & (V[:, 0] * side > 0)]
    return f.min(0), f.max(0)


def fit_shoe(V_dm: np.ndarray, body: np.ndarray) -> np.ndarray:
    """Shoe positions (asset decimetres on the base mesh) -> the template's space (glTF metres): each side
    scaled by foot length about the foot's box (centre in x and z, sole in y)."""
    out = np.empty_like(V_dm)
    for side in (1.0, -1.0):
        lo_b, hi_b = BASE_FOOT_LO.copy(), BASE_FOOT_HI.copy()
        if side < 0:
            lo_b[0], hi_b[0] = -hi_b[0], -lo_b[0]
        lo_t, hi_t = foot_box(body, side, FOOT_BOX_H)
        k = (hi_t[2] - lo_t[2]) / ((hi_b[2] - lo_b[2]) * DM)
        a_b = np.array([(lo_b[0] + hi_b[0]) / 2, lo_b[1], (lo_b[2] + hi_b[2]) / 2]) * DM
        a_t = np.array([(lo_t[0] + hi_t[0]) / 2, lo_t[1], (lo_t[2] + hi_t[2]) / 2])
        m = V_dm[:, 0] * side > 0
        out[m] = (V_dm[m] * DM - a_b) * k + a_t
    return out


def shoe_weights(V: np.ndarray, foot_head: dict, toe_head: dict) -> dict[str, np.ndarray]:
    """Foot / ToeBase weights by where a vertex lies along the foot (glTF; dicts keyed by side): ToeBase
    takes over across the ball of the foot."""
    W = {}
    for side, sx in (("Left", 1.0), ("Right", -1.0)):
        a, t = np.asarray(foot_head[side], float), np.asarray(toe_head[side], float)
        d = np.array([t[0] - a[0], 0.0, t[2] - a[2]])
        L = max(float(np.linalg.norm(d)), 1e-6)
        s = ((V - t) @ (d / L)) / L                    # 0 at the ball, -1 at the ankle
        e = np.clip((s + 0.12) / 0.24, 0, 1)
        toe = e * e * (3 - 2 * e)
        m = (V[:, 0] * sx > 0).astype(float)
        W[side + "ToeBase"] = toe * m
        W[side + "Foot"] = (1 - toe) * m
    return W


def shoe_texture(base_png: str | Path, out_png: str | Path, rgb: np.ndarray, size: int = 1024) -> list:
    """The asset's texture as a pattern of light and dark (its own colours dropped, contrast softened) in the
    photo's shoe colour, in linear light, made an albedo the way the statue's texture is. Returns that colour."""
    from PIL import Image

    from ..post.texture import save_png, to_albedo

    target = to_albedo(np.asarray(rgb, float)[None])[0]
    lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)  # noqa: E731
    if Path(base_png).exists():
        base = np.asarray(Image.open(base_png).convert("RGB").resize((size, size), Image.LANCZOS), np.float64) / 255
    else:
        base = np.full((size, size, 3), 0.7)
    Y = lin(base) @ [0.2126, 0.7152, 0.0722]
    ref = np.percentile(Y, 85)                       # the shoe's light upper, most of what shows
    detail = (np.maximum(Y, 1e-4) / max(ref, 1e-4)) ** DETAIL
    out = (lin(target)[None, None] * detail[..., None]).clip(0, 1)
    out = np.where(out <= 0.0031308, out * 12.92, 1.055 * out ** (1 / 2.4) - 0.055)
    save_png(out, out_png)
    return target.round(4).tolist()


def build_shoes(asset_dir: Path, body: np.ndarray, names: list, heads: np.ndarray, rgb: np.ndarray,
                work: Path) -> dict:
    """Write the shoe mesh (template space, glTF), its weights and texture; returns assemble.py's params."""
    V, uv, F = drop_sock(*load_obj(asset_dir / f"{SHOE_ASSET}.obj"))
    used = np.unique(F)
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    V, F = fit_shoe(V[used], body), remap[F]
    heads = {n: heads[names.index(n)] for n in names}
    W = shoe_weights(V, {s: heads[s + "Foot"] for s in ("Left", "Right")},
                     {s: heads[s + "ToeBase"] for s in ("Left", "Right")})
    np.savez(work / "shoes.npz", verts=V, tris=F, uv=uv, bones=np.array(list(W)), weights=np.stack(list(W.values())))
    colour = shoe_texture(asset_dir / f"{SHOE_ASSET}_diffuse.png", work / "shoes.png", rgb)
    return {"mesh": str(work / "shoes.npz"), "texture": str(work / "shoes.png"), "colour": colour}
