"""Texture from one photo: project it where the surface faces the camera, fill the rest along the surface.

Visible = the front ray from the point to the camera is free, the normal faces the camera and the photo's
alpha is solid there. Everything else (back, sides, under the chin) is filled by material: hair, skin and
garments as the photo shows them at the person's outline at the same height (post/hidden.py).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import scipy.sparse as sp
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from . import hidden
from .beard import bristles, grown
from .cloth import Cloth
from .split import covered_arms
from .wisps import hanging

FACING = (0.2, 0.5)        # n·view: below the first no photo colour, above the second full photo colour
SOURCE_FACING = 0.35         # fill sources must face the camera more: grazing samples carry background
SOURCE_ERODE_PX = 5          # ... and sit this far inside the cut-out
EPS = 1e-3                   # ray start offset along the normal (m)
HAIR = 1                     # prep part label
BORDER_SHARPNESS = 6         # how crisply one material passes into the next within a triangle
HAND_FADE = 0.02             # of the height: the photo fades out this far from a hand that was in front of the body
CHROMA = 1.6                 # photo -> albedo colour gain, see to_albedo
EXPOSURE = 0.5               # photo -> albedo brightness, in linear light (see to_albedo)


def to_albedo(rgb: np.ndarray, chroma: float | np.ndarray | None = None) -> np.ndarray:
    """Photo colours -> albedo for real-time viewers: colour away from grey is scaled in linear light, brightness
    kept. A photo's colours are already lit and tone mapped (camera curve, often a filmic look); lit again
    by a viewer's lights and tone mapper (often ACES) they lose most of their colour, so skin came out
    chalk-white (face saturation 0.13 in the photo, 0.025 on screen)."""
    k = CHROMA if chroma is None else chroma
    a = np.asarray(rgb, np.float64).clip(0, 1)
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    lin = lin * EXPOSURE
    L = (lin @ [0.2126, 0.7152, 0.0722])[..., None]
    lin = (L + (lin - L) * k).clip(0, 1)
    out = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return out.clip(0, 1).astype(np.asarray(rgb).dtype if np.asarray(rgb).dtype.kind == "f" else np.float64)


SKIN_CHROMA_FADE = (0.18, 0.34)   # saturation of the photo's skin from which the colour gain fades out
SKIN_SATURATION = 0.38            # skin more saturated than this is a shadow's glow (the leg just under a hem)


def skin_chroma(rgb: np.ndarray) -> np.ndarray:
    """Colour gain (see to_albedo) for skin: the full gain is for pale skin, which a viewer's lights wash out;
    skin that is already deep in colour in the photo (tanned legs, dark skin) turned orange with it."""
    a = np.asarray(rgb, float)
    mx = a.max(-1)
    sat = (mx - a.min(-1)) / np.maximum(mx, 1e-3)
    gain = 1 + (CHROMA - 1) * (1 - smoothstep(*SKIN_CHROMA_FADE, sat))
    return gain * np.minimum(1, SKIN_SATURATION / np.maximum(sat, 1e-3))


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
        self.gain = None                              # the same evening-out of the light as person.png gets
        if (prep_dir / "person.png").exists() and (prep_dir / "parts.png").exists():
            from .light import face_gain

            self.gain = face_gain(np.asarray(Image.open(prep_dir / "person.png").convert("RGBA"), np.float32) / 255,
                                  np.asarray(Image.open(prep_dir / "parts.png")), np.array(meta["landmarks"], float))

    def px(self, uv: np.ndarray) -> np.ndarray:
        """person.png pixels -> source.jpg pixels."""
        uv = np.asarray(uv, float)
        return (uv @ self.Minv[:2, :2].T + self.Minv[:2, 2]) * self.scale

    def sample(self, uv: np.ndarray) -> np.ndarray:
        rgb = bilinear(self.img, self.px(uv))
        if self.gain is None:
            return rgb
        from .light import relit

        return relit(rgb, bilinear(self.gain, np.asarray(uv, float)))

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
        n = max(float(np.linalg.norm(i - w)), 4.0)
        a, b = w - 0.3 * (i - w), w + 2.4 * (i - w)   # MediaPipe's "index" point sits near the knuckles:
        r = 1.1 * n                                   # the capsule reaches past the fingertips, and its
        ab = b - a                                    # width covers the hand's shadow on the clothes
        t = (((xx - a[0]) * ab[0] + (yy - a[1]) * ab[1]) / max(float(ab @ ab), 1e-9)).clip(0, 1)
        out[..., 3][np.hypot(xx - (a[0] + t * ab[0]), yy - (a[1] + t * ab[1])) < r] = 0
    return out


SHALLOW_M = 0.006            # an occluder closer than this in front of a point does not hide it ...
SHALLOW_FACING = 0.6         # ... where the point faces the camera (hair behind a shoulder does not)
TOUCHING_M = 0.003           # ... and one closer than this hides nothing, whichever way the point faces: two
                             # layers of cloth this close pass through each other in the decimated mesh


def photo_weight(mesh: trimesh.Trimesh, P: np.ndarray, N: np.ndarray, rgba: np.ndarray,
                 proj) -> tuple[np.ndarray, np.ndarray]:
    """(weight in [0, 1], photo colour) for surface points P with normals N."""
    # a point facing away has a surface in front of it, unless a thin layer's inside pokes out through its
    # outside: then the camera sees it, and it takes the photo like the outside does
    w = smoothstep(*FACING, np.abs(N[:, 2]))
    cand = np.nonzero(w > 0)[0]
    blocked = np.zeros(len(P), bool)
    if len(cand):
        o = P[cand] + N[cand] * EPS
        o[:, 2] = np.maximum(o[:, 2], P[cand, 2])
        loc, ray, tri = mesh.ray.intersects_location(o, np.tile([0.0, 0.0, 1.0], (len(cand), 1)),
                                                     multiple_hits=True)
        # a surface only millimetres behind the one the camera sees (legs inside a skirt, poking through it
        # in places) shows the same pixel: it takes the photo's colour too, or it paints streaks through the
        # front one. Every surface in front must be that close, and the frontmost must face the camera (one
        # facing away is the back of a body the point is behind); hair behind a shoulder, facing sideways,
        # stays hidden.
        dz = loc[:, 2] - o[ray, 2]
        n = len(cand)
        deepest = np.full(n, -np.inf)
        np.maximum.at(deepest, ray, dz)
        front_tri = np.full(n, -1)
        order = np.argsort(dz)
        front_tri[ray[order]] = tri[order]                 # the last write per ray is its frontmost hit
        hit = deepest > -np.inf
        shallow = (hit & (deepest < SHALLOW_M) & (N[cand, 2] >= SHALLOW_FACING)
                   & (mesh.face_normals[front_tri.clip(0), 2] >= SHALLOW_FACING))
        touching = deepest < TOUCHING_M
        blocked[cand] = hit & ~shallow & ~touching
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


HAIR_CHROMA = 1.15           # hair keeps close to the photo's hue: the skin's gain turned ash brown to ginger


SEEN_BLUR = 0.008            # share of the body's height the photo is blurred by to tell a garment by its colour
SEEN_MATCH = 9.0             # colour distance (post/hidden.py) up to which a seen point is one of the materials
AWAY = -0.2                  # n·view under which a hidden point goes by the photo's outline in its row
EAR_DEPTH = 0.035            # m: ears reach this far behind the face oval's ends
EAR_STICKS_OUT = 0.012       # m from the outline inwards that is ear and not the skull behind it
HAIR_HANGS = 0.05            # share of the body's height hair may reach below the last row that shows it, where ...
HAIR_STEP = 0.25             # ... the person gets narrower by this share (a bob's end, not a jaw)
NECK_DROP = 0.05             # m below the nape's hairline that is neck, when the photo's outline is bare there


def bare_outline(solid: np.ndarray, parts: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel position: on the person, with no hair on that side of the row (the half of its stretch), and the
    distance to the person's outline there in pixels."""
    H, W = solid.shape
    hair, edge = np.zeros((H, W), bool), np.zeros((H, W))
    drop = HAIR_HANGS * np.ptp(np.nonzero(solid.any(1))[0])
    for t in hidden.tracks(solid)[0]:
        last, width = -H, 0                           # the last row with hair at both ends, and its width
        for i, (a, b) in enumerate(zip(t.a, t.b, strict=True)):
            y, c, m = t.y0 + i, (a + b) // 2, max(3, (b - a) // 10)
            left, right = (parts[y, a:a + m] == HAIR).any(), (parts[y, b - m:b] == HAIR).any()
            if left and right:
                last, width = y, b - a
            # a bob hangs lower on the statue than the photo's outline shows, where that steps in to the neck
            hangs = y - last < drop and b - a < (1 - HAIR_STEP) * width
            hair[y, max(a - 8, 0):c], hair[y, c:b + 8] = left or hangs, right or hangs
            edge[y, max(a - 8, 0):c], edge[y, c:b + 8] = a, b
    iy, ix = np.round(uv[:, 1]).astype(int).clip(0, H - 1), np.round(uv[:, 0]).astype(int).clip(0, W - 1)
    return ~hair[iy, ix] & solid[iy, ix], np.abs(edge[iy, ix] - uv[:, 0])


def on_neck(V: np.ndarray, nape_y: float, cx: float, ear_z: float, half_w: float) -> np.ndarray:
    """The neck's own surface just under the hairline: near its axis, so a ponytail hanging behind it is not."""
    r = np.hypot(V[:, 0] - cx, V[:, 2] - (ear_z - 0.3 * half_w))
    band = (V[:, 1] < nape_y - 0.4 * NECK_DROP) & (V[:, 1] > nape_y - 1.4 * NECK_DROP)
    return band & (r < 0.8 * half_w)


HIGHLIGHT = 0.6              # how far the photo's broad highlights on hair are taken back to its usual brightness


def calm_hair(rgba: np.ndarray, hair: np.ndarray) -> np.ndarray:
    """Copy of the photo with the broad highlights on the hair (a rim light, the shine of a lit crown) taken
    down: baked into the texture they would turn with the head. Single strands keep their contrast."""
    if hair.sum() < 300:
        return rgba
    lum = rgba[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    size = max(np.sqrt(hair.sum()) * 0.05, 1.5)
    broad = ndimage.gaussian_filter(np.where(hair, lum, 0.0), size) / np.maximum(
        ndimage.gaussian_filter(hair.astype(np.float32), size), 1e-3)
    usual = float(np.median(lum[hair]))
    gain = np.where(hair, (usual / np.maximum(broad, usual)) ** HIGHLIGHT, 1.0)
    out = rgba.copy()
    out[..., :3] *= gain[..., None].astype(rgba.dtype)
    return out


FACE_RIM = 0.14              # share of the face's width inside its outline where the photo gives way to the fill
PULL = 0.03                  # how fast the face's edge colours pass into its usual tone away from it
CHEEK_FACING = (0.35, 0.65)  # n·view there, in place of FACING


def face_rim(parts: np.ndarray) -> np.ndarray:
    """Per pixel, 0 at the face's outline and outside it, 1 from FACE_RIM of its width inwards."""
    on = ndimage.binary_fill_holes(parts == hidden.SKIN_PARTS[-1])
    if on.sum() < 200:
        return np.ones(parts.shape, np.float32)
    width = np.ptp(np.nonzero(on.any(0))[0]) + 1
    return (ndimage.distance_transform_edt(on) / (FACE_RIM * width)).clip(0, 1).astype(np.float32)


def round_the_head(weld: trimesh.Trimesh, vn: np.ndarray, vc: np.ndarray, known: np.ndarray, skin: np.ndarray,
                   rim: np.ndarray, back_of_head: tuple) -> tuple[np.ndarray, np.ndarray]:
    """(vertices, their colours): skin of the head and neck the photo does not show from in front, coloured by the
    face's own colours run on round it. One flat skin tone there made the face look like a mask put on."""
    mouth_y, ear_z, cx, half_w = back_of_head
    V = np.asarray(weld.vertices)
    head = skin & (V[:, 1] > mouth_y - 0.16) & (np.hypot(V[:, 0] - cx, V[:, 2] - ear_z) < 1.9 * half_w)
    face = V[:, 1] > mouth_y - 0.03
    seen = head & known & (vn[:, 2] > np.where(face, CHEEK_FACING[1], 0.5)) & ((rim > 0.9) | ~face)
    todo = head & ~seen
    lum = vc @ np.array([0.2126, 0.7152, 0.0722])
    if (seen & face).sum() > 50:                      # not from pixels mixed with the hair beside the face
        usual = np.median(lum[seen & face])
        seen &= ~face | (np.abs(np.log((lum + 0.02) / (usual + 0.02))) < 0.25)
        todo = head & ~seen
    if (seen & face).sum() < 100 or not todo.any():
        return np.zeros(len(V), bool), vc
    e = weld.edges_unique
    e = e[head[e].all(1)]
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                      shape=(len(V), len(V))).tocsr()
    _, piece = connected_components(A, False)
    todo &= np.isin(piece, np.unique(piece[seen]))
    near = A + sp.identity(len(V))
    calm = np.where(seen[:, None], vc, 0.0)                       # single spots are not run on into streaks
    share = seen.astype(float)
    for _ in range(12):
        calm, share = near @ calm, near @ share
        k = np.maximum(near.sum(1).A1 if hasattr(near.sum(1), "A1") else np.asarray(near.sum(1)).ravel(), 1)
        calm, share = calm / k[:, None], share / k
    calm = calm / np.maximum(share, 1e-6)[:, None]
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    u, s = np.nonzero(todo)[0], np.nonzero(seen)[0]
    # beside the face its usual tone draws the colours in; the neck keeps to its own, often in the chin's shadow
    tone = np.median(calm[seen & face], 0)
    pull = PULL * np.asarray(A.sum(1)).ravel()[u] * face[u] + 1e-9
    Luu = L[u][:, u].tocsc() + sp.diags(pull)
    rhs = -(L[u][:, s] @ calm[s]) + pull[:, None] * tone
    out = vc.copy()
    out[u] = np.column_stack([spsolve(Luu, rhs[:, c]) for c in range(3)])
    return todo, out.clip(0, 1)


def is_glare(seen: np.ndarray, plain: np.ndarray, facing: np.ndarray) -> np.ndarray:
    """How far (0-1) a photo colour is a rim light's glare: much brighter than the material's plain colour on
    surface that turns away from the camera. Stretched over a shoulder it looked like spilt paint."""
    lum = np.array([0.2126, 0.7152, 0.0722])
    ratio = (seen @ lum) / np.maximum(plain @ lum, 0.05)
    return smoothstep(1.12, 1.4, ratio) * (1 - smoothstep(0.6, 0.9, facing))


ARM_BIN = 0.02               # m along an arm looked at together to tell bare skin from sleeve
ARM_EDGE = 0.015             # share of the body's height beside an arm where its skin can be painted on the cloth


SKIRT_TOP = 0.05             # m above the hips up to which a skirt's hidden side is taken to be cloth
HAND_REACH = 2.4             # the pose's "index" point sits near the knuckles: fingertips are this much further
ARM_RADIUS = 0.055           # m round an arm's bones that is not the skirt beside it
LONG_HAIR = 0.06             # m below the nape that hair is seen: it may hang down the back
HAIR_ENDS = 0.03             # m below the lowest hair in view where the hair down a hidden back ends


def under_skirt_top(V: np.ndarray, skirt: tuple | None, own: np.ndarray) -> np.ndarray:
    """Points on a skirt or dress between its hem and the hips, arms and hands left out. skirt: (hem's height,
    joints)."""
    if skirt is None:
        return np.zeros(len(V), bool)
    hem, J = skirt
    on = (V[:, 1] > hem) & (V[:, 1] < max(J["left_hip"][1], J["right_hip"][1]) + SKIRT_TOP) & (own == 0)
    for s in ("left", "right"):
        at = [J.get(f"{s}_{k}") for k in ("elbow", "wrist", "index")]
        if at[0] is None or at[1] is None:
            continue
        tip = at[1] + HAND_REACH * (at[2] - at[1]) if at[2] is not None else at[1] + 0.6 * (at[1] - at[0])
        for a, b in ((at[0], at[1]), (at[1], tip)):
            t = ((V - a) @ (b - a) / max(float((b - a) @ (b - a)), 1e-9)).clip(0, 1)
            on &= np.linalg.norm(V - a - t[:, None] * (b - a), axis=1) > ARM_RADIUS
    return on


def misread(own: np.ndarray, along: np.ndarray, uv: np.ndarray, mine: np.ndarray, known: np.ndarray,
            skin: np.ndarray, height: float) -> tuple[np.ndarray, np.ndarray]:
    """Where arms were cut from the body: (points whose photo colour is their neighbour's, points hidden behind an
    arm). The statue's outline is a few pixels off the photo's, so a bare arm's edge showed the dress beside it,
    and the dress a rim of skin."""
    bare = (mine >= 0) & skin[mine.clip(0)]
    wrong = np.zeros(len(own), bool)
    for i in np.unique(own[own > 0]):
        on = own == i
        k = (along / ARM_BIN).astype(int)
        for j in np.unique(k[on]):
            here = on & known & (k == j)
            if here.sum() >= 5 and bare[here].mean() > 0.5:
                wrong |= here & ~bare
    behind = np.zeros(len(own), bool)
    if (own > 0).any():
        d, _ = cKDTree(uv[own > 0]).query(uv)
        behind = (own == 0) & (d < ARM_EDGE * height)
        wrong |= behind & known & bare
    return wrong, behind


UNDER_FACE = 0.035           # m behind the visible face: up to here the head's own skin, further back a hat's brim
UNDER_TEMPLE = 0.012         # the same without a hat: hair may lie closer behind a cheek
HAT_EDGE = 0.03              # m over which a hat's colour gives way to the hair's


def behind_face(V: np.ndarray, uv: np.ndarray, known: np.ndarray, face: np.ndarray, reach: float = UNDER_FACE
                ) -> tuple[np.ndarray, np.ndarray]:
    """Hidden points that the photo shows the face in front of: (just under it, far behind it). face: per point,
    whether its pixel is face."""
    front, there = known & face, ~known & face
    just, far = np.zeros(len(V), bool), np.zeros(len(V), bool)
    if front.sum() < 9 or not there.any():
        return just, far
    _, j = cKDTree(uv[front]).query(uv[there], k=9)
    deep = np.median(V[front, 2][j], 1) - V[there, 2]
    just[there], far[there] = deep < reach, deep >= reach
    return just, far


def bald(parts: np.ndarray, alpha: np.ndarray) -> bool:
    """Is the top of the head bare in the photo? Read just below its outline, over the middle of the face."""
    face = parts == hidden.SKIN_PARTS[-1]
    if not face.any():
        return False
    ys, xs = np.nonzero(face)
    x0, x1 = np.percentile(xs, [30, 70]).astype(int)
    solid = alpha[:, x0:x1 + 1] > 0.5
    first = solid.argmax(0) + round(0.04 * np.ptp(ys))
    column = np.nonzero(solid.any(0) & (first < len(parts)))[0]
    return len(column) > 0 and np.mean(parts[first[column], x0 + column] == HAIR) < 0.25


def hidden_colours(weld: trimesh.Trimesh, vn: np.ndarray, vc: np.ndarray, known: np.ndarray, rgba: np.ndarray,
                   proj, parts: np.ndarray, solid: np.ndarray, hair_above_y: float | None,
                   back_of_head: tuple | None, pose: dict | None = None, limbs=None, own_hands: bool = False,
                   skirt: tuple | None = None, hat: bool = False) -> tuple[np.ndarray, np.ndarray, dict] | None:
    """For the welded mesh: (vertices, labels) soft shares, (labels, vertices, 3) each label's colour at every
    vertex, and stats. Label 0 is hair, the others are the photo's materials (post/hidden.py)."""
    mats = hidden.read_materials(rgba, parts, solid, pose)
    if mats is None:
        return None
    if own_hands:                                     # the statue keeps its hands: they are not cloth's to paint
        hand_px, mats.hands = mats.hands, None
    stripes = hidden.find_stripes(rgba, parts, mats)
    hidden.one_garment(mats, stripes)
    H, W = parts.shape
    V = weld.vertices
    n = len(V)
    uv = proj.px(V)
    ix, iy = np.round(uv[:, 0]).astype(int).clip(0, W - 1), np.round(uv[:, 1]).astype(int).clip(0, H - 1)
    votes = mats.votes(uv)
    limb = mats.ids[iy, ix]
    graph = hidden.crease_graph(weld)
    # hair first: from the visible hair and the hidden top and back of the head, along the surface
    hair_seen = known & (parts[iy, ix] == HAIR)
    hair_px = (parts == HAIR) & (rgba[..., 3] > 0.9)
    has_hair = hair_above_y is not None and (hair_seen.sum() > 50 or hair_px.sum() > 300)
    seeds = np.full(n, -1)
    seeds[known] = 1
    seeds[hair_seen] = 0
    if has_hair:
        target = ~known & (V[:, 1] > hair_above_y)
        if back_of_head is not None:
            # and the back of the skull down to the nape: behind the ears, within the head's width
            nape_y, ear_z, cx, half_w = back_of_head
            if hair_seen.sum() > 50:                  # long hair: as far down the back as it is seen beside the neck
                nape_y = min(nape_y, float(np.percentile(V[hair_seen, 1], 1)))
            target |= ~known & (V[:, 1] > nape_y) & (V[:, 2] < ear_z) & (np.abs(V[:, 0] - cx) < half_w)
            # not hair where the photo's outline is bare: the cheek and ear on that side, the neck below
            nape = back_of_head[0]
            bare, inset = bare_outline(solid, parts, uv)
            inset = inset * np.ptp(V[:, 1]) / max(np.ptp(uv[:, 1]), 1e-6)            # pixels -> metres
            side = (V[:, 2] > ear_z) | ((inset < EAR_STICKS_OUT) & (V[:, 2] > ear_z - EAR_DEPTH))
            seeds[~known & bare & side & (V[:, 1] < hair_above_y)] = 1
            seeds[~known & bare & on_neck(V, nape, cx, ear_z, half_w)] = 1
        just, far = behind_face(V, uv, known, parts[iy, ix] == hidden.SKIN_PARTS[-1],
                                UNDER_FACE if hat else UNDER_TEMPLE)
        seeds[just] = 1                               # hair or hat ends where the face begins
        target &= ~just
        if hat:                                       # its brim passes behind the ears
            seeds[far & (V[:, 1] > (nape_y if back_of_head is not None else hair_above_y))] = -1
        if hair_seen.any() and not hat and bald(parts, rgba[..., 3]):      # hair at the sides only
            seeds[target & (V[:, 1] > np.percentile(V[hair_seen, 1], 90))] = 1
        seeds[target & (seeds != 1)] = 0
        if own_hands and hair_seen.sum() > 50:        # or it runs on down a back that no seed says is cloth
            ends = float(np.percentile(V[hair_seen, 1], 1)) - HAIR_ENDS
            seeds[(seeds < 0) & (V[:, 1] < ends)] = 1
            if back_of_head is not None and nape_y < back_of_head[0] - LONG_HAIR:
                seeds[~known & hanging(V, nape_y + 0.01, cx, half_w)] = 0       # its ends were painted as cloth
    is_hair = hidden.spread(graph, seeds) == 0 if (seeds == 0).any() else np.zeros(n, bool)
    # everything else: seen points by their colour, points facing away by their row, the rest (and what lies
    # near a border) by the nearest of these along the surface
    size = max(SEEN_BLUR * mats.height, 1.0)          # stripes and prints blur into their garment's colour ...
    seen = np.zeros((n, 3))
    for on in (np.isin(parts, hidden.SKIN_PARTS), ~np.isin(parts, (*hidden.SKIN_PARTS, HAIR))):   # ... not skin
        at = on[iy, ix]
        on = on & (rgba[..., 3] > 0.5)
        soft = [ndimage.gaussian_filter(np.where(on, x, 0.0), size) for x in (*np.moveaxis(rgba[..., :3], 2, 0), on)]
        seen[at] = np.stack([(x / np.maximum(soft[3], 1e-3))[iy, ix] for x in soft[:3]], 1)[at]
    gap = np.linalg.norm(hidden.to_lab(seen)[:, None] - hidden.to_lab(mats.colour)[None], axis=2)
    gap[~hidden.shown_near(mats, uv[:, 1])] = np.inf
    mine = np.where(gap.min(1) < SEEN_MATCH, gap.argmin(1), -1)
    own_arm, behind, wrong = np.zeros(n, int), np.zeros(n, bool), np.zeros(n, bool)
    if limbs is not None and limbs.tubes:
        own_arm, along = limbs.owner(V)
        wrong, behind = misread(own_arm, along, uv, mine, known, np.asarray(mats.skin, bool), mats.height)
        known = known & ~wrong
    away = (votes.max(1) >= hidden.SEED_MARGIN) & (vn[:, 2] < AWAY)
    sure = votes.max(1) >= hidden.SEED_MARGIN
    if mats.hands is not None:                        # what lies behind a hand (the hand itself is replaced)
        away |= sure & mats.hands[iy, ix]
    hip = np.zeros(n, bool)                           # behind a forearm
    scale = np.ptp(uv[:, 0]) / max(np.ptp(V[:, 0]), 1e-6)
    for arm, r in mats.arms:                          # a forearm all round, and not the hip it hangs beside
        there = arm[iy, ix]
        front = there & known
        if front.sum() > 20:
            # behind the arm's own front there: a forearm often points forwards, its elbow lies far back
            _, j = cKDTree(uv[front]).query(uv[there], k=9)
            deep = np.full(n, np.inf)
            deep[there] = np.median(V[front, 2][j], 1) - V[there, 2]
            on = there & (deep < 2.4 * r / scale)
            # the hip beside the arm can be as near: only the piece of surface the arm itself is made of
            e = weld.edges_unique[on[weld.edges_unique].all(1)]
            _, piece = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), False)
            on &= piece == np.bincount(piece[front & on], minlength=1).argmax()
            away = np.where(there, sure & on, away)
            hip |= there & ~on
    row = votes.argmax(1)
    if hip.any():
        v = replace(mats, ids=mats.behind).votes(uv)
        row = np.where(hip, v.argmax(1), row)
        away |= hip & (v.max(1) >= hidden.SEED_MARGIN)
    seeds = np.where(known, mine, np.where(away, row, -1))
    if own_hands and hand_px is not None:
        seeds[~known & hand_px[iy, ix]] = -1
    seeds[~known & ((own_arm > 0) | behind)] = -1     # an arm goes by its own seen side, the cloth by its own
    if back_of_head is not None:                      # under the chin: by its row it is the collar's, but it is throat
        nape_y, ear_z, cx, half_w = back_of_head
        throat = (np.abs(V[:, 0] - cx) < half_w) & (V[:, 1] > nape_y - 0.1) & (V[:, 2] > ear_z - half_w)
        just, _ = behind_face(V, uv, known, np.isin(parts[iy, ix], hidden.SKIN_PARTS) & throat)
        seeds[just] = -1
    seeds[is_hair] = -1
    lab = 1 + hidden.spread(graph, seeds)
    skin = np.asarray(mats.skin, bool)
    on = under_skirt_top(V, skirt, own_arm) & ~known
    if on.any() and (cloth := (seeds >= 0) & ~skin[seeds.clip(0)]).any():
        lab[on] = 1 + hidden.spread(graph, np.where(cloth, seeds, -1))[on]     # no legs through a skirt
    if back_of_head is not None and pose and len(covered_arms(parts, pose)) == 2:
        nape_y, ear_z, cx, half_w = back_of_head      # no bare shoulder under hair that hangs over a coat
        aside = np.hypot(V[:, 0] - cx, V[:, 2] - ear_z + 0.5 * half_w) > 1.1 * half_w
        on = ~known & aside & (V[:, 1] < nape_y - 0.02) & (V[:, 1] > nape_y - 0.45) & skin[lab - 1]
        if on.any() and (cloth := (seeds >= 0) & ~skin[seeds.clip(0)]).any():
            lab[on] = 1 + hidden.spread(graph, np.where(cloth, seeds, -1))[on]
    lab[is_hair] = 0
    # colours: the material's own, near the visible surface shifted to the shade it has there
    base = np.vstack([np.median(vc[hair_seen], 0) if hair_seen.sum() > 50 else
                      np.median(rgba[hair_px][:, :3], 0) if hair_px.any() else mats.colour[0], mats.colour])
    for g in range(len(mats.colour)):                 # the whole seen part, not only its shaded outline
        part = known & (lab == g + 1) & (mine == g)
        if part.sum() > 50:
            base[g + 1] = np.median(seen[part], 0)
    colours = np.zeros((len(base), n, 3), np.float32)
    glare = is_glare(vc, base[lab], vn[:, 2]) > 0.3
    for g in range(len(base)):
        own = np.tile(base[g], (n, 1))
        if g == 0 and hat and hair_above_y is not None:                 # the hat's colour above, the hair's below
            top = hair_above_y + HAT_EDGE
            above, below = hair_seen & (V[:, 1] > top), hair_seen & (V[:, 1] < top - HAT_EDGE)
            if min(above.sum(), below.sum()) > 50:
                k = np.clip((V[:, 1:2] - top) / HAT_EDGE + 1, 0, 1)
                own = k * np.median(vc[above], 0) + (1 - k) * np.median(vc[below], 0)
        if g > 0 and mats.skin[g - 1]:                # skin differs from limb to limb (pale arms, tanned legs)
            for t in np.unique(limb):
                part = known & (lab == g) & (limb == t)
                if part.sum() > 50:
                    own[limb == t] = np.median(vc[part], 0)
            # a limb whose skin was too little to tell (a face the light set apart from the rest) goes by the
            # nearest skin in view, not by the whole body's: tanned legs put a brown rim under a pale chin
            shown = known & np.isin(parts[iy, ix], hidden.SKIN_PARTS)
            few = [t for t in np.unique(limb) if (known & (lab == g) & (limb == t)).sum() <= 50]
            lost = np.isin(limb, few)
            if lost.any() and shown.sum() > 50:
                _, j = cKDTree(V[shown]).query(V[lost], k=50)
                own[lost] = np.median(vc[shown][j], 1)
            own = hidden.neighbour_mean(weld, own, 20)
        near = known & (lab == g) & ~glare & (
            np.linalg.norm(hidden.to_lab(vc) - hidden.to_lab(own), axis=1) < hidden.OFFSET_MAX)
        if g == 0:                                    # a hairline's mixed pixels greyed the hair behind it
            near &= np.abs(hidden.to_lab(vc)[:, 0] - hidden.to_lab(own)[:, 0]) < hidden.HAIR_LIGHT * hidden.LIGHT_WEIGHT
        colours[g] = own
        if near.any():
            off = hidden.shade_offsets(weld, vc - own, near, hidden.OFFSET_REACH[int(g > 0 and mats.skin[g - 1])])
            off[known & ~near] = 0
            colours[g] = (own + off).clip(0, 1)
    cheeks = np.zeros(n, bool)
    if back_of_head is not None:
        rim = face_rim(parts)[iy, ix]
        cheeks, run_on = round_the_head(weld, vn, vc, known, (lab > 0) & skin[(lab - 1).clip(0)], rim, back_of_head)
        for g in np.nonzero(skin)[0]:
            colours[g + 1][cheeks] = run_on[cheeks]
        cheeks &= (rim < 1) & (V[:, 1] > back_of_head[0] - 0.05)
    share = hidden.neighbour_mean(weld, np.eye(len(base))[lab], 10)
    stats = {"hair_sources": int(hair_seen.sum()), "materials": len(mats.colour)}
    return share, colours, stats, mats, stripes, wrong, cheeks


def make_texture(low: trimesh.Trimesh, texpos: np.ndarray, texnrm: np.ndarray, rgba: np.ndarray, proj,
                 parts: np.ndarray | None = None, hair_above_y: float | None = None,
                 back_of_head: tuple | None = None, solid: np.ndarray | None = None,
                 pose: dict | None = None, limbs=None, own_hands: bool = False,
                 skirt: tuple | None = None, beard: np.ndarray | None = None, hat: bool = False,
                 work_hair=None) -> tuple[np.ndarray, dict]:
    """low: decimated mesh with UVs; occlusion is tested against it too, because the baked texel positions lie
    on it (testing them against the dense mesh blocked concave spots such as eye sockets, where the decimated
    surface sits a few millimetres behind the dense one).

    rgba: person.png as float (H, W, 4) in [0, 1]; proj: anything with px(points) -> pixels (Projection,
    FaceWarp); parts: prep's part labels in the same frame; solid: the person's mask when rgba has holes in it
    (hands taken out by mask_hands); limbs: the arms post/split.py cut free (blender/limbs.py);
    own_hands: the statue's hands stay and are painted; skirt: see under_skirt_top; beard: see beard_mask;
    hat: what the labels call hair is mostly a hat; work_hair: file for each vertex's share of hair.
    Hidden surface above `hair_above_y` (the brows) and on the back of the head is hair.
    Returns (tex, tex, 3) float and stats.
    """
    from ..rig.texture import rasterize

    # 1. per vertex: the photo's colour where visible, material and colour where not. UV seams split
    #    vertices, so this runs on a copy welded by position: otherwise every UV island would be on its own
    weld, inv = welded(low)
    if parts is not None:
        rgba = calm_hair(rgba, (parts == HAIR) & (rgba[..., 3] > 0.5))
        rgba = hidden.mend_outline(rgba, parts, rgba[..., 3] > 0.5 if solid is None else solid, pose)
    src = rgba.copy()
    src[..., 3] = ndimage.minimum_filter(rgba[..., 3], size=2 * SOURCE_ERODE_PX + 1)
    vn = weld.vertex_normals
    vw, vc = photo_weight(weld, weld.vertices, vn, src, proj)
    known = (vw > 0.5) & (vn[:, 2] > SOURCE_FACING)
    found = None if parts is None else hidden_colours(weld, vn, vc, known, rgba, proj, parts,
                                                      rgba[..., 3] > 0.5 if solid is None else solid,
                                                      hair_above_y, back_of_head, pose, limbs, own_hands, skirt, hat)
    if found is None:
        fill = harmonic_fill(weld, np.where(known[:, None], vc, 0.0), known)
        found = np.ones((len(fill), 1)), fill[None], {"hair_sources": 0, "materials": 0}, None, {}, \
            np.zeros(len(fill), bool), np.zeros(len(fill), bool)
    share, colours, stats, mats, stripes, wrong, cheeks = found
    known = known & ~wrong
    # 2. per texel: photo where visible, blended into the fill of its own triangle
    H, W = texpos.shape[:2]
    tri, bary = rasterize(np.asarray(low.visual.uv)[low.faces], H)
    ok = np.isfinite(texpos[..., 0]) & (tri >= 0)
    P, N = texpos[ok].astype(float), texnrm[ok].astype(float)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    tw, tc = photo_weight(weld, P, N, rgba, proj)
    fv, fb = inv[np.asarray(low.faces)[tri[ok]]], bary[ok]
    s = np.einsum("nk,nkg->ng", fb, share[fv]).clip(0, 1) ** BORDER_SHARPNESS
    s /= s.sum(1, keepdims=True) + 1e-12
    fill = np.zeros((len(P), 3))
    cloth = None if mats is None else Cloth(rgba, parts, mats.height, full=pose is not None)
    for g in range(share.shape[1]):
        on = np.nonzero(s[:, g] > 1e-3)[0]
        c = np.einsum("nk,nkc->nc", fb[on], colours[g][fv[on]])
        if g == 0 and stats["hair_sources"]:
            hair = parts == HAIR
            axis = weld.vertices[known][:, [0, 2]].mean(0) if back_of_head is None else back_of_head[2:0:-1]
            if not hat:
                c = c * hidden.strands(P[on], axis, hidden.hair_contrast(rgba[..., :3], hair))[:, None]
        if g - 1 in stripes and g > 0:
            c = (c + stripes[g - 1].at(P[on], N[on], weld, proj, mats, vc, known & (share.argmax(1) == g))).clip(0, 1)
        elif cloth is not None and g > 0 and not mats.skin[g - 1]:
            c = c * cloth.at(P[on], N[on], proj, mats.colour[g - 1])[:, None]
        fill[on] += s[on, g, None] * c
    hairy = np.zeros(len(P))                          # in the photo's beard: neither glare nor a cheek's odd edge
    if beard is not None and mats is not None:
        uv = np.round(proj.px(weld.vertices)).astype(int)
        there = known & beard[uv[:, 1].clip(0, beard.shape[0] - 1), uv[:, 0].clip(0, beard.shape[1] - 1)]
        if there.sum() > 30:
            hairy = bilinear(ndimage.gaussian_filter(beard.astype(np.float32), 1.5)[..., None], proj.px(P))[:, 0]
            of_skin = s[:, [g + 1 for g in range(share.shape[1] - 1) if mats.skin[g]]].sum(1)
            w, c = grown(weld.vertices, there, vc, P)
            w = w * of_skin
            on = w > 0
            scale = float(np.ptp(uv[:, 1]) / max(np.ptp(weld.vertices[:, 1]), 1e-6))
            c[on] *= bristles(rgba, beard, P[on], scale)[:, None]
            fill = fill * (1 - w[:, None]) + c.clip(0, 1) * w[:, None]
    tw = tw * (1 - (1 - hairy) * is_glare(tc, fill, N[:, 2]))
    if cheeks.any():
        on = np.einsum("nk,nk->n", fb, cheeks[fv].astype(float)) * (1 - hairy)
        tw = tw * (1 - on * (1 - smoothstep(*CHEEK_FACING, N[:, 2]) * bilinear(face_rim(parts)[..., None],
                                                                            proj.px(P))[:, 0]))
    if wrong.any():
        tw = tw * (1 - np.einsum("nk,nk->n", fb, wrong[fv].astype(float))) ** 2
    gone = np.zeros((1, 1), bool) if solid is None else solid & (rgba[..., 3] < 0.5)
    if mats is not None and gone.any():               # the cut round a hand must not show on the hip or the sleeve
        far = ndimage.distance_transform_edt(~gone)[..., None] / (HAND_FADE * mats.height)
        tw = tw * bilinear(far.clip(0, 1).astype(np.float32), proj.px(P))[:, 0]
    col = tw[:, None] * tc + (1 - tw[:, None]) * fill
    chroma = np.full(len(P), CHROMA)
    if parts is not None:
        soft = ndimage.gaussian_filter((parts == HAIR).astype(np.float32), 1.0)[..., None]
        in_hair = tw * bilinear(soft, proj.px(P))[:, 0] + (1 - tw) * (s[:, 0] if stats["materials"] else 0)
        chroma += in_hair * (HAIR_CHROMA - CHROMA)
        soft = ndimage.gaussian_filter(np.isin(parts, hidden.SKIN_PARTS).astype(np.float32), 1.0)[..., None]
        bare = [g + 1 for g in range(share.shape[1] - 1) if mats is not None and mats.skin[g]]
        in_skin = tw * bilinear(soft, proj.px(P))[:, 0] + (1 - tw) * s[:, bare].sum(1)
        # and the first pixels past its border: the glow of a leg under a hem falls on the cloth's edge
        edge = ndimage.maximum_filter(np.isin(parts, hidden.SKIN_PARTS), 9).astype(np.float32)[..., None]
        warm = (col[:, 0] >= col[:, 1]) & (col[:, 1] >= col[:, 2])
        in_skin = np.maximum(in_skin, tw * warm * bilinear(edge, proj.px(P))[:, 0])
        chroma += in_skin.clip(0, 1) * (skin_chroma(col) - CHROMA)
    tex = np.zeros((H, W, 3))
    tex[ok] = to_albedo(col.clip(0, 1), chroma[:, None])
    # 3. bleed into unused texels so mip-maps and seams do not pick up black
    if (~ok).any():
        _, (iy, ix) = ndimage.distance_transform_edt(~ok, return_indices=True)
        tex = tex[iy, ix]
    if stats["hair_sources"]:
        np.save(work_hair, share[inv, 0].astype(np.float32)) if work_hair is not None else None
    return tex, {"visible_vertices": float(known.mean()), "photo_texels": float((tw > 0.5).mean()), **stats}


def save_png(tex: np.ndarray, path) -> None:
    Image.fromarray((tex * 255 + 0.5).astype(np.uint8)).save(path)
