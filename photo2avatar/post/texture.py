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
EXPOSURE = 0.5               # photo -> albedo brightness, in linear light (see to_albedo)


def to_albedo(rgb: np.ndarray, chroma: float | None = None) -> np.ndarray:
    """Photo colours -> albedo for real-time viewers: colour away from grey is scaled in linear light, brightness
    kept. A photo's colours are already lit and tone mapped (camera curve, often a filmic look); lit again
    by a viewer's lights and tone mapper (TalkingHead: ACES) they lose most of their colour, so skin came out
    chalk-white (face saturation 0.13 in the photo, 0.025 on screen; TalkingHead's own avatars keep 0.09)."""
    k = CHROMA if chroma is None else chroma
    a = np.asarray(rgb, np.float64).clip(0, 1)
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    lin = lin * EXPOSURE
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
        n = max(float(np.linalg.norm(i - w)), 4.0)
        a, b = w - 0.3 * (i - w), w + 2.4 * (i - w)   # MediaPipe's "index" point sits near the knuckles:
        r = 1.1 * n                                   # the capsule reaches past the fingertips, and its
        ab = b - a                                    # width covers the hand's shadow on the clothes
        t = (((xx - a[0]) * ab[0] + (yy - a[1]) * ab[1]) / max(float(ab @ ab), 1e-9)).clip(0, 1)
        out[..., 3][np.hypot(xx - (a[0] + t * ab[0]), yy - (a[1] + t * ab[1])) < r] = 0
    return out


SHALLOW_M = 0.006            # an occluder closer than this in front of a point does not hide it ...
SHALLOW_FACING = 0.6         # ... where the point faces the camera (hair behind a shoulder does not)


def photo_weight(mesh: trimesh.Trimesh, P: np.ndarray, N: np.ndarray, rgba: np.ndarray,
                 proj) -> tuple[np.ndarray, np.ndarray]:
    """(weight in [0, 1], photo colour) for surface points P with normals N."""
    w = smoothstep(*FACING, N[:, 2])
    cand = np.nonzero(w > 0)[0]
    blocked = np.zeros(len(P), bool)
    if len(cand):
        o = P[cand] + N[cand] * EPS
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
        blocked[cand] = hit & ~shallow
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


CLOTHES = 4
SKIN = (2, 3)                # body skin, face skin
WRAP_LOOK_PX = 8             # how far past a skin run to look for background or hair
WRAP_MIN_SHARE = 0.5         # ... or the share of the body's width a skin run must cover to wrap round
GARMENT_LABEL0 = 40          # garments found inside the clothes label: 40, 41, ...
GARMENT_MIN_GAP = 0.09       # chromaticity gap between garments (top vs leggings ~0.19, lit vs shaded ~0.06)


SHOES = 5
SHOE_ZONE = 0.12            # shoes: within this share of the body's height above its lowest point
SHOE_MIN_PX = 100


def fill_shoes(mesh, vc, vcol, known, photo_lab, parts, rgba) -> int:
    """The hidden parts of the feet are shoe, up to the top of the shoe the photo shows: they took the colour
    of the trousers or skin above, since a foot barely faces the camera. Filled from the shoe's own seen
    vertices, or with too few of those, the photo's shoe colour. Changes vcol in place; returns how many
    vertices it set."""
    ok = rgba[..., 3] > 0.9
    rows = np.nonzero(ok.any(1))[0]
    if not len(rows):
        return 0
    y0, y1 = rows.min(), rows.max()
    shoe_px = ok & (parts == SHOES)
    shoe_px[: int(y1 - SHOE_ZONE * (y1 - y0))] = False
    if shoe_px.sum() < SHOE_MIN_PX:
        return 0
    V = mesh.vertices
    floor, height = V[:, 1].min(), np.ptp(V[:, 1])
    low = V[:, 1] < floor + SHOE_ZONE * height
    src = known & low & (photo_lab == SHOES)
    if src.sum() >= 20:
        top = float(np.percentile(V[src, 1], 95))
        target = ~known & low & (V[:, 1] < top)
        vcol[target] = harmonic_fill(mesh, np.where(src[:, None], vc, 0.0), src)[target]
    else:
        top = floor + 0.4 * SHOE_ZONE * height
        target = ~known & low & (V[:, 1] < top)
        vcol[target] = np.median(rgba[shoe_px][:, :3], 0)
    return int(target.sum())


def wrapping_skin(parts: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Skin pixels whose horizontal run reaches the background or hair on some side: arms, the neck, a bare
    midriff continue round the body. A run with clothes on both sides (an open collar) is skin only in front."""
    skin = np.isin(parts, SKIN)
    out = np.zeros_like(skin)
    H, W = skin.shape
    for y in np.nonzero(skin.any(1))[0]:
        row = skin[y]
        d = np.diff(np.r_[0, row.astype(np.int8), 0])
        for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0], strict=True):
            near = np.r_[np.arange(max(a - WRAP_LOOK_PX, 0), a), np.arange(b, min(b + WRAP_LOOK_PX, W))]
            open_ = a == 0 or b == W or bool(((alpha[y, near] < 0.5) | (parts[y, near] == HAIR)).any())
            if not open_:                            # or most of the body's width here (a bare midriff
                solid = alpha[y] >= 0.5              # whose sides the labels call clothes)
                lo = a - np.argmin(solid[a::-1]) if not solid[:a + 1].all() else 0
                hi = b + np.argmin(solid[b:]) if not solid[b:].all() else W
                open_ = (b - a) > WRAP_MIN_SHARE * (hi - lo)
            out[y, a:b] = open_
    return out


def split_garments(lab: np.ndarray, known: np.ndarray, colors: np.ndarray, P: np.ndarray,
                   max_k: int = 4) -> np.ndarray:
    """The person-part labels have one "clothes" class: a blue top and grey leggings are one part, and
    their hidden backs would blend. Split the visible clothes by colour (smoothed over neighbours first, so
    stripes and prints stay one garment) with k-means, adding clusters while they explain the colour much
    better; every visible clothes vertex gets its garment's label."""
    idx = np.nonzero(known & (lab == CLOTHES))[0]
    out = lab.copy()
    if len(idx) < 200:
        return out
    tree = cKDTree(P[idx])
    _, nb = tree.query(P[idx], k=min(24, len(idx)))
    rgb = colors[idx][nb].mean(1)                      # local average: a striped shirt is one colour
    # hue and saturation only (chromaticity): light and shade on one shirt must not split it in two
    col = rgb / (rgb.sum(1, keepdims=True) + 0.05)
    rng = np.random.default_rng(0)

    def kmeans(k):
        c = col[rng.choice(len(col), k, replace=False)]
        for _ in range(25):
            a = ((col[:, None] - c[None]) ** 2).sum(-1).argmin(1)
            c = np.array([col[a == i].mean(0) if (a == i).any() else c[i] for i in range(k)])
        return a, float(((col - c[a]) ** 2).sum())

    best, err = np.zeros(len(idx), int), float(((col - col.mean(0)) ** 2).sum())
    for k in range(2, max_k + 1):
        a, e = kmeans(k)
        sizes = np.bincount(a, minlength=k) / len(a)
        cents = np.array([col[a == i].mean(0) for i in range(k)])
        gap = min(np.linalg.norm(cents[i] - cents[j]) for i in range(k) for j in range(i))
        if e > 0.5 * err or sizes.min() < 0.05 or gap < GARMENT_MIN_GAP:
            break
        best, err = a, e
    out[idx] = GARMENT_LABEL0 + best
    return out


PHOTO_LABEL_BIAS = 0.5      # a hidden vertex's distance to the part the photo shows in front of it counts half


def part_fill(mesh: trimesh.Trimesh, colors: np.ndarray, known: np.ndarray, labels: np.ndarray,
              fallback: np.ndarray, photo_labels: np.ndarray | None = None,
              back_skin: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Harmonic fill that keeps parts apart: every hidden vertex takes the label of the nearest visible part
    along the surface, and each label is filled only from its own visible vertices, so the back of a shirt is
    shirt and not a blend of shirt, hair and skin. `photo_labels` (the label at each vertex's pixel) breaks
    near ties in favour of what the photo shows there: the hidden front of a skirt under a hand is skirt,
    even where the legs inside the skirt are nearer along the surface. Vertices whose part has no source keep
    `fallback`. Returns (colours, per-vertex label)."""
    from scipy.sparse.csgraph import dijkstra

    n = len(mesh.vertices)
    e = mesh.edges_unique
    w = np.linalg.norm(mesh.vertices[e[:, 0]] - mesh.vertices[e[:, 1]], axis=1) + 1e-9
    G = sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    lab = labels.copy()
    groups = np.unique(labels[known])
    if not len(groups):
        return fallback, lab
    dist = np.full((len(groups), n), np.inf)
    for i, g in enumerate(groups):
        dist[i] = dijkstra(G, directed=False, indices=np.nonzero(known & (labels == g))[0], min_only=True)
        if photo_labels is not None:
            # only for surface facing the camera: what the photo shows at a back vertex's pixel is the front
            same = (photo_labels == (CLOTHES if g >= GARMENT_LABEL0 else g)) & (mesh.vertex_normals[:, 2] > 0)
            dist[i, same] *= PHOTO_LABEL_BIAS
            if g in SKIN:
                # hidden surface facing away becomes skin only where the photo shows skin in front of it:
                # otherwise the neck's skin runs down the back of a shirt
                bare = back_skin if back_skin is not None else np.isin(photo_labels, list(SKIN))
                away = (mesh.vertex_normals[:, 2] <= 0) & ~bare
                dist[i, away & ~known] = np.inf
    best = dist.argmin(0)
    reach = np.isfinite(dist.min(0))
    lab[~known & reach] = groups[best[~known & reach]]
    out = fallback.copy()
    for g in np.unique(lab[~known]):
        part = lab == g
        if not (known & part).any():
            continue
        idx = np.nonzero(part)[0]
        remap = -np.ones(n, int)
        remap[idx] = np.arange(len(idx))
        fe = e[part[e[:, 0]] & part[e[:, 1]]]
        A = sp.coo_matrix((np.ones(2 * len(fe)), (np.r_[remap[fe[:, 0]], remap[fe[:, 1]]],
                                                   np.r_[remap[fe[:, 1]], remap[fe[:, 0]]])),
                          shape=(len(idx), len(idx))).tocsr()
        L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
        k_in = known[idx]
        u, k = np.nonzero(~k_in)[0], np.nonzero(k_in)[0]
        if not len(u):
            continue
        # unknown vertices cut off from this part's sources (no edge path inside the part) keep the fallback
        ncomp, comp = sp.csgraph.connected_components(A, directed=False)
        fed = np.isin(comp, np.unique(comp[k]))
        u = u[fed[u]]
        if not len(u):
            continue
        Luu = L[u][:, u].tocsc() + sp.identity(len(u)) * 1e-9
        rhs = -(L[u][:, k] @ colors[idx[k]])
        out[idx[u]] = np.column_stack([spsolve(Luu, rhs[:, c]) for c in range(colors.shape[1])]).clip(0, 1)
    out[known] = colors[known]
    return out, lab


def welded(m: trimesh.Trimesh, tol: float = 1e-6) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Mesh with coincident vertices merged, and the old -> new vertex index."""
    key = np.round(np.asarray(m.vertices) / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    return trimesh.Trimesh(np.asarray(m.vertices)[first], inv[m.faces], process=False), inv


def make_texture(low: trimesh.Trimesh, dense: trimesh.Trimesh, texpos: np.ndarray, texnrm: np.ndarray,
                 rgba: np.ndarray, proj, parts: np.ndarray | None = None,
                 hair_above_y: float | None = None, back_of_head: tuple | None = None,
                 full: bool = False) -> tuple[np.ndarray, dict]:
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
    weld, inv = welded(low)
    occ = weld
    src = rgba.copy()
    src[..., 3] = ndimage.minimum_filter(rgba[..., 3], size=2 * SOURCE_ERODE_PX + 1)
    vn = weld.vertex_normals
    vw, vc = photo_weight(occ, weld.vertices, vn, src, proj)
    known = (vw > 0.5) & (vn[:, 2] > SOURCE_FACING)
    seed = np.where(known[:, None], vc, 0.0)
    vcol = harmonic_fill(weld, seed, known)
    hair_n = 0
    if parts is not None:
        uv = np.round(proj.px(weld.vertices)).astype(int)
        H_, W_ = parts.shape
        lab = parts[uv[:, 1].clip(0, H_ - 1), uv[:, 0].clip(0, W_ - 1)].astype(int)
        lab[known & (lab == 0)] = -1                 # visible but on the background label: its own group
        lab = split_garments(lab, known, vc, weld.vertices)
        photo_lab = parts[uv[:, 1].clip(0, H_ - 1), uv[:, 0].clip(0, W_ - 1)].astype(int)
        # pixels masked out (hands resting on clothes) say nothing about the surface behind them
        photo_lab[rgba[uv[:, 1].clip(0, H_ - 1), uv[:, 0].clip(0, W_ - 1), 3] < 0.5] = -99
        # skin carries onto the back only where it wraps round (arms, neck, a bare midriff), not behind an
        # open collar
        wraps = wrapping_skin(parts, rgba[..., 3])
        back_skin = wraps[uv[:, 1].clip(0, H_ - 1), uv[:, 0].clip(0, W_ - 1)]
        vcol, vlab = part_fill(weld, seed, known, lab, vcol, photo_lab, back_skin)
        if full:                                     # (a bust's label 5 is a mug or a bag, not shoes)
            fill_shoes(weld, vc, vcol, known, photo_lab, parts, rgba)
        hair_src = known & (lab == HAIR)
        hair_n = int(hair_src.sum())
        hair_px = (parts == HAIR) & (rgba[..., 3] > 0.9)
        if hair_above_y is not None and (hair_n > 50 or hair_px.sum() > 300):
            # hidden surface above the brows is hair: from the visible hair, or with too little of it in
            # view (hair pulled back), the photo's hair colour
            V = weld.vertices
            target = ~known & (V[:, 1] > hair_above_y)
            if back_of_head is not None:
                # and the back of the skull down to the nape: behind the ears, within the head's width
                nape_y, ear_z, cx, half_w = back_of_head
                target |= ~known & (V[:, 1] > nape_y) & (V[:, 2] < ear_z) & (np.abs(V[:, 0] - cx) < half_w)
            if hair_n > 50:
                vcol[target] = harmonic_fill(weld, np.where(hair_src[:, None], vc, 0.0), hair_src)[target]
            else:
                vcol[target] = np.median(rgba[hair_px][:, :3], 0)
    # 2. per texel: photo where visible, blended into the interpolated fill
    H, W = texpos.shape[:2]
    ok = np.isfinite(texpos[..., 0])
    P, N = texpos[ok].astype(float), texnrm[ok].astype(float)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    tw, tc = photo_weight(occ, P, N, rgba, proj)
    # colour from nearby vertices that face the same way: where a hand lay on a skirt, the finger's vertices
    # sit millimetres from the skirt's texels and would paint skin streaks onto it
    d, j = cKDTree(weld.vertices).query(P, k=12)
    agree = (np.einsum("nkc,nc->nk", vn[j], N) > 0.3).astype(float)
    agree[agree.sum(1) == 0] = 1.0
    wi = agree / (d + 1e-5)
    fill = (vcol[j] * wi[..., None]).sum(1) / wi.sum(1, keepdims=True)
    # texels inside a UV triangle: interpolate that triangle's own vertices (the nearest vertices in space can
    # be on another surface, e.g. the legs a few centimetres inside a skirt); margin texels keep the above
    from ..rig.texture import rasterize

    if getattr(low.visual, "uv", None) is not None and H == W:
        tri, bary = rasterize(np.asarray(low.visual.uv)[low.faces], H)
        t_ok, b_ok = tri[ok], bary[ok]
        inside = t_ok >= 0
        fv = inv[np.asarray(low.faces)[t_ok[inside]]]
        fill[inside] = (vcol[fv] * b_ok[inside][..., None]).sum(1)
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
