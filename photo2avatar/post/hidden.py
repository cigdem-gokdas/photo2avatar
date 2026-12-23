"""What the photo does not show: which garment, skin or hair each hidden point of the statue is, and its colour.

The back of a sleeve ends where the photo shows the sleeve ending at the arm's outline, so the photo is read
row by row: every stretch of the person in a row (an arm, the torso, a leg) gives the colours just inside its
left and right outline. Along the rows these profiles are cut where the colour changes sharply (a hem, a
waistband, a cuff), the pieces are grouped into materials, and a hidden point takes the material of its row,
passing from the left outline's to the right one's across the back. Near a border the surface itself decides:
the border settles into the crease of the hem when the statue has one. Hair hangs in front of or behind
everything else, so it is found first, along the surface from the visible hair.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import trimesh
from scipy import ndimage
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu

HAIR_PART = 1                # prep part labels
BAND = (0.02, 0.09)          # the outline's colour is read this far in, as a share of the stretch's width
WINDOW = 0.0125              # rows compared on either side of a possible border, as a share of the body's height
LIGHT_WEIGHT = 0.25          # lightness counts less than hue: shade on one shirt is not a border
BORDER_STEP = 7.0            # colour step (Lab, light down-weighted) that makes a border
SAME_MATERIAL = 6.0          # pieces closer than this are one material ...
SAME_SKIN = 18.0             # ... and skin, whose shade varies most, up to this
SKIN_PARTS = (2, 3)
ODD_SHARE = 0.4              # a group with this small a share of another's rows may be its cloth in odd light
SHADOW_TINT = 0.06           # chromaticity distance up to which a darker group is another's cloth in shadow
SEED_MARGIN = 0.9            # row vote needed to fix a point's material; closer to a border the surface decides
CREASE_COST = 25.0           # how much longer a step across a sharp concave crease counts
CREASE_ANGLE = (0.2, 0.9)    # rad: a concave bend starts to count, counts fully
OFFSET_REACH = (0.06, 0.15)  # m over which the visible edge's own shade fades into the plain colour: cloth, skin
OFFSET_MAX = 25.0            # visible colours further than this from the material (a print, a strap) stay out


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB in [0, 1] -> CIE Lab, lightness scaled by LIGHT_WEIGHT."""
    a = np.asarray(rgb, float).clip(0, 1)
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    t = lin @ M.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16 / 116)
    return np.stack([LIGHT_WEIGHT * (116 * f[..., 1] - 16), 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], -1)


@dataclass
class Track:
    """One limb or the torso followed down the photo: rows y0, y0 + 1, ... with the stretch [a, b) of each."""
    y0: int
    a: list = field(default_factory=list)
    b: list = field(default_factory=list)


def tracks(solid: np.ndarray, min_width: int = 4) -> tuple[list[Track], np.ndarray]:
    """Horizontal stretches of the mask linked down the rows into tracks; a split or merge starts new ones.
    Also returns the track index of every pixel (-1 outside)."""
    H, W = solid.shape
    ids = np.full((H, W), -1)
    out: list[Track] = []
    prev: list[tuple[int, int, int]] = []             # (a, b, track) of the row above
    for y in range(H):
        d = np.diff(np.r_[0, solid[y].astype(np.int8), 0])
        runs = [(a, b) for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0], strict=True)
                if b - a >= min_width]
        above = [[p for p in prev if p[0] < b and p[1] > a] for a, b in runs]
        cur = []
        for i, (a, b) in enumerate(runs):
            t = None
            if len(above[i]) == 1:
                p = above[i][0]
                if sum(p in q for q in above) == 1:
                    t = p[2]
            if t is None:
                t = len(out)
                out.append(Track(y))
            out[t].a.append(int(a))
            out[t].b.append(int(b))
            ids[y, a:b] = t
            cur.append((a, b, t))
        prev = cur
    return out, ids


def side_profiles(t: Track, rgb: np.ndarray, skip: np.ndarray) -> np.ndarray:
    """(2, rows, 3) mean colours just inside the left and right outline, the pixels in `skip` (hair,
    hands) left out; NaN where nothing remains."""
    n = len(t.a)
    out = np.full((2, n, 3), np.nan)
    for i, (a, b) in enumerate(zip(t.a, t.b, strict=True)):
        y = t.y0 + i
        xs = np.arange(a, b)[~skip[y, a:b]]
        if len(xs) < 3:
            continue
        w = len(xs)
        lo = max(int(round(BAND[0] * w)), 1)
        hi = max(int(round(BAND[1] * w)), lo + 3)
        out[0, i] = rgb[y, xs[lo:hi]].mean(0)
        out[1, i] = rgb[y, xs[::-1][lo:hi]].mean(0)
    return out


def borders(lab: np.ndarray, h: int) -> list[int]:
    """Rows where a profile (rows, 3) changes sharply: the medians of the h rows above and below differ by
    BORDER_STEP or more, at the row where they differ most."""
    n = len(lab)
    if n < 6:
        return []
    step = np.zeros(n)
    for i in range(3, n - 2):
        step[i] = np.linalg.norm(np.median(lab[max(i - h, 0):i], 0) - np.median(lab[i:i + h], 0))
    out = []
    for i in np.argsort(-step):
        if step[i] < BORDER_STEP:
            break
        if all(abs(i - j) > h for j in out):
            out.append(int(i))
    return sorted(out)


@dataclass
class Materials:
    colour: np.ndarray           # (K, 3) sRGB
    skin: np.ndarray             # (K,) bool
    rows: list                   # per track: (2, rows) material index, left and right
    tracks: list
    ids: np.ndarray              # (H, W) track of each pixel, extended to the nearest one outside the person
    height: float                # the person's height in pixels

    def votes(self, uv: np.ndarray) -> np.ndarray:
        """(points, K) share of each material at pixel positions: the row's left and right materials, blended
        across the stretch and softened down the rows so a border at two heights joins up in a slant."""
        H, W = self.ids.shape
        x = uv[:, 0]
        iy, ix = np.round(uv[:, 1]).astype(int).clip(0, H - 1), np.round(x).astype(int).clip(0, W - 1)
        tid = self.ids[iy, ix]
        out = np.zeros((len(uv), len(self.colour)))
        sigma = max(WINDOW * self.height, 1.0)
        for k, t in enumerate(self.tracks):
            sel = np.nonzero(tid == k)[0]
            if not len(sel):
                continue
            hot = np.eye(len(self.colour))[self.rows[k]]                       # (2, rows, K)
            hot = ndimage.gaussian_filter1d(hot, sigma, axis=1, mode="nearest")
            i = (iy[sel] - t.y0).clip(0, len(t.a) - 1)
            a, b = np.array(t.a)[i], np.array(t.b)[i]
            f = ((x[sel] - a) / np.maximum(b - a, 1)).clip(0, 1)[:, None]
            out[sel] = (1 - f) * hot[0, i] + f * hot[1, i]
        return out


def join_lighting(groups: list, lab: np.ndarray, size: np.ndarray, tint: np.ndarray, where: list) -> list:
    """Drop groups that are only a larger group's cloth in odd light: the inside of an arm in deep shadow (the
    same tint, darker), a shoulder in a rim light (lighter, with less colour). They show on one outline while
    the other outline of the same rows shows the larger group. Their pieces find a material again later."""
    rows = [size[g].sum() for g in groups]

    def opposite(g, big):
        """Rows of g whose other outline is `big`."""
        n = 0
        for a in g:
            k, side, a0, a1 = where[a]
            n += sum(max(0, min(a1, where[b][3]) - max(a0, where[b][2])) for b in big if where[b][:2] == (k, 1 - side))
        return n

    def mean(x, g):
        return np.average(x[g], axis=0, weights=size[g])

    out = []
    for i, g in enumerate(groups):
        for j, big in enumerate(groups):
            if i == j or rows[i] > ODD_SHARE * rows[j] or opposite(g, big) < 0.5 * rows[i]:
                continue
            a, b = mean(lab, g), mean(lab, big)
            shadow = a[0] < b[0] and np.linalg.norm(mean(tint, g) - mean(tint, big)) < SHADOW_TINT
            glare = a[0] > b[0] and np.linalg.norm(a[1:]) < np.linalg.norm(b[1:])
            if shadow or glare:
                break
        else:
            out.append(g)
    return out


def group_pieces(lab: np.ndarray, size: np.ndarray, bare: np.ndarray, tint: np.ndarray, where: list,
                 least: int) -> tuple[np.ndarray, list[list[int]]]:
    """Material index of each piece and the pieces that define each material. Pieces of at least `least` rows
    are grouped by colour, the closest pair first. A shorter one (a fold's shadow, the first rows under an
    armpit) joins the material it looks like, or else the piece next to it on the same outline."""
    long = np.nonzero(size >= min(least, size.max()))[0]
    groups = [[int(i)] for i in long]
    c, m, b = lab[long].copy(), size[long].copy(), bare[long].copy()
    while len(groups) > 1:
        d = np.linalg.norm(c[:, None] - c[None], axis=2) + np.diag(np.full(len(c), np.inf))
        d = d / np.where((b[:, None] > 0.5) & (b[None] > 0.5), SAME_SKIN, SAME_MATERIAL)
        i, j = np.unravel_index(d.argmin(), d.shape)
        if d[i, j] > 1:
            break
        i, j = min(i, j), max(i, j)
        w = m[i] + m[j]
        c[i], b[i] = (m[i] * c[i] + m[j] * c[j]) / w, (m[i] * b[i] + m[j] * b[j]) / w
        m[i] = w
        groups[i] += groups[j]
        c, m, b = np.delete(c, j, 0), np.delete(m, j), np.delete(b, j)
        del groups[j]
    groups = join_lighting(groups, lab, size, tint, where)
    c = np.array([np.average(lab[g], axis=0, weights=size[g]) for g in groups])
    b = np.array([np.average(bare[g], weights=size[g]) for g in groups])
    of = np.full(len(lab), -1)
    for g, members in enumerate(groups):
        of[members] = g
    for i in sorted(np.nonzero(of < 0)[0], key=lambda i: -size[i]):
        d = np.linalg.norm(c - lab[i], axis=1) / np.where((b > 0.5) & (bare[i] > 0.5), SAME_SKIN, SAME_MATERIAL)
        k, side, i0, i1 = where[i]
        beside = [j for j, (kj, sj, j0, j1) in enumerate(where) if (kj, sj) == (k, side) and (j1 == i0 or j0 == i1)
                  and of[j] >= 0]
        if d.min() > 1 and beside:
            of[i] = of[min(beside, key=lambda j: np.linalg.norm(lab[j] - lab[i]))]
        else:
            of[i] = d.argmin()
    return of, groups


def read_materials(rgba: np.ndarray, parts: np.ndarray, solid: np.ndarray) -> Materials | None:
    """Materials of the person (everything but hair) from the colours along the outline of each limb.
    solid: the person's mask; where rgba is transparent inside it (hands taken out) the colours are not read."""
    rows = np.nonzero(solid.any(1))[0]
    if len(rows) < 20:
        return None
    height = float(np.ptp(rows) + 1)
    h = max(int(round(WINDOW * height)), 4)
    skip = ndimage.binary_dilation(parts == HAIR_PART, iterations=3) | (rgba[..., 3] < 0.5)
    ts, ids = tracks(solid)
    skin = np.isin(parts, SKIN_PARTS).astype(float)[..., None]
    pieces, where, bare = [], [], []             # (lab, rgb, rows) medians; (track, side, i0, i1); share of skin
    for k, t in enumerate(ts):
        prof = side_profiles(t, rgba[..., :3], skip)
        skins = side_profiles(t, np.repeat(skin, 3, 2), skip)[..., 0]
        for side in (0, 1):
            ok = np.isfinite(prof[side, :, 0])
            if not ok.any():
                continue
            near = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)[0]
            rgb = prof[side][near]
            lab = to_lab(rgb)
            cuts = [0, *borders(lab, h), len(lab)]
            for i0, i1 in zip(cuts[:-1], cuts[1:], strict=True):
                pieces.append((np.median(lab[i0:i1], 0), np.median(rgb[i0:i1], 0), i1 - i0))
                where.append((k, side, i0, i1))
                bare.append(skins[side][near][i0:i1].mean())
    if not pieces:
        return None
    tint = np.array([q[1] / (q[1].sum() + 0.02) for q in pieces])
    of, groups = group_pieces(np.array([q[0] for q in pieces]), np.array([q[2] for q in pieces], float),
                              np.array(bare), tint, where, 2 * h)
    size = np.array([q[2] for q in pieces], float)
    colour = np.array([np.average([pieces[i][1] for i in g], axis=0, weights=size[g]) for g in groups])
    is_skin = np.array([np.average(np.array(bare)[g], weights=size[g]) > 0.5 for g in groups])
    mat = [np.full((2, len(t.a)), -1) for t in ts]
    for (k, side, i0, i1), g in zip(where, of, strict=True):
        mat[k][side, i0:i1] = g
    # tracks (or sides) that are all hair take the nearest material of the photo
    big = int(np.bincount(of, weights=size).argmax())
    for k in range(len(ts)):
        for side in (0, 1):
            if (mat[k][side] < 0).all():
                other = mat[k][1 - side]
                mat[k][side] = np.where(other >= 0, other, big)
    _, (iy, ix) = ndimage.distance_transform_edt(ids < 0, return_indices=True)
    return Materials(colour, is_skin, mat, ts, ids[iy, ix], height)


def shown_near(mats: Materials, y: np.ndarray, reach: float = 0.04) -> np.ndarray:
    """(points, K): material K is on some outline within `reach` body heights of pixel row y. Where two colours
    meet, the mix can look like a third material worn elsewhere."""
    H = mats.ids.shape[0]
    on = np.zeros((H, len(mats.colour)), bool)
    for t, r in zip(mats.tracks, mats.rows, strict=True):
        at = np.arange(t.y0, t.y0 + len(t.a))
        on[at, r[0]] = on[at, r[1]] = True
    on = ndimage.maximum_filter1d(on, 2 * int(reach * mats.height) + 1, axis=0)
    return on[np.round(y).astype(int).clip(0, H - 1)]


def crease_graph(mesh: trimesh.Trimesh) -> sp.csr_matrix:
    """Vertex graph with edge lengths, longer next to concave creases (a hem, where a ponytail meets the neck,
    where hair lies on a shoulder): shortest paths then stay on one garment as long as they can."""
    n = len(mesh.vertices)
    conc = np.zeros(n)
    ang = np.where(mesh.face_adjacency_convex, 0.0, mesh.face_adjacency_angles)
    for c in (0, 1):
        np.maximum.at(conc, mesh.face_adjacency_edges[:, c], ang)
    conc = ((conc - CREASE_ANGLE[0]) / (CREASE_ANGLE[1] - CREASE_ANGLE[0])).clip(0, 1)
    e = mesh.edges_unique
    w = np.linalg.norm(mesh.vertices[e[:, 0]] - mesh.vertices[e[:, 1]], axis=1) + 1e-9
    w = w * (1 + CREASE_COST * (conc[e[:, 0]] + conc[e[:, 1]]) / 2)
    return sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()


def spread(graph: sp.csr_matrix, seeds: np.ndarray) -> np.ndarray:
    """Labels for all vertices: each takes the label of the nearest seed (seeds: -1 = undecided)."""
    groups = np.unique(seeds[seeds >= 0])
    if not len(groups):
        return seeds.copy()
    d = np.array([dijkstra(graph, directed=False, indices=np.nonzero(seeds == g)[0], min_only=True) for g in groups])
    out = np.where(np.isfinite(d.min(0)), groups[d.argmin(0)], groups[0])
    return np.where(seeds >= 0, seeds, out)


def neighbour_mean(mesh: trimesh.Trimesh, x: np.ndarray, rounds: int) -> np.ndarray:
    n = len(mesh.vertices)
    e = mesh.edges_unique
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(rounds):
        x = 0.5 * x + 0.5 * (A @ x)
    return x


def shade_offsets(mesh: trimesh.Trimesh, offset: np.ndarray, known: np.ndarray, reach: float) -> np.ndarray:
    """Offsets (n, 3) given on `known` vertices, fading to zero `reach` metres away from them along the surface."""
    n = len(mesh.vertices)
    e = mesh.edges_unique
    length = np.linalg.norm(mesh.vertices[e[:, 0]] - mesh.vertices[e[:, 1]], axis=1)
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    fade = deg * (np.median(length) / reach) ** 2
    u, k = np.nonzero(~known)[0], np.nonzero(known)[0]
    out = np.where(known[:, None], offset, 0.0)
    if len(u) and len(k):
        L = sp.diags(deg + fade) - A
        out[u] = splu(L[u][:, u].tocsc()).solve(np.asarray(A[u][:, k] @ offset[k]))
    return out


def strands(P: np.ndarray, axis: tuple[float, float], amount: float, seed: int = 0) -> np.ndarray:
    """Brightness factors for hair at points P: fine strands that run down from the crown (constant along the
    angle about the head's vertical `axis` (x, z)), wandering a little and coming and going down their length."""
    rng = np.random.default_rng(seed)
    phi = np.arctan2(P[:, 0] - axis[0], P[:, 2] - axis[1]) / (2 * np.pi) + 0.5
    y = P[:, 1]
    # slow waves shared by neighbouring strands
    phi = phi + 0.0015 * np.sin(2 * np.pi * (y / 0.11 + 3 * phi)) + 0.0006 * np.sin(2 * np.pi * (y / 0.043 + 7 * phi))
    out = np.zeros(len(P))
    for cells, gain in ((48, 0.55), (110, 0.6), (260, 0.55)):
        table = rng.standard_normal((cells, 64))
        table = ndimage.gaussian_filter1d(table, 1.0, axis=1, mode="wrap")
        table /= table.std()
        gx = (phi % 1.0) * cells
        gy = (y / 0.05) % 64                                                   # a strand changes over ~5 cm
        x0, y0 = np.floor(gx).astype(int), np.floor(gy).astype(int)
        fx, fy = gx - x0, gy - y0
        fx = fx * fx * (3 - 2 * fx)
        a = table[x0 % cells, y0 % 64] * (1 - fy) + table[x0 % cells, (y0 + 1) % 64] * fy
        b = table[(x0 + 1) % cells, y0 % 64] * (1 - fy) + table[(x0 + 1) % cells, (y0 + 1) % 64] * fy
        out += gain * (a * (1 - fx) + b * fx)
    r = np.hypot(P[:, 0] - axis[0], P[:, 2] - axis[1])
    amount = 0.7 * amount * (r / 0.06).clip(0, 1) ** 2            # calm where they all meet, on the crown
    return np.exp(amount * out.clip(-2.5, 2.5))


def hair_contrast(rgb: np.ndarray, hair: np.ndarray) -> float:
    """Spread of log brightness between neighbouring strands in the photo's hair (0.04-0.16)."""
    inner = ndimage.binary_erosion(hair, iterations=3)
    if inner.sum() < 100:
        return 0.08
    lum = np.log(np.maximum(rgb @ [0.2126, 0.7152, 0.0722], 0.02))
    size = max(np.sqrt(hair.sum()) * 0.04, 1.5)
    w = ndimage.gaussian_filter(hair.astype(float), size)
    fine = lum - ndimage.gaussian_filter(np.where(hair, lum, 0.0), size) / np.maximum(w, 1e-3)
    return float(np.clip(1.4826 * np.median(np.abs(fine[inner] - np.median(fine[inner]))), 0.04, 0.16))
