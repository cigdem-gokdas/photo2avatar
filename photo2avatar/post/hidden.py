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
SAME_CLOTH_LIGHT = 0.55      # one garment's darker side has at least this share of its brighter side's light
STRAND_REACH = 0.04          # of the body's height round the labelled hair where its colour is still hair ...
STRAND_COLOUR = 14.0         # ... within this Lab distance
HAIR_LIGHT = 14.0            # hair at the hairline lighter or darker than its own colour by more is mixed with skin
SEED_MARGIN = 0.97           # row vote needed to fix a point's material; closer to a border the surface decides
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
    arms: list = field(default_factory=list)     # (pixels, half width) of each forearm
    hands: np.ndarray | None = None              # the hands' pixels; ids there is the body behind them
    behind: np.ndarray | None = None             # ids with the body behind the forearms too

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


def join_lighting(groups: list, lab: np.ndarray, size: np.ndarray, tint: np.ndarray, where: list) -> dict[int, int]:
    """{group: the group it belongs to} for groups that are only a larger group's cloth in odd light: the inside
    of an arm in deep shadow (the same tint, darker), a shoulder in a rim light (lighter, with less colour). They
    show on one outline while the other outline of the same rows shows the larger group."""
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

    out = {}
    for i, g in enumerate(groups):
        for j, big in enumerate(groups):
            if i == j or rows[i] > ODD_SHARE * rows[j] or opposite(g, big) < 0.5 * rows[i]:
                continue
            a, b = mean(lab, g), mean(lab, big)
            shadow = a[0] < b[0] and np.linalg.norm(mean(tint, g) - mean(tint, big)) < SHADOW_TINT
            glare = a[0] > b[0] and np.linalg.norm(a[1:]) < np.linalg.norm(b[1:])
            if shadow or glare:
                out[i] = j
                break
    return out


def two_sides(pieces: np.ndarray, rgb: np.ndarray, size: np.ndarray, bare: np.ndarray, tint: np.ndarray,
              where: list) -> list[list[int]]:
    """The pieces in groups to start from: light from one side (a window, the sun) makes the two outlines of one
    garment differ in brightness, not in tint, so such a pair at the same rows is one material."""
    groups = [[int(i)] for i in pieces]
    lum = rgb.sum(1)
    for i in pieces:
        for j in pieces:
            (k, side, i0, i1), (kj, sj, j0, j1) = where[i], where[j]
            if side != 0 or (kj, sj) != (k, 1) or max(bare[i], bare[j]) > 0.5:
                continue
            both = min(i1, j1) - max(i0, j0)
            if both < 0.5 * min(size[i], size[j]) or np.linalg.norm(tint[i] - tint[j]) > SHADOW_TINT:
                continue
            if min(lum[i], lum[j]) < SAME_CLOTH_LIGHT * max(lum[i], lum[j]):
                continue
            a, b = (next(g for g in groups if x in g) for x in (i, j))
            if a is not b:
                a += b
                groups.remove(b)
    return groups


def group_pieces(lab: np.ndarray, rgb: np.ndarray, size: np.ndarray, bare: np.ndarray, tint: np.ndarray,
                 where: list, least: int) -> tuple[np.ndarray, list[list[int]]]:
    """Material index of each piece and the pieces that define each material. Pieces of at least `least` rows
    are grouped by colour, the closest pair first. A shorter one (a fold's shadow, the first rows under an
    armpit) joins the material it looks like, or else the piece next to it on the same outline; cloth never
    joins skin while there is another cloth."""
    long = np.nonzero(size >= min(least, size.max()))[0]
    groups = two_sides(long, rgb, size, bare, tint, where)
    c = np.array([np.average(lab[g], axis=0, weights=size[g]) for g in groups])
    m = np.array([size[g].sum() for g in groups])
    b = np.array([np.average(bare[g], weights=size[g]) for g in groups])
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
    into = join_lighting(groups, lab, size, tint, where)
    kept = [i for i in range(len(groups)) if i not in into]
    of = np.full(len(lab), -1)
    for i, members in enumerate(groups):
        while i in into:                                        # always to a larger one, so this ends
            i = into[i]
        of[members] = kept.index(i)
    groups = [groups[i] for i in kept]
    c = np.array([np.average(lab[g], axis=0, weights=size[g]) for g in groups])
    b = np.array([np.average(bare[g], weights=size[g]) for g in groups])
    for i in sorted(np.nonzero(of < 0)[0], key=lambda i: -size[i]):
        d = np.linalg.norm(c - lab[i], axis=1) / np.where((b > 0.5) & (bare[i] > 0.5), SAME_SKIN, SAME_MATERIAL)
        alike = (b > 0.5) == (bare[i] > 0.5)
        if alike.any():
            d = np.where(alike, d, np.inf)
        k, side, i0, i1 = where[i]
        beside = [j for j, (kj, sj, j0, j1) in enumerate(where) if (kj, sj) == (k, side) and (j1 == i0 or j0 == i1)
                  and of[j] >= 0 and np.isfinite(d[of[j]])]
        if d.min() > 1 and beside:
            of[i] = of[min(beside, key=lambda j: np.linalg.norm(lab[j] - lab[i]))]
        else:
            of[i] = d.argmin()
    return of, groups


HAND_FROM = 0.14             # of the forearm's length past the wrist: the hand (replaced later) starts


def part_arms(solid: np.ndarray, pose: dict | None) -> tuple[np.ndarray, list, np.ndarray]:
    """(the person's mask with a thin cut round each forearm and without the hands, [(forearm's pixels, its half
    width)], the hands' pixels). An arm hanging against the body is one stretch with it in the photo's rows, and
    its cuff took the colour of the skirt beside it."""
    hands = np.zeros(solid.shape, bool)
    if not pose:
        return solid, [], hands
    out, arms = solid.copy(), []
    H, W = solid.shape
    yy, xx = np.mgrid[0:H, 0:W]
    for side in ("left", "right"):
        e, w, i = (pose.get(f"{side}_{k}") for k in ("elbow", "wrist", "index"))
        if not e or not w or min(e[2], w[2]) < 0.5:
            continue
        e, w = np.array(e[:2]), np.array(w[:2])
        n = max(float(np.linalg.norm(w - e)), 1.0)
        # the forearm's half width where it hangs free
        half = []
        for f in np.linspace(0, 0.9, 19):
            x, y = np.round(e + f * (w - e)).astype(int)
            if not (0 <= y < H and 0 <= x < W and solid[y, x]):
                continue
            a = x - int(np.argmin(solid[y, :x + 1][::-1])) if not solid[y, :x + 1].all() else 0
            b = x + int(np.argmin(solid[y, x:])) if not solid[y, x:].all() else W
            if b - a < 0.6 * n:
                half.append((b - a) / 2)
        r = 1.15 * float(np.median(half)) if half else 0.2 * n
        end = w + 0.75 * (w - e) if not i else np.array(i[:2]) + 0.9 * (np.array(i[:2]) - w)
        d = []
        for a, b in ((e, w), (w, end)):
            ab = b - a
            t = (((xx - a[0]) * ab[0] + (yy - a[1]) * ab[1]) / max(float(ab @ ab), 1.0)).clip(0, 1)
            d.append(np.hypot(xx - a[0] - t * ab[0], yy - a[1] - t * ab[1]))
        # the arm's own end reaches a little past the wrist, under the new hand
        past = (xx - w[0]) * (w - e)[0] + (yy - w[1]) * (w - e)[1] > HAND_FROM * n * n
        hand = (d[1] < max(r, 0.24 * n) + 2.5) & past
        out[(d[0] > r) & (d[0] < r + 2.5) & ~past & (yy > e[1] + 0.15 * (w[1] - e[1]))] = False
        out[hand] = False
        hands |= hand
        arms.append(((d[0] <= r) & ~past & solid, r))
    return out, arms, hands


SPOT_HEIGHT = 0.05           # share of the person's height up to which an odd spot on the outline is mended
SPOT_STEP = 7.0              # how far (Lab, light down-weighted) its colour is from the cloth's


def mend_outline(rgba: np.ndarray, parts: np.ndarray, solid: np.ndarray, pose: dict | None = None) -> np.ndarray:
    """Copy of the photo without small odd spots on the outline of plain cloth (a tear, something behind that
    the cut-out took along): the statue's side stretches whatever lies on the outline into a large patch."""
    mats = read_materials(rgba, parts, solid, pose)
    if mats is None:
        return rgba
    out = rgba
    lab = to_lab(rgba[..., :3])
    person = rgba[..., 3] > 0.5
    depth = ndimage.distance_transform_edt(solid)
    tall = SPOT_HEIGHT * mats.height
    for t, rows in zip(mats.tracks, mats.rows, strict=True):
        n = len(t.a)
        if n < tall:
            continue
        rows = rows.copy()                                      # a short run between two of the same is a spot
        for r in rows:
            cuts = [0, *(np.nonzero(np.diff(r))[0] + 1), n]
            for i0, i1 in zip(cuts[1:-2], cuts[2:-1], strict=True):
                if i1 - i0 < tall and r[i0 - 1] == r[i1]:
                    r[i0:i1] = r[i0 - 1]
        mask, goal = np.zeros(person.shape, bool), np.zeros(person.shape, int)
        for i, (a, b) in enumerate(zip(t.a, t.b, strict=True)):
            m = (a + b) // 2
            mask[t.y0 + i, a:b] = True
            goal[t.y0 + i, a:m], goal[t.y0 + i, m:b] = rows[0, i], rows[1, i]
        ref = to_lab(mats.colour)[goal]
        gap = np.linalg.norm(lab - ref, axis=2)
        cloth = mask & person & ~mats.skin[goal] & (parts != HAIR_PART)
        for g in np.unique(goal[cloth]):
            of = cloth & (goal == g)
            if of.sum() < 200 or np.percentile(gap[of], 70) > 0.6 * SPOT_STEP:
                continue                                        # striped or printed cloth
            spots, count = ndimage.label(of & (gap > SPOT_STEP) & (depth > 1.5))
            for k, box in enumerate(ndimage.find_objects(spots)):
                spot = spots[box] == k + 1
                ys, xs = box
                across = t.b[ys.start - t.y0] - t.a[ys.start - t.y0]
                if spot.sum() < 6 or max(spot.shape) > tall or depth[box][spot].min() > 4:
                    continue
                if spot.shape[1] > 0.6 * across:                # a band round the limb belongs there
                    continue
                y0, y1 = max(ys.start - t.y0 - int(tall / 2), 0), min(ys.stop - t.y0 + int(tall / 2), n)
                left = (xs.start + xs.stop) / 2 < (t.a[ys.start - t.y0] + t.b[ys.start - t.y0]) / 2
                if (rows[0 if left else 1, y0:y1] != g).any() or y0 == 0 or y1 == n:
                    continue                                    # next to another garment: its edge
                if out is rgba:
                    out = rgba.copy()
                hole = np.zeros(person.shape, bool)
                hole[box] = spot
                hole = ndimage.binary_dilation(hole, iterations=3) & mask
                good = of & ~hole & (gap < SPOT_STEP) & (depth > 2)
                _, (iy, ix) = ndimage.distance_transform_edt(~good, return_indices=True)
                out[hole, :3] = rgba[iy[hole], ix[hole], :3]
    return out


STRIPE_SHARE = 0.55          # of a patch's contrast that must run straight down for it to count as striped
STRIPE_CONTRAST = 0.05       # least spread of brightness between the stripes
STRIPE_REPEAT = 0.5          # least correlation of the stripes with themselves one repeat further


def sleeves_up(ts: list[Track], ids: np.ndarray) -> tuple[list[Track], np.ndarray]:
    """Tracks for a pattern that runs down a garment: where a stretch splits into torso and arms, these go on
    upwards through it, the torso as wide as at the armpits and the arms outside it, so that the pattern does
    not start afresh at the armpits but meets the sleeves in a line up to the shoulder."""
    ts = [Track(t.y0, list(t.a), list(t.b)) for t in ts]
    ids = ids.copy()
    least = 0.05 * (max(t.y0 + len(t.a) for t in ts) - min(t.y0 for t in ts))      # not the tips of a shoe
    for u in sorted(range(len(ts)), key=lambda k: -(ts[k].y0 + len(ts[k].a))):
        top = ts[u]
        end = top.y0 + len(top.a)
        kids = [k for k, t in enumerate(ts) if k != u and len(t.a) > least and t.y0 == end and t.a[0] < top.b[-1]
                and t.b[0] > top.a[-1]]
        if not 2 <= len(kids) <= 3:
            continue
        width = [ts[k].b[0] - ts[k].a[0] for k in kids]
        body = kids[int(np.argmax(width))]
        if any(1.8 * w > max(width) for k, w in zip(kids, width, strict=True) if k != body):
            continue                                            # two legs, not a torso and its arms
        a0, b0 = ts[body].a[0], ts[body].b[0]
        whole = ids == u
        xx = np.arange(ids.shape[1])[None]
        for k in kids:
            left = ts[k].b[0] <= a0
            if k == body:
                ids[whole & (xx >= a0) & (xx < b0)] = k
                more = [(max(a, a0), min(b, b0)) for a, b in zip(top.a, top.b, strict=True)]
            else:
                ids[whole & ((xx < a0) if left else (xx >= b0))] = k
                more = [(a, a0) if left else (b0, b) for a, b in zip(top.a, top.b, strict=True)]
            more = [(a, max(b, a + 1)) for a, b in more]
            ts[k] = Track(top.y0, [a for a, _ in more] + ts[k].a, [b for _, b in more] + ts[k].b)
        for k in range(len(ts)):                                # an outer side without an arm
            if k == u:
                ids[ids == u] = body
        ts[u] = Track(end)
    return ts, ids


@dataclass
class Stripes:
    """Vertical stripes of a garment: one repeat's colours relative to the garment's plain colour."""
    profile: np.ndarray          # (samples, 3)
    period: float                # pixels

    def at(self, P: np.ndarray, N: np.ndarray, mesh: trimesh.Trimesh, proj, mats: Materials, vc: np.ndarray,
           known: np.ndarray) -> np.ndarray:
        """(points, 3) colour offsets at surface points: the stripes go on round each limb about its own axis,
        with a whole number of repeats, shifted to meet the ones the photo shows at the front."""
        V = np.asarray(mesh.vertices)
        limbs, ids = sleeves_up(mats.tracks, mats.ids)
        H, W = ids.shape

        def place(Q):
            uv = proj.px(Q)
            iy, ix = np.round(uv[:, 1]).astype(int).clip(0, H - 1), np.round(uv[:, 0]).astype(int).clip(0, W - 1)
            return uv, ids[iy, ix]

        uvV, limbV = place(V)
        uvP, limbP = place(P)
        scale = np.ptp(uvV[:, 0]) / max(np.ptp(V[:, 0]), 1e-6)       # pixels per metre
        out = np.zeros((len(P), 3))
        lum = np.array([0.2126, 0.7152, 0.0722])
        m = len(self.profile)
        for k in np.unique(limbP):
            t = limbs[k]
            a, b = np.array(t.a, float), np.array(t.b, float)
            soft = max(0.02 * mats.height, 1.0)
            mid = ndimage.gaussian_filter1d((a + b) / 2, soft, mode="nearest")
            of = limbV == k
            if of.sum() < 30:
                continue
            rows = (uvV[of, 1] - t.y0).clip(0, len(a) - 1)
            # depth of the axis and half the depth, by height
            grid = np.linspace(0, len(a) - 1, max(int(len(a) / soft), 2))
            mid_z, half_z = np.zeros(len(grid)), np.zeros(len(grid))
            for g, y in enumerate(grid):
                z = V[of, 2][np.argsort(np.abs(rows - y))[:max(30, int(of.sum() / len(grid)))]]
                lo, hi = np.percentile(z, [3, 97])
                mid_z[g], half_z[g] = (lo + hi) / 2, max((hi - lo) / 2, 1e-3)
            half_x = float(np.median(b - a)) / 2 / scale
            hz = float(np.median(half_z))
            # arc length round an ellipse of the limb's width and depth, so repeats keep their width
            ang = np.linspace(-np.pi, np.pi, 721)
            step = np.hypot(half_x * np.cos(ang), hz * np.sin(ang))
            arc = np.r_[0, np.cumsum((step[1:] + step[:-1]) / 2)]
            count = max(round(float(arc[-1]) * (ang[1] - ang[0]) * scale / self.period), 1)
            arc = arc / arc[-1]

            def turn(Q, uv, t=t, mid=mid, grid=grid, mid_z=mid_z, half_z=half_z, a=a, b=b, arc=arc, ang=ang):
                y = (uv[:, 1] - t.y0).clip(0, len(mid) - 1)
                i = y.astype(int)
                dx = (uv[:, 0] - mid[i]) / np.maximum((b - a)[i] / 2, 1)
                dz = (Q[:, 2] - np.interp(y, grid, mid_z)) / np.interp(y, grid, half_z)
                return np.interp(np.arctan2(dx, dz), ang, arc)

            near = np.nonzero(of & known & (mesh.vertex_normals[:, 2] < 0.75))[0]
            shift = 0.0
            if len(near) > 40:
                u = turn(V[near], uvV[near]) * count
                seen = vc[near] @ lum
                fits = []
                for q in range(24):
                    x = self.profile[((u + q / 24) % 1 * m).astype(int) % m] @ lum
                    fits.append(float(((x - x.mean()) * (seen - seen.mean())).mean()))
                shift = int(np.argmax(fits)) / 24
            sel = limbP == k
            x = (turn(P[sel], uvP[sel]) * count + shift) % 1 * m
            i, f = x.astype(int) % m, (x % 1)[:, None]
            out[sel] = self.profile[i] * (1 - f) + self.profile[(i + 1) % m] * f
        flat = np.abs(N[:, 1])                                       # a shoulder's top: stripes run over it
        return out * (1 - ((flat - 0.85) / 0.12).clip(0, 1))[:, None]


def find_stripes(rgba: np.ndarray, parts: np.ndarray, mats: Materials) -> dict[int, Stripes]:
    """Garments with vertical stripes, by material index. Only stripes: a print or a logo says nothing about
    the back, but stripes go all the way round."""
    lum = rgba[..., :3] @ np.array([0.2126, 0.7152, 0.0722], rgba.dtype)
    clear = (rgba[..., 3] > 0.9) & ~np.isin(parts, (*SKIN_PARTS, HAIR_PART, 0))
    high = int(0.05 * mats.height)
    best: dict[int, tuple[float, Stripes]] = {}
    for t, rows in zip(mats.tracks, mats.rows, strict=True):
        wide = int(min(0.45 * np.median(np.subtract(t.b, t.a)), 0.25 * mats.height))
        if wide < 40:
            continue
        for i in range(0, len(t.a) - high, max(high // 3, 1)):
            g = rows[0, i]
            if g != rows[1, i] or g != rows[0, i + high] or mats.skin[g]:
                continue
            y = t.y0 + i
            for x in range(t.a[i], t.b[i] - wide, max(wide // 4, 1)):
                if not clear[y:y + high, x:x + wide].all():
                    continue
                patch, L = rgba[y:y + high, x:x + wide, :3], lum[y:y + high, x:x + wide]
                for slant in np.linspace(-0.2, 0.2, 9):              # stripes lean a little with the body
                    off = np.round((np.arange(high) - high / 2) * slant).astype(int)
                    cut = int(np.abs(off).max())
                    col = np.arange(cut, wide - cut)[None] + off[:, None]
                    sheared = np.take_along_axis(L, col, 1)
                    line = sheared.mean(0)
                    line = line - np.polyval(np.polyfit(np.arange(len(line)), line, 2), np.arange(len(line)))
                    share = line.var() / max(sheared.var(), 1e-9)
                    if share < STRIPE_SHARE or line.std() < STRIPE_CONTRAST:
                        continue
                    n = len(line)
                    cor = np.array([np.corrcoef(line[:-s], line[s:])[0, 1] for s in range(4, n // 2)])
                    peaks = [s for s in range(1, len(cor) - 1) if cor[s] >= max(cor[s - 1], cor[s + 1], STRIPE_REPEAT)]
                    if not peaks:
                        continue
                    # the first good repeat, not a multiple of it
                    top = max(cor[s] for s in peaks)
                    s = next(s for s in peaks if cor[s] > 0.85 * top)
                    score = share * cor[s]
                    if g in best and best[g][0] >= score:
                        continue
                    before, at, after = cor[s - 1], cor[s], cor[s + 1]
                    period = s + 4 + 0.5 * (before - after) / min(before - 2 * at + after, -1e-9)
                    rgb = np.take_along_axis(patch, col[..., None], 1).mean(0)
                    m = 48
                    pos = (np.arange(n) / period % 1) * m
                    prof = np.stack([[np.average(rgb[:, ch], weights=np.exp(
                        -(((pos - q + m / 2) % m - m / 2) / (0.35 * m / period)) ** 2) + 1e-9)
                        for q in range(m)] for ch in range(3)], 1)
                    best[g] = score, Stripes(prof - prof.mean(0), float(period))
    return {int(g): s for g, (_, s) in best.items()}


def runs(row: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of the stretches of equal values."""
    cuts = [0, *(np.nonzero(np.diff(row))[0] + 1), len(row)]
    return [(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]


def one_garment(mats: Materials, stripes: dict[int, Stripes]) -> None:
    """Pieces of a striped garment whose outline happens to run along one of its stripes were read as a
    material of their own (a magenta sleeve): give them back to the garment (in place)."""
    short = SPOT_HEIGHT * mats.height
    for g, s in stripes.items():
        span = [(t.y0 + a, t.y0 + b) for t, rows in zip(mats.tracks, mats.rows, strict=True) for r in rows
                for a, b in runs(r) if r[a] == g and b - a > short]
        if not span:
            continue
        top, end = min(a for a, _ in span), max(b for _, b in span)
        own = to_lab((mats.colour[g] + s.profile).clip(0, 1))
        for k in range(len(mats.colour)):
            c = to_lab(mats.colour[k])
            if k == g or mats.skin[k] or np.linalg.norm(own - c, axis=1).min() > SAME_MATERIAL or np.linalg.norm(
                    to_lab(mats.colour[g]) - c) > 3 * SAME_MATERIAL:
                continue
            for t, rows in zip(mats.tracks, mats.rows, strict=True):
                old = rows.copy()
                wide = np.median(np.subtract(t.b, t.a)) > 0.1 * mats.height if t.a else False
                for side, r in enumerate(rows):
                    for a, b in runs(old[side]):
                        # only as low as the garment: not black socks too
                        if old[side, a] != k or t.y0 + a < top or t.y0 + b > end:
                            continue
                        if wide and b - a > short and (old[1 - side, a:b] == k).mean() > 0.5:
                            continue                            # both sides of the body: a skirt, trousers
                        # its shadow just under the hem lies on the garment below
                        under = a > 0 and b < len(r) and old[side, a - 1] == g and b - a < short
                        r[a:b] = old[side, b] if under else g


def hair_and_strands(rgba: np.ndarray, parts: np.ndarray, height: float) -> np.ndarray:
    """The hair's pixels and those of its colour close by: the part labels end a little inside long hair, and the
    rest of it on the outline was read as a dark garment."""
    hair = parts == HAIR_PART
    core = hair & (rgba[..., 3] > 0.9)
    if core.sum() < 100:
        return hair
    reach = max(int(STRAND_REACH * height), 1)
    close = ndimage.distance_transform_edt(~hair) <= reach
    lab = to_lab(rgba[close][:, :3])
    out = hair.copy()
    c = to_lab(np.median(rgba[core][:, :3], 0))
    out[close] |= np.linalg.norm((lab - c) / [LIGHT_WEIGHT, 1, 1], axis=1) < STRAND_COLOUR
    return out


def split_arms(ts: list[Track], ids: np.ndarray, mat: list[np.ndarray], skin: np.ndarray) -> None:
    """Rows where a bare arm still touches the body belong to the stretch above, whose outline there is the arm:
    the back got a band of skin across the shirt. Such rows go to the tracks below, each its own (in place)."""
    xx = np.arange(ids.shape[1])
    # the lowest split first: one arm often comes free some rows above the other
    for u in sorted(range(len(ts)), key=lambda k: -(ts[k].y0 + len(ts[k].a))):
        top = ts[u]
        n = len(top.a)
        end = top.y0 + n
        kids = [k for k, t in enumerate(ts) if k != u and t.y0 == end and len(t.a) > 2
                and t.a[0] < top.b[-1] and t.b[0] > top.a[-1]]
        if not 2 <= len(kids) <= 3:
            continue
        kids.sort(key=lambda k: ts[k].a[0])
        body = max(kids, key=lambda k: ts[k].b[0] - ts[k].a[0])
        shirt = np.bincount(mat[body][:, :10].ravel()).argmax()
        if skin[shirt]:
            continue
        for side, k in ((0, kids[0]), (1, kids[-1])):
            if k == body or not skin[mat[k][side, 0]]:
                continue
            x = ts[body].a[0] if side == 0 else ts[body].b[0]
            i = n
            while i > 0 and skin[mat[u][side, i - 1]] and top.y0 + i > end - 0.12 * ids.shape[0]:
                i -= 1
                row = ids[top.y0 + i]
                row[(row == u) & ((xx < x) if side == 0 else (xx >= x))] = k
                mat[u][side, i] = shirt
                if side == 0:
                    ts[k].a.insert(0, top.a[i])
                    ts[k].b.insert(0, x)
                    top.a[i] = x
                else:
                    ts[k].a.insert(0, x)
                    ts[k].b.insert(0, top.b[i])
                    top.b[i] = x
            if i < n:
                ts[k].y0 = top.y0 + i
                mat[k] = np.concatenate([np.repeat(mat[k][:, :1], n - i, 1), mat[k]], 1)


def read_materials(rgba: np.ndarray, parts: np.ndarray, solid: np.ndarray,
                   pose: dict | None = None) -> Materials | None:
    """Materials of the person (everything but hair) from the colours along the outline of each limb.
    solid: the person's mask; where rgba is transparent inside it (hands taken out) the colours are not read."""
    rows = np.nonzero(solid.any(1))[0]
    if len(rows) < 20:
        return None
    height = float(np.ptp(rows) + 1)
    h = max(int(round(WINDOW * height)), 4)
    skip = ndimage.binary_dilation(hair_and_strands(rgba, parts, height), iterations=3) | (rgba[..., 3] < 0.5)
    cut, arms, hands = part_arms(solid, pose)
    ts, ids = tracks(cut)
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
    of, groups = group_pieces(np.array([q[0] for q in pieces]), np.array([q[1] for q in pieces]),
                              np.array([q[2] for q in pieces], float),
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
    split_arms(ts, ids, mat, is_skin)
    _, (iy, ix) = ndimage.distance_transform_edt(ids < 0, return_indices=True)
    whole = behind = ids[iy, ix]
    if hands.any():
        forearm = np.any([a for a, _ in arms], axis=0)
        inside = np.bincount(ids[ids >= 0], weights=forearm[ids >= 0], minlength=len(ts))
        of_arm = inside > 0.5 * np.maximum(np.bincount(ids[ids >= 0], minlength=len(ts)), 1)
        body = (ids >= 0) & ~of_arm[ids.clip(0)]
        if body.any():
            _, (iy, ix) = ndimage.distance_transform_edt(~body, return_indices=True)
            whole = np.where(hands, ids[iy, ix], whole)
            behind = np.where(forearm, ids[iy, ix], whole)
    return Materials(colour, is_skin, mat, ts, whole, height, arms, hands, behind)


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
