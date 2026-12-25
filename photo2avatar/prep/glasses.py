"""Glasses in the photo: the part labels give them in scraps, and the frame was painted on the skin. Here each rim is
traced as one closed line round its eye, to take it off the skin and to build it again as an object of its own."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..post.hidden import to_lab
from .mask import ACCESSORIES

EYES = ((33, 133, 159, 145), (263, 362, 386, 374))       # corners, upper and lower lid: the image's left eye, the right
LIDS = ((33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
        (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466))
ANGLES, RADII = 120, 60
REACH = (0.18, 0.85)         # of the distance between the eyes' middles: where a rim can run, from a lens's middle ...
LOWER = 0.16                 # ... which lies this much below the eye
SEEN_ROUND = 0.2             # share of the angles at which the labels must show a rim
RIM_WIDTH = (0.02, 0.13)     # of the same distance
INNER = 0.4                  # how much an outermost line must be clearer than an innermost one
OFF_SKIN = 0.22              # from the skin's colour towards the frame's: more is frame, its shadow or blurred edge
INWARDS, OUTWARDS = 0.08, 0.2    # of the same distance: how far from its middle line a frame reaches (corners, hinges)
DARK_LENS = 0.5              # labelled share of the eye's own place from which the lens hides it


@dataclass
class Glasses:
    rims: list[np.ndarray]           # two (ANGLES, 2) middle lines in pixels, by angle from the eye's middle
    widths: list[np.ndarray]         # (ANGLES,) the rim's width in pixels
    colour: np.ndarray               # rgb 0-1
    hides_eyes: bool                 # sunglasses: what lies under them is not in the photo
    mask: np.ndarray | None = None   # (H, W) bool, every pixel of the frame
    bridge: np.ndarray | None = None  # (n, 2) its middle line between the rims, and the width there
    bridge_width: float = 0.0
    dirty: np.ndarray | None = None  # (H, W) bool, pixels off the skin's colour: they do not run on under the frame

    def to_dict(self) -> dict:
        return {"rims": [r.round(2).tolist() for r in self.rims], "widths": [w.round(2).tolist() for w in self.widths],
                "colour": [round(float(c), 4) for c in self.colour], "bridge": self.bridge.round(2).tolist(),
                "bridge_width": round(float(self.bridge_width), 2)}


def _round(v: np.ndarray, waves: int = 9) -> np.ndarray:
    """Values round a closed line without what is finer than `waves` turns: a frame is smooth, pixels are not."""
    f = np.fft.rfft(v)
    f[1:] *= np.exp(-0.5 * (np.arange(1, len(f)) / waves) ** 4)
    return np.fft.irfft(f, len(v))


def _trace(score: np.ndarray, step: int = 1) -> np.ndarray:
    """(angles, radii) scores -> the best closed line, one radius per angle, moving at most `step` between two."""
    n, m = score.shape
    twice = np.r_[score, score, score]                   # round three times: the middle turn closes on itself
    best, back = twice[0].copy(), np.zeros((3 * n, m), int)
    move = np.arange(-step, step + 1)
    for i in range(1, 3 * n):
        j = (np.arange(m)[:, None] + move).clip(0, m - 1)
        v = best[j] - 0.12 * np.abs(move)
        k = v.argmax(1)
        back[i], best = j[np.arange(m), k], v[np.arange(m), k] + twice[i]
    r = np.zeros(3 * n, int)
    r[-1] = best.argmax()
    for i in range(3 * n - 1, 0, -1):
        r[i - 1] = back[i][r[i]]
    return r[n:2 * n]


def find_glasses(rgb: np.ndarray, parts: np.ndarray, landmarks: np.ndarray) -> Glasses | None:
    """rgb: (H, W, 3) 0-1; parts: labels; landmarks: pixels. None without glasses."""
    mid = np.array([landmarks[list(e), :2].mean(0) for e in EYES])
    apart = float(np.linalg.norm(mid[1] - mid[0]))
    if apart < 16:
        return None
    eyes = mid.copy()
    along = (mid[1] - mid[0]) / apart
    mid = mid + LOWER * apart * np.array([-along[1], along[0]]) * (1 if along[0] > 0 else -1)
    worn = parts == ACCESSORIES
    y, x = np.mgrid[:parts.shape[0], :parts.shape[1]]
    band = np.minimum(*(np.hypot(x - m[0], y - m[1]) for m in mid)) < REACH[1] * apart
    band &= np.abs(y - mid[:, 1].mean()) < 0.75 * apart
    worn = worn & band
    if worn.sum() < 0.004 * apart ** 2:
        return None
    lab = to_lab(rgb)
    ink = np.median(lab[worn], 0)
    skin = np.median(lab[band & (parts == 3)], 0) if (band & (parts == 3)).any() else ink + 50
    sure = np.exp(-0.5 * (np.linalg.norm(lab - ink, axis=-1) / max(0.3 * np.linalg.norm(skin - ink), 4)) ** 2)
    for e in eyes:                                       # iris and lashes
        sure[(np.hypot((x - e[0]) / 1.5, y - e[1]) < 0.12 * apart) & ~worn] = 0
    near = ndimage.gaussian_filter(worn.astype(float), 0.02 * apart)
    score = sure + 1.2 * near / max(near.max(), 1e-6)
    score[parts == 0] = 0
    way = ink - skin
    near_ink = ((lab - skin) @ way / max(way @ way, 1e-6)).clip(0, 1)
    a = np.arange(ANGLES) * 2 * np.pi / ANGLES
    ray = np.c_[np.cos(a), np.sin(a)]
    r = np.linspace(REACH[0], REACH[1], RADII) * apart
    rims, widths, shown, hidden = [], [], [], []
    for i, m in enumerate(mid):
        at = m + ray[:, None] * r[None, :, None]
        get = lambda f, o=1, at=at: ndimage.map_coordinates(f, [at[..., 1], at[..., 0]], order=o)    # noqa: E731
        s = get(score)
        # a rim ends at the nose: never past the middle between the eyes
        other = mid[1 - i] - m
        past = (at - m) @ other / apart > 0.56 * apart
        s = np.where(past, 0, s) - INNER * np.linspace(0, 1, RADII)     # the brow runs on just outside it
        k = _trace(s)
        k = np.round(ndimage.gaussian_filter1d(ndimage.median_filter(k.astype(float), 5, mode="wrap"), 1.5,
                                               mode="wrap")).astype(int)
        on = get(near_ink) * ~past > 0.5
        w = np.zeros(ANGLES)
        for t in range(ANGLES):
            lo = hi = k[t]
            while lo > 0 and on[t, lo - 1]:
                lo -= 1
            while hi < RADII - 1 and on[t, hi + 1]:
                hi += 1
            w[t] = (hi - lo + 1) * (r[1] - r[0])
            if w[t] < RIM_WIDTH[1] * apart:
                k[t] = (lo + hi) // 2
        k = np.round(ndimage.gaussian_filter1d(ndimage.median_filter(k.astype(float), 5, mode="wrap"), 1.2,
                                               mode="wrap")).astype(int)
        w = _round(ndimage.median_filter(w, 15, mode="wrap"), 4)
        rims.append(m + ray * _round(r[k])[:, None])
        widths.append(w.clip(RIM_WIDTH[0] * apart, RIM_WIDTH[1] * apart))
        labelled = get(ndimage.binary_dilation(worn, iterations=max(1, round(0.03 * apart))).astype(float), 0) > 0
        shown.append(np.mean([labelled[t, max(k[t] - 2, 0):k[t] + 3].any() for t in range(ANGLES)]))
        hidden.append(worn[np.hypot(x - eyes[i][0], y - eyes[i][1]) < 0.18 * apart].mean())
    if min(shown) < SEEN_ROUND:
        return None
    found = Glasses(rims, widths, np.zeros(3), bool(np.mean(hidden) > DARK_LENS))
    found.bridge, found.bridge_width = _bridge(rims, sure, worn, apart)
    found.mask = _frame(found, mid, near_ink, (parts == 1) | (parts == 0), worn, apart, landmarks)
    found.dirty = near_ink > 0.3
    # its colour from the middle of the bars: at their edges, and in thin ones, the skin shines through
    core = found.mask & (near_ink >= np.percentile(near_ink[found.mask], 60))
    found.colour = np.median(rgb[core], 0)
    return found


def _bridge(rims, sure, worn, apart) -> tuple[np.ndarray, float]:
    """The line over the nose: per column between the rims, the middle of what looks most like the frame."""
    a, b = rims[0][rims[0][:, 0].argmax()], rims[1][rims[1][:, 0].argmin()]
    x = np.linspace(a[0], b[0], 9)
    top, low = min(rims[0][:, 1].min(), rims[1][:, 1].min()), max(a[1], b[1]) + 0.05 * apart
    y = np.arange(top, max(low, top + 3))
    s = ndimage.map_coordinates(sure + worn, [np.repeat(y[:, None], 9, 1), np.repeat(x[None], len(y), 0)], order=1)
    s = ndimage.gaussian_filter1d(s, max(0.02 * apart, 0.7), axis=0)
    line = np.full(9, float(y[s.mean(1).argmax()]))
    if s.mean(1).max() > 0.5:
        near = np.abs(y[:, None] - line) < 0.08 * apart
        w = np.where(near, s, 0) ** 2
        line = (w * y[:, None]).sum(0) / np.maximum(w.sum(0), 1e-9)
    width = float(np.median((s > 0.5 * s.max(0)).sum(0)))
    return np.c_[x, ndimage.gaussian_filter1d(line, 1)], float(np.clip(width, *(np.array(RIM_WIDTH) * apart)))


def _frame(g: Glasses, mid, off: np.ndarray, hair: np.ndarray, worn: np.ndarray, apart: float,
           landmarks: np.ndarray) -> np.ndarray:
    """Every pixel of the frame: from the rim's line inwards and outwards as long as the photo is off the skin's colour
    (`off` 0-1 from skin to frame), so a brow above it, past a strip of skin, is left alone, and so is the eye."""
    from PIL import Image, ImageDraw

    shape = off.shape
    im = Image.new("L", shape[::-1], 0)
    d = ImageDraw.Draw(im)
    step = 0.5
    for rim, m in zip(g.rims, mid, strict=True):
        r = np.linalg.norm(rim - m, axis=1)
        ray = (rim - m) / r[:, None]
        ends = np.zeros((ANGLES, 2))
        for k, (sign, most) in enumerate(((-1, INWARDS), (1, OUTWARDS))):
            t = np.arange(0, most * apart, step)
            at = rim[:, None] + sign * ray[:, None] * t[None, :, None]
            c = [at[..., 1], at[..., 0]]
            on = ndimage.map_coordinates(off, c, order=1) > OFF_SKIN
            on &= ndimage.map_coordinates(hair.astype(float), c, order=0) < 0.5
            on[:, :max(1, round(0.02 * apart / step))] = True
            run = np.where(on.all(1), len(t), (~on).argmax(1)) * step
            ends[:, k] = r + sign * ndimage.median_filter(run, 3, mode="wrap")
        for q in range(ANGLES):
            a, b = q - 1, q
            d.polygon([tuple(m + ray[a] * ends[a, 0]), tuple(m + ray[a] * ends[a, 1]), tuple(m + ray[b] * ends[b, 1]),
                       tuple(m + ray[b] * ends[b, 0])], fill=1)
    d.line([tuple(p) for p in g.bridge], fill=1, width=max(1, round(g.bridge_width)))
    out = np.asarray(im) > 0
    # the bridge's whole height: off the skin, joined to it, between the rims
    x = np.arange(shape[1])[None]
    between = (x > g.bridge[0, 0] - 1) & (x < g.bridge[-1, 0] + 1)
    y = np.abs(np.arange(shape[0])[:, None] - np.median(g.bridge[:, 1])) < 0.12 * apart
    out |= ndimage.binary_propagation(out & between & y, mask=(off > OFF_SKIN) & between & y)
    out |= worn & (ndimage.distance_transform_edt(~out) < 0.3 * apart)
    # the hinges' corners, outside the eyes; into the hair only where that is not of the frame's colour itself
    corners = [landmarks[EYES[i][0], :2] for i in (0, 1)]
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    ends = (x < corners[0][0]) | (x > corners[1][0])
    level = np.where(x < g.bridge[0, 0], corners[0][1], corners[1][1])
    ends &= (np.abs(y - level) < 0.2 * apart) & (ndimage.distance_transform_edt(~out) < 0.25 * apart)
    if (hair & ends).any() and np.median(off[hair & ends]) > 0.45:
        ends &= ~hair
    out |= ndimage.binary_propagation(out & ends, mask=(off > 0.45) & ends)
    out = ndimage.binary_dilation(out, iterations=max(1, round(0.02 * apart)))
    im = Image.new("L", shape[::-1], 0)
    for lid in LIDS:
        ImageDraw.Draw(im).polygon([tuple(landmarks[i, :2]) for i in lid], fill=1)
    return out & ~ndimage.binary_dilation(np.asarray(im) > 0, iterations=max(1, round(0.03 * apart)))


def take_off(rgb: np.ndarray, mask: np.ndarray, dirty: np.ndarray | None = None) -> np.ndarray:
    """The photo without the frame: what surrounds it runs on under it, smoothly, with the skin's own grain."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    ys, xs = np.nonzero(mask)
    if not len(ys):
        return rgb
    y0, y1, x0, x1 = max(ys.min() - 3, 0), ys.max() + 4, max(xs.min() - 3, 0), xs.max() + 4
    m, c = mask[y0:y1, x0:x1], rgb[y0:y1, x0:x1].astype(float)
    bad = np.zeros(m.shape, bool) if dirty is None else dirty[y0:y1, x0:x1] & ~m
    n = np.full(m.shape, -1)
    n[m] = np.arange(m.sum())
    iy, ix = np.nonzero(m)
    rows, cols, deg, rhs = [], [], np.zeros(len(iy)), np.zeros((len(iy), 3))
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        jy, jx = iy + dy, ix + dx
        ok = (jy >= 0) & (jy < m.shape[0]) & (jx >= 0) & (jx < m.shape[1])
        clean = ok.copy()
        clean[ok] = ~bad[jy[ok], jx[ok]]
        deg += np.where(clean, 1.0, 0.002 * ok)              # lashes and hair hardly count
        inner = np.zeros(len(iy), bool)
        inner[ok] = m[jy[ok], jx[ok]]
        rows.append(np.nonzero(inner)[0])
        cols.append(n[jy[inner], jx[inner]])
        edge = ok & ~inner
        rhs[edge] += c[jy[edge], jx[edge]] * np.where(clean[edge], 1.0, 0.002)[:, None]
    r, k = np.concatenate(rows), np.concatenate(cols)
    A = sp.diags(deg) - sp.coo_matrix((np.ones(len(r)), (r, k)), shape=(len(iy),) * 2)
    fill = np.column_stack([spsolve(A.tocsc(), rhs[:, j]) for j in range(3)])
    out = rgb.copy()
    out[ys, xs] = fill.clip(0, 1)
    return out
