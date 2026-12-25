"""The face's outline from the front. The fitted head follows the photo's jaw line to a millimetre, but the statue's own
cheeks stood out 3-6 mm past it on both sides, and every face looked square."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..prep.face import FACE_OVAL
from .fit import sstep

FOREHEAD, CHIN, EAR_L, EAR_R = 10, 152, 234, 454
MARGIN = 0.0005              # m the skin may stand out past the photo's line ...
LEFT = 0.1                   # ... plus this share of what it did
FAR = (0.014, 0.024)         # m past the line: from the second on it is something else (an ear, a neck, a shoulder)
ALONG = 0.012                # m round the skin that moves, over which hair goes along: it tore from the cheek
STRAIGHT = (8.0, 22.0)       # degrees of turn: past the second the photo's line is not the head's outline


def sides(line: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """(rows, 2): the closed line's smallest and largest x at each height, NaN where it is not."""
    a, b = line, np.roll(line, -1, 0)
    out = np.full((len(rows), 2), np.nan)
    for i, y in enumerate(rows):
        on = (a[:, 1] - y) * (b[:, 1] - y) < 0
        if on.sum() >= 2:
            x = a[on, 0] + (y - a[on, 1]) / (b[on, 1] - a[on, 1]) * (b[on, 0] - a[on, 0])
            out[i] = x.min(), x.max()
    return out


def pull_in(V: np.ndarray, skin: np.ndarray, photo: np.ndarray, L: np.ndarray, yaw: float = 0.0) -> np.ndarray:
    """The statue's vertices with its skin beside the face drawn in to the photo's outline. skin: (n,) 0-1; photo:
    (478, 2) the photo's landmarks in metres; L: the head's, (478, 3). Ears and everything behind them stay."""
    V = np.asarray(V, float)
    trust = 1 - float(sstep(*STRAIGHT, abs(yaw)))
    top, low = photo[FOREHEAD, 1], photo[CHIN, 1]
    if trust <= 0 or not np.isfinite(L[[EAR_L, EAR_R]]).all() or top - low < 0.05:
        return V
    rows = np.linspace(low, top, 80)[2:-2]
    line = sides(photo[FACE_OVAL], rows)
    good = np.isfinite(line).all(1)
    if good.sum() < 40:
        return V
    y, up = V[:, 1], (V[:, 1] - low) / (top - low)
    # where the line runs flat, at the chin and the top of the forehead, a hair up is much sideways
    fade = sstep(0.05, 0.15, up) * (1 - sstep(0.75, 0.92, up)) * trust * skin
    out = V.copy()
    for k, sign, ear in ((0, -1, L[EAR_L]), (1, 1, L[EAR_R])):
        edge = np.interp(y, rows[good], line[good, k])
        over = sign * (V[:, 0] - edge) - MARGIN
        here = (over > 0) * fade * (1 - sstep(*FAR, over)) * sstep(ear[2] - 0.035, ear[2] - 0.015, V[:, 2])
        out[:, 0] -= sign * (1 - LEFT) * over * here
    return drag(V, out, 1 - skin)


def drag(V: np.ndarray, out: np.ndarray, free: np.ndarray) -> np.ndarray:
    """`out` with what lies within ALONG of a vertex that moved following it, less the further off it is. free: (n,)
    0-1, how much of a vertex may (hair may; the throat's skin lies on the template's and must stay there)."""
    move = out - V
    size = np.linalg.norm(move, axis=1)
    went = size > 1e-5
    if not went.any():
        return out
    d, j = cKDTree(V[went]).query(V, k=min(12, int(went.sum())), distance_upper_bound=ALONG)
    d, j = d.reshape(len(V), -1), j.reshape(len(V), -1)
    near = np.isfinite(d)
    w = np.where(near, np.exp(-0.5 * (np.where(near, d, 0) / (ALONG / 4)) ** 2), 0.0) + 1e-12 * near
    lead = np.r_[move[went], np.zeros((1, 3))][j]
    follow = (w[..., None] * lead).sum(1) / np.maximum(w.sum(1), 1e-15)[:, None]
    follow *= (free * (1 - sstep(0.0, ALONG, np.where(near[:, 0], d[:, 0], ALONG))))[:, None]
    more = np.linalg.norm(follow, axis=1) > size
    out[more] = V[more] + follow[more]
    return out
