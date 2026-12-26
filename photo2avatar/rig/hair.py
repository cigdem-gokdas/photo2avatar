"""Hair as an object of its own. The generated statue is one skin over head, hair and clothes: where the photo's border
between hair and skin missed the shape's, the colours ran into each other and the edge looked torn. Here the hair's part
of the statue is evened out into a soft volume, locks are combed over it from the parting down, and the head under it is
the clean template, all skin. The hair keeps its length, its outline and its colours; the single strands are made up."""

from __future__ import annotations

import numpy as np
import trimesh
from PIL import Image
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .fit import graph_laplacian, sstep

SHARE = 0.5                  # a vertex of the statue is hair from this share on
PATCH = 4e-4                 # m2: a smaller patch of something else inside the hair is hair
SEEN = 0.003                 # m: the grid on which is looked up what lies in front
PIECE = 0.03                 # scraps of hair smaller than this share of it are dropped
CRUMB = 1e-3                 # m2: smaller remains of the statue's own skin beside the head go
EVEN_ROUNDS = 40             # of smoothing the volume
UNDER = 0.005                # m the statue's own hair at a border lies under them
SINK = 0.0015                # m the volume lies under the locks
WIDTH = (0.020, 0.036)       # m, a lock's
THICK = 0.0025               # m, a lock's in its middle
LENGTH = (0.16, 0.30)        # m, a lock's; short hair has shorter ones
SHORTEST = 0.035             # m: shorter ones, at a border, are left out
COVER = 5.0                  # how many locks lie over each other
MOST = (1300, 760)           # short and long locks
SLIM = (0.4, 0.4)            # share of thin locks, and how wide they are beside the others
RINGS, SIDES = (8, 14), 5    # points along a short and a long lock, and across: a ribbon, edges on the hair below
DEEP = 0.028                 # m of hair over the skull from which on locks have their full size
TILE = (32, 64)              # texels of one lock, across and along
EDGE = 2.0                   # texels of a tile's border left out
PALETTE = 64                 # texels along each side of the volume's colours
STREAK = 0.13                # how much strands differ in brightness
WAVE = 0.004                 # m a lock swings to the sides ...
LIP = 0.03                   # m the volume's border folds inwards: one looked into the hollow beside the neck
PERIOD = 0.13                # ... over this length
HUG = 0.025                  # m from its border on which short hair closes in on the head
FRONT = 0.002                # m the hair's border lies off the forehead
HAIR = 0.0004                # m, a painted hair at the hairline
ROOTS = 0.0025               # m between the fine locks that start at the hairline
HANG = 0.02                  # m the ends hang on past the volume


def weld(V: np.ndarray, F: np.ndarray, *values: np.ndarray) -> tuple:
    """Vertices at one place become one; values are averaged."""
    _, first, inv = np.unique(np.round(V, 6), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    n = np.bincount(inv)
    out = []
    for v in values:
        s = np.zeros((len(n), *v.shape[1:]))
        np.add.at(s, inv, v)
        out.append(s / n.reshape(-1, *[1] * (v.ndim - 1)))
    G = inv[F]
    G = G[(G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])]
    return V[first], G, *out


def averager(n: int, F: np.ndarray):
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1
    return diags(1 / np.maximum(A.sum(1).A1, 1)) @ A


def true_share(V: np.ndarray, F: np.ndarray, colour: np.ndarray, share: np.ndarray, skin: np.ndarray, chin: float,
               inside: np.ndarray) -> np.ndarray:
    """The share of hair per vertex without what was labelled wrongly: what is much nearer to the skin's colour than to
    the hair's, the top of a shoulder in the colour of the hair beside it, the inside of a hollow neck or shirt, small
    gaps in hair, and scraps. inside: what `hidden` found."""
    inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)[1].ravel()
    V, F, colour, share, inside = weld(V, F, colour, share, inside.astype(float))
    if (share > 0.9).sum() > 50:
        c, skin = np.log(colour + 0.03), np.log(skin + 0.03)
        # the hair's own colour height by height: roots are often darker than the ends
        sure = share > 0.9
        y = V[sure, 1]
        at = np.unique(np.quantile(y, np.linspace(0, 1, 1 + min(8, len(y) // 25))))
        band = np.digitize(y, at[1:-1])
        some = np.unique(band)
        mids = np.array([np.median(c[sure][band == k], 0) for k in some])
        own = np.stack([np.interp(V[:, 1], [np.median(y[band == k]) for k in some], m) for m in mids.T], 1)
        a, b = np.linalg.norm(c - own, axis=1), np.linalg.norm(c - skin, axis=1)
        apart = sstep(0.8, 1.6, np.linalg.norm(own - skin, axis=1))   # dark hair on dark skin: colour cannot tell
        share = share * (1 - apart * sstep(0.35, 0.6, a / (a + b + 1e-9)))
    m = trimesh.Trimesh(V, F, process=False)
    share = share * (1 - sstep(0.45, 0.65, np.asarray(m.vertex_normals)[:, 1]) * sstep(0.02, 0.05, chin - V[:, 1]))
    share = np.where((V[:, 1] < chin) & (inside > 0.5), 0.0, share)
    other = share[F].mean(1) <= SHARE
    if other.any() and not other.all():
        lab = pieces(F[other], len(V))
        share[F[other][np.bincount(lab, m.area_faces[other])[lab] < PATCH]] = 1.0
        G = F[share[F].mean(1) > SHARE]
        lab = pieces(G, len(V))
        share[G[np.bincount(lab)[lab] <= PIECE * len(G)]] = 0.0
    return share[inv]


def hidden(V: np.ndarray, F: np.ndarray, N: np.ndarray, cover: np.ndarray) -> np.ndarray:
    """Vertices that cannot be seen from the side or from above: the inside of a hollow neck or shirt, open at the
    bottom of a bust. cover: points of the head, which closes the hole where the statue's face was."""
    P = np.r_[trimesh.sample.sample_surface(trimesh.Trimesh(V, F, process=False), 150_000, seed=0)[0], cover]
    seen = np.zeros(len(V), bool)
    for d in np.array([(x, y, z) for x in (-1, 0, 1) for y in (0, 1) for z in (-1, 0, 1) if x or y or z], float):
        d /= np.linalg.norm(d)
        side = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
        side /= np.linalg.norm(side)
        plane = np.c_[side, np.cross(d, side)]
        cell = np.floor(np.r_[P, V] @ plane / SEEN).astype(int)
        cell -= cell.min(0)
        cell = cell @ [cell[:, 1].max() + 1, 1]
        first = np.full(cell.max() + 1, -np.inf)
        np.maximum.at(first, cell[:len(P)], P @ d)
        cos = (N @ d).clip(0.4, 1)
        seen |= (N @ d > 0.4) & (V @ d > first[cell[len(P):]] - 1.2 * SEEN * np.sqrt(1 / cos ** 2 - 1) - 0.001)
    return averager(len(V), F) @ seen < 0.5


def pieces(F: np.ndarray, n: int) -> np.ndarray:
    """The number of the connected piece each face belongs to."""
    e = np.r_[F[:, :2], F[:, 1:]]
    return connected_components(coo_matrix((np.ones(len(e)), e.T), shape=(n, n)), directed=False)[1][F[:, 0]]


def volume(V: np.ndarray, F: np.ndarray, colour: np.ndarray, share: np.ndarray) -> trimesh.Trimesh | None:
    """The statue's hair as an even surface of its own, with a colour per vertex that has no strands or glints."""
    V, F, colour, share = weld(V, F, colour, share)
    F = F[share[F].mean(1) > SHARE]
    if len(F) < 200:
        return None
    use, G = np.unique(F, return_inverse=True)
    G = G.reshape(-1, 3)
    X, c = V[use], colour[use]
    A = averager(len(X), G)
    e = np.sort(np.r_[G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]], 1)
    pair, times = np.unique(e, axis=0, return_counts=True)
    rim = np.zeros(len(X), bool)
    rim[pair[times == 1]] = True
    # a rim that zigzags from triangle to triangle becomes a line
    along = pair[times == 1]
    B = coo_matrix((np.ones(2 * len(along)), (np.r_[along[:, 0], along[:, 1]], np.r_[along[:, 1], along[:, 0]])),
                   shape=(len(X), len(X))).tocsr()
    B = diags(1 / np.maximum(B.sum(1).A1, 1)) @ B
    for _ in range(EVEN_ROUNDS):
        for k in (0.6, -0.61):
            step = np.where(rim[:, None], B @ X, A @ X) - X
            X = X + k * step
    d, j = cKDTree(X).query(X, k=min(60, len(X)))
    lum = c.mean(1)[j]
    lo, hi = np.percentile(lum, 20, axis=1)[:, None], np.percentile(lum, 80, axis=1)[:, None]
    w = ((lum >= lo) & (lum <= hi)) + 1e-6
    c = (c[j] * w[..., None]).sum(1) / w.sum(1)[:, None]
    m = trimesh.Trimesh(X, G, process=False)
    # its border's edges, turned as the faces have them
    e = np.r_[G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]
    n = len(X)
    key = np.sort(e, 1) @ [n, 1]
    m.metadata.update(colour=c, rim=rim, border=e[np.isin(key, along @ [n, 1])])
    return m


def hug(m: trimesh.Trimesh, skull: np.ndarray, low: float, back: float, gap: float) -> None:
    """Lay the border of the hair on the head, `gap` off it, above `low` and in front of z = `back`: beside the temples
    one looked into the hollow under it, and over the forehead it stood off like a cap."""
    X, F = np.asarray(m.vertices), np.asarray(m.faces)
    rim = np.unique(m.metadata["border"])
    if not len(rim):
        return
    d, j = cKDTree(skull).query(X)
    w = (1 - sstep(0.0, HUG, cKDTree(X[rim]).query(X)[0])) * sstep(low, low + 0.01, X[:, 1]) \
        * sstep(back, back + 0.02, X[:, 2])
    pull = (skull[j] - X) * (w * np.maximum(d - gap, 0) / np.maximum(d, 1e-9))[:, None]
    mean = averager(len(X), F)
    for _ in range(6):
        pull = mean @ pull
    m.vertices = X + pull


def flow(m: trimesh.Trimesh, crown: np.ndarray, front: float, line: float, long: bool) -> np.ndarray:
    """Unit directions along the surface, from the parting (or the crown of short hair) outwards and down. line: the
    height of the hairline; along it hair runs to the sides, not over the forehead."""
    X, N = np.asarray(m.vertices), np.asarray(m.vertex_normals)
    root = np.repeat(crown[None], len(X), 0)
    if long:                                          # a parting runs from the crown to the forehead
        root[:, 2] = X[:, 2].clip(crown[2], front)
    out = X - root
    out[:, 1] = 0
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 0.01
    top = sstep(0.35, 0.9, N[:, 1])[:, None]
    d = top * out + (1 - 0.7 * top) * [0.0, -1.0, 0.0]
    rim = m.metadata["rim"] & (X[:, 1] > line - 0.02) & (X[:, 2] > crown[2])
    if rim.any():
        far, j = cKDTree(X[rim]).query(X)
        # long hair turns aside well before the forehead: locks that ran into its border ended there, too short to keep
        near = (1 - sstep(*((0.04, 0.10) if long else (0.01, 0.06)), far))[:, None]
        aside = np.sign(X[:, 0] - crown[0])[:, None] * [1.0, 0.0, 0.0] + [0.0, -0.35, -0.5]
        d = d * (1 - near) + near * aside
    A = averager(len(X), np.asarray(m.faces))
    for _ in range(12):
        d = 0.5 * d + 0.5 * (A @ d)
        d -= (d * N).sum(1, keepdims=True) * N
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    return d


def comb(m: trimesh.Trimesh, crown: np.ndarray, front: float, line: float, long: bool, deep: float,
         seed: int = 0) -> dict | None:
    """Locks over the volume m: vertices, faces, uv (0-1 within each lock), lock of each vertex, colours along each.
    deep: m of hair over the skull."""
    rng = np.random.default_rng(seed)
    N, c, rim = np.asarray(m.vertex_normals), m.metadata["colour"], m.metadata["rim"]
    D = flow(m, crown, front, line, long)
    P, face = trimesh.sample.sample_surface(m, 60000, seed=seed)
    tri = np.asarray(m.faces)[face]
    b = trimesh.triangles.points_to_barycentric(np.asarray(m.triangles)[face], P)
    b = np.nan_to_num(b, nan=1 / 3).clip(0, 1)

    def at(v):
        return np.einsum("ij,ijk->ik", b, v[tri])

    Pn, Pd, Pc = at(N), at(D), at(c)
    tree = cKDTree(P)

    def ground(q, facing, k=14):
        """The points of the surface under q, its normals, how far off it is, and the samples used with their weights.
        facing: normals; a thin lock's other side, millimetres away, does not count."""
        off, j = tree.query(q, k=k)
        side = (Pn[j] * facing[..., None, :]).sum(-1)
        w = np.where(side > 0.3, 1 / (off + 0.002), 0.0)
        there = w.sum(-1) > 0
        w = w / np.where(there, w.sum(-1), 1)[..., None]
        nn = np.where(there[..., None], (w[..., None] * Pn[j]).sum(-2), facing)
        nn /= np.linalg.norm(nn, axis=-1, keepdims=True) + 1e-9
        on = np.where(there[..., None], (w[..., None] * P[j]).sum(-2), q)
        h = ((q - on) * nn).sum(-1, keepdims=True)
        return q - h * nn, nn, np.where(there, np.where(side > 0.3, off, np.inf).min(-1), np.inf), (j, w)

    size = float(np.clip(min(np.sqrt(m.area / 0.18), 1.0 if long else deep / DEEP), 0.2, 1))
    width, length = np.array(WIDTH) * max(size, 0.3), np.array(LENGTH) * size
    rings = RINGS[int(size > 0.5)]
    n = int(np.clip(COVER * m.area / (width.mean() * length.mean()), 60, MOST[int(size > 0.5)]))
    # seeds spread evenly: far from the ones there are
    pick = [int(rng.integers(len(P)))]
    dense = 1 + 0.8 * sstep(line - 0.02, line + 0.02, P[:, 1])       # more over the forehead and on the crown
    far = dense * np.linalg.norm(P - P[pick[0]], axis=1)
    for _ in range(n - 1):
        pick.append(int(far.argmax()))
        far = np.minimum(far, dense * np.linalg.norm(P - P[pick[-1]], axis=1))
    p, up = P[pick].copy(), Pn[pick].copy()
    L = rng.uniform(*length, n)
    slim = rng.random(n) < SLIM[0]                    # thin locks on top break up the wide ones
    # hair grows out of the forehead: fine locks start at its border, go back and then turn with the others
    X = np.asarray(m.vertices)
    e = m.metadata["border"]
    e = e[(X[e][:, :, 1].min(1) > line - 0.02) & (X[e][:, :, 2].min(1) > crown[2])]
    root = np.zeros((0, 3))
    if len(e):
        wide = np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1)
        k = rng.choice(len(e), int(np.clip(wide.sum() / ROOTS, 1, 300)), p=wide / wide.sum())
        f = rng.random((len(k), 1))
        root = X[e[k, 0]] * (1 - f) + X[e[k, 1]] * f
        up = np.r_[up, N[e[k, 0]]]
        p = np.r_[p, root]
        L = np.r_[L, rng.uniform(0.6, 1.0, len(k)) * length[0]]
        slim = np.r_[slim, np.ones(len(k), bool)]
    born = np.arange(len(p)) >= n
    n = len(p)
    fine = 4 * rings
    step = (L / fine)[:, None]
    # a lock begins above its seed, so that the parting and the crown are covered as well
    back = (rng.uniform(0, 1.0, n) * ~born * L / rings)[:, None]
    for _ in range(rings):
        _, _, _, (j, wj) = ground(p, up)
        d = (wj[..., None] * Pd[j]).sum(1)
        q, nn, off, _ = ground(p - back * d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9), up)
        there = (off < 0.006)[:, None]
        p, up = np.where(there, q, p), np.where(there, nn, up)
    path, ups, upto, alive = [p], [up], np.zeros(n), np.ones(n, bool)
    for i in range(fine):
        _, _, _, (j, wj) = ground(p, up)
        d = (wj[..., None] * Pd[j]).sum(1)
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        turn = (born * long * (1 - sstep(0.0, 0.03, i * step[:, 0])))[:, None]
        d = d * (1 - turn) + turn * (np.array([0.0, 0.6, -0.8]) - up * (up @ [0.0, 0.6, -0.8])[:, None])
        q, nn, off, _ = ground(p + step * d, up)
        alive &= off < 0.006
        upto[alive] = i + 1
        p = np.where(alive[:, None], q, p + step * d)
        up = np.where(alive[:, None], nn, up)
        path.append(p)
        ups.append(up)
    path, ups = np.stack(path, 1), np.stack(ups, 1)
    low = np.asarray(m.vertices)[rim][:, 1] if rim.any() else np.zeros(1)
    ends = path[np.arange(n), upto.astype(int)]
    hang = long & (upto < fine) & (ends[:, 1] < line - 0.2) & (ends[:, 1] < np.median(low) + 0.1)
    upto = np.where(hang, np.minimum(upto + HANG / step[:, 0], fine), upto)
    ok = upto * step[:, 0] > SHORTEST * size
    path, ups, upto, L, step, slim = path[ok], ups[ok], upto[ok], (upto * step[:, 0])[ok], step[ok], slim[ok]
    n = int(ok.sum())
    if not n:
        return None
    t = np.linspace(0, 1, rings)
    s = upto[:, None] * t
    lo = np.minimum(s.astype(int), fine - 1)
    f = (s - lo)[..., None]
    row = np.arange(n)[:, None]
    R = path[row, lo] * (1 - f) + path[row, lo + 1] * f
    facing = ups[row, lo]
    R[:, 1:-1] = (R[:, :-2] + 2 * R[:, 1:-1] + R[:, 2:]) / 4
    T = np.gradient(R, axis=1)
    T /= np.linalg.norm(T, axis=2, keepdims=True) + 1e-9
    _, nn, _, (j, wj) = ground(R, facing)
    side = np.cross(T, nn)
    side /= np.linalg.norm(side, axis=2, keepdims=True) + 1e-9
    swing = WAVE * size * np.sin(2 * np.pi * (t * L[:, None] / PERIOD + rng.random((n, 1)))) * sstep(0.1, 0.6, t)
    w = rng.uniform(*width, n) * np.where(slim, SLIM[1], 1) * (L / L.max()).clip(0.5, 1) ** 0.5
    w = w[:, None] * (0.5 + 0.5 * sstep(0, 0.25, t)) \
        * (1 - 0.85 * sstep(0.55, 1.0, t))
    a = np.linspace(-1, 1, SIDES)
    Q = R[:, :, None] + (swing[..., None] + a * w[..., None] / 2)[..., None] * side[:, :, None]
    G, gn, off, _ = ground(Q, np.repeat(nn[:, :, None], SIDES, 2))
    G = np.where((off < 0.012)[..., None], G, Q)      # past the end it hangs free
    high = THICK * max(size, 0.35) * (1 - 0.9 * a ** 2) * np.sin(np.pi * (0.04 + 0.92 * t))[None, :, None] ** 0.5
    high = high + ((rng.uniform(0, 0.0012, (n, 1)) + 0.0008 * slim[:, None]) * np.sin(np.pi * t))[..., None] - 0.0008
    V = (G + high[..., None] * gn).reshape(-1, 3)
    k = np.arange(n * rings * SIDES).reshape(n, rings, SIDES)
    a0, a1, b0, b1 = k[:, :-1, :-1], k[:, :-1, 1:], k[:, 1:, :-1], k[:, 1:, 1:]
    F = np.r_[np.stack([a0, a1, b0], -1).reshape(-1, 3), np.stack([a1, b1, b0], -1).reshape(-1, 3)]
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if (fn * gn.reshape(-1, 3)[F[:, 0]]).sum() < 0:
        F = F[:, ::-1]
    uv = np.stack([np.broadcast_to((a + 1) / 2, (n, rings, SIDES)),
                   np.broadcast_to(t[:, None], (n, rings, SIDES))], -1)
    colours = np.where((wj.sum(2) > 0)[..., None], (wj[..., None] * Pc[j]).sum(2), Pc[j[..., 0]])
    colours = colours * (0.86 + 0.18 * sstep(0.0, 0.4, t))[None, :, None] * rng.uniform(0.92, 1.08, (n, 1, 1))
    return {"V": V, "F": F, "uv": uv.reshape(-1, 2), "lock": np.repeat(np.arange(n), rings * SIDES), "colours": colours}


def atlas(locks: dict, columns: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(texture, uv in texels from the top left): a tile per lock, its colours along it and streaks across. A viewer
    reads a little past a tile's edge, so locks of a like colour lie side by side and the edge itself is not used."""
    rng = np.random.default_rng(seed + 1)
    n, rings = locks["colours"].shape[:2]
    w, h = TILE
    per = columns // w
    img = np.zeros((int(np.ceil(n / per)) * h, columns, 3))
    t = np.linspace(0, rings - 1, h)
    lo = np.minimum(t.astype(int), rings - 2)
    f = (t - lo)[:, None]
    tint = np.log((locks["colours"][..., 0] + 0.02) / (locks["colours"][..., 1] + 0.02)).max(1)
    place = np.argsort(np.argsort(tint, kind="stable"), kind="stable")
    for i, c in zip(place, locks["colours"], strict=True):
        col = c[lo] * (1 - f) + c[lo + 1] * f
        s = rng.normal(0, 1, (1, w)) + 0.35 * np.repeat(rng.normal(0, 1, (h // 16, w)), 16, 0)
        s = 1 + STREAK * s
        y, x = i // per * h, i % per * w
        img[y:y + h, x:x + w] = col[:, None] * s[..., None]
    i = place[locks["lock"]]
    at = np.c_[i % per * w, i // per * h] + EDGE + locks["uv"] * [w - 2 * EDGE, h - 2 * EDGE]
    return img.clip(0, 1), at


def palette(colour: np.ndarray, columns: int) -> tuple[np.ndarray, np.ndarray]:
    """(texture, place of each colour in it, in texels) for smooth colours: the two directions they vary most in are the
    texture's. Neighbours on the surface are neighbours in it, or a viewer would take its smallest copy, a blend of
    everything in the texture."""
    mid = colour.mean(0)
    axes = np.linalg.svd(colour - mid, full_matrices=False)[2][:2]
    t = (colour - mid) @ axes.T
    reach = np.abs(t).max() + 1e-6
    g = np.linspace(-1.1, 1.1, PALETTE) * reach
    img = np.tile(mid, (PALETTE, columns, 1))
    img[:, :PALETTE] = mid + g[None, :, None] * axes[0] + g[:, None, None] * axes[1]
    return img.clip(0, 1), 0.5 + (t / (1.1 * reach) + 1) / 2 * (PALETTE - 1)


def dress(shell: trimesh.Trimesh, share: np.ndarray, L: np.ndarray, drop: np.ndarray, skin: np.ndarray,
          skull: np.ndarray, seed: int = 0) -> tuple[trimesh.Trimesh, trimesh.Trimesh] | None:
    """The shell with its hair (share: per vertex, 0-1) replaced by a volume and locks, and without the faces `drop`;
    and the volume by itself, with all the new hair's points in its metadata. L: (478, 3) landmarks; skin: the face's
    colour; skull: points of the head below the hair. One mesh with one texture, or None."""
    from .texture import statue_texture

    V, F, uv = np.asarray(shell.vertices), np.asarray(shell.faces), np.asarray(shell.visual.uv)
    img = statue_texture(shell)
    size = img.shape[0]
    px = np.c_[uv[:, 0] * size, (1 - uv[:, 1]) * size].astype(int).clip(0, size - 1)
    colour = img[px[:, 1], px[:, 0]]
    inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)[1].ravel()
    W, G = weld(V, F)
    inside = hidden(W, G, np.asarray(trimesh.Trimesh(W, G, process=False).vertex_normals), skull)[inv]
    share = true_share(V, F, colour, share, skin, L[152, 1], inside)
    m = volume(V, F, colour, share)
    if m is None:
        return None
    X = np.asarray(m.vertices)
    top = X[:, 1] > X[:, 1].max() - 0.02
    crown = X[top].mean(0)
    crown[0] = L[10, 0]
    ears = np.nanmean(L[[234, 454], 2])
    crown[2] = min(crown[2], ears + 0.01)
    long = float(np.percentile(X[:, 1], 5)) < L[152, 1] - 0.02
    if not long:
        hug(m, skull, float(L[[234, 454], 1].mean()) - 0.02, ears - 0.09, UNDER)
    hug(m, skull, float(L[10, 1]) - 0.02, ears, FRONT)
    X = np.asarray(m.vertices)
    over = X[X[:, 1] > L[10, 1]]
    deep = float(np.median(cKDTree(skull).query(over)[0])) if len(over) else DEEP
    locks = comb(m, crown, float(L[10, 2]), float(L[10, 1]), long, deep, seed)
    if locks is None:
        return None
    locks["V"][:, 1] = np.maximum(locks["V"][:, 1], V[:, 1].min())      # not out of the bottom of a bust
    strip, at = atlas(locks, size, seed)
    base = m.metadata["colour"] * 0.92
    sunk = X - SINK * np.asarray(m.vertex_normals) * (~m.metadata["rim"])[:, None]
    flat, dots = palette(base, size)
    edge = m.metadata["border"]
    lip, a = np.unique(edge, return_inverse=True)
    a = a.reshape(-1, 2) + len(X)
    room = 0.8 * cKDTree(np.r_[skull, V[share < 0.3]]).query(sunk[lip])[0]          # up to the skin, not through it
    reach = 0.03 if long else 0.08              # behind short hair's ears one looks into it as well
    inner = np.array([L[10, 0], 0.0, ears]) - sunk[lip] * [1.0, 0.0, 1.0]         # towards the middle of the head
    inner = sunk[lip] + inner * (np.minimum(LIP, room) / np.maximum(np.linalg.norm(inner, axis=1), LIP))[:, None] \
        * sstep(L[152, 1] - 0.06, L[152, 1] - 0.02, sunk[lip, 1])[:, None] \
        * sstep(ears - reach, ears - reach + 0.02, sunk[lip, 2])[:, None] \
        * (1 if long else sstep(L[10, 1] - 0.01, L[10, 1] - 0.04, sunk[lip, 1])[:, None])            # beside the face
    dots[:, 1] += size + len(strip)
    at[:, 1] += size
    whole = np.concatenate([img, strip, flat])
    H = len(whole)
    # the statue's own hair stays along the border, sunk under the locks: the cut would be a jagged hole
    # the inside of the neck and the shoulders goes: their walls are thin, and it came through in spots
    wall = inside & (np.abs(V[:, 1] - L[152, 1] + 0.12) < 0.12)
    rest = ~((share[F].min(1) > SHARE) | drop | wall[F].all(1))
    if wall.any():                                                                # nor may scraps of them stay
        kept = np.nonzero(rest)[0]
        lab = pieces(inv[F[kept]], inv.max() + 1)
        area = np.bincount(lab, shell.area_faces[kept])[lab]
        torn = np.isin(lab, lab[wall[F[kept]].any(1)])
        low = np.abs(V[F[kept], 1].mean(1) - L[152, 1] + 0.12) < 0.12
        rest[kept[(torn & (area < CRUMB)) | (low & (area < CRUMB / 5))]] = False
    left = np.nonzero(rest & (V[F][:, :, 1].min(1) > L[152, 1] - 0.02))[0]        # crumbs of the ears under the hair
    if len(left):
        lab = pieces(inv[F[left]], inv.max() + 1)
        rest[left[np.bincount(lab, shell.area_faces[left])[lab] < CRUMB]] = False
    V = V - UNDER * sstep(0.2, 0.7, share)[:, None] * np.asarray(shell.vertex_normals)
    old = np.c_[uv[:, 0], 1 - (1 - uv[:, 1]) * size / H]
    dots = np.r_[dots, dots[lip]]
    skirt = np.r_[np.c_[edge[:, 1], edge[:, 0], a[:, 0]], np.c_[edge[:, 1], a[:, 0], a[:, 1]]]
    allV = np.r_[V, locks["V"], sunk, inner]
    allF = np.r_[F[rest], locks["F"] + len(V), np.r_[m.faces, skirt] + len(V) + len(locks["V"])]
    alluv = np.r_[old, np.c_[at[:, 0] / size, 1 - at[:, 1] / H], np.c_[dots[:, 0] / size, 1 - dots[:, 1] / H]]
    use, G = np.unique(allF, return_inverse=True)
    mat = trimesh.visual.material.PBRMaterial(
        name="Statue", baseColorTexture=Image.fromarray((whole * 255 + 0.5).astype(np.uint8)), metallicFactor=0.0,
        roughnessFactor=0.8, doubleSided=True)        # locks and the volume are open surfaces
    out = trimesh.Trimesh(allV[use], G.reshape(-1, 3), process=False,
                          visual=trimesh.visual.TextureVisuals(uv=alluv[use], material=mat))
    under = trimesh.Trimesh(sunk, m.faces, process=False)
    under.metadata.update(colour=m.metadata["colour"], hair=np.r_[locks["V"], sunk, inner])
    return out, under


def bare_head(img: np.ndarray, X: np.ndarray, tris: np.ndarray, tri_uv: np.ndarray, use: np.ndarray, sure: np.ndarray,
              hair: trimesh.Trimesh, top: float, back: float) -> np.ndarray:
    """The head's texture as skin all over: what the photo's face does not show runs on from it. use: vertices that
    show; sure: those with the photo's own skin; top: height above which the scalp has the hair's colour; behind
    z = back it has it everywhere under the hair."""
    from ..post.texture import bilinear
    from .texture import rasterize

    size = img.shape[0]
    on = use[tris].all(1)
    T, uv = tris[on], tri_uv[on]
    at = np.zeros((len(X), 2))
    at[T.ravel()] = uv.reshape(-1, 2)
    c = bilinear(img, np.c_[at[:, 0] * size, (1 - at[:, 1]) * size])
    lum = np.log(c.mean(1) + 0.02)
    red = np.log((c[:, 0] + 0.02) / (c[:, 2] + 0.02))
    of = sure & use
    if of.sum() < 100:
        return img
    ok = of & (np.abs(lum - np.median(lum[of])) < 0.45) & (np.abs(red - np.median(red[of])) < 0.35)
    # welded by position: islands of the texture must not stop the colours
    _, first, inv = np.unique(np.round(X, 6), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    G = inv[T]
    n = len(first)
    known, colour = np.zeros(n, bool), np.zeros((n, 3))
    known[inv[ok]] = True
    colour[inv[ok]] = c[ok]
    seen = np.unique(G)
    mid = np.median(c[ok], 0)
    colour[~known] = mid
    A = graph_laplacian(n, G).tocsr()
    free = seen[~known[seen]]
    deg = np.maximum(A.diagonal()[free], 1)[:, None]
    B = A[free]
    for _ in range(600):
        colour[free] -= 0.9 * (B @ colour) / deg
        colour[free] += 0.004 * (mid - colour[free])
    behind = sstep(back, back - 0.02, X[first, 2])
    scalp = (X[first, 1] > top) | (behind > 0)
    d, j = cKDTree(np.asarray(hair.vertices)).query(X[first])
    ends = np.zeros(n)                                    # the hair's own ends, painted on the skin before its border
    if scalp.any() and "colour" in hair.metadata:         # as far as the hair reaches: a high hairline stays bare
        dark = 0.7 * hair.metadata["colour"][j]
        w = (np.maximum(sstep(top + 0.01, top + 0.03, X[first, 1]), behind) * (1 - sstep(0.004, 0.012, d)))[:, None]
        colour = np.where(known[:, None], colour, colour * (1 - w) + dark * w)
        ends = sstep(top - 0.02, top - 0.01, X[first, 1]) * (1 - sstep(0.0, 0.009, d)) * (1 - behind)
    new = np.where(known, 0.0, 1.0)
    for _ in range(2):
        new = np.maximum(new, 0.5 * (new + (new - (A @ new) / np.maximum(A.diagonal(), 1))))
    new[inv[of]] = 0
    tid, bary = rasterize(uv, size)
    hit = tid >= 0
    f = G[tid[hit]]
    b = bary[hit].astype(float)
    w = np.einsum("ij,ij->i", b, new[f]).clip(0, 1)[:, None]
    out = img.astype(float).copy()
    out[hit] = out[hit] * (1 - w) + np.einsum("ij,ijk->ik", b, colour[f]) * w
    some = np.nonzero(ends[f].max(1) > 0)[0]
    if len(some):                                         # single hairs of different lengths, not a blurred edge
        P = np.einsum("ij,ijk->ik", b[some], X[first][f[some]])
        round_ = np.arctan2(P[:, 0] - X[first, 0].mean(), P[:, 2] - back) * 0.09 / HAIR
        length = np.interp(round_ % 997, np.arange(998), np.random.default_rng(0).random(998))
        e = np.einsum("ij,ij->i", b[some], ends[f[some]])
        h = (0.6 * sstep(length - 0.4, length + 0.4, e) * sstep(0, 0.3, e))[:, None]
        y, x = (v[some] for v in np.nonzero(hit))
        out[y, x] = out[y, x] * (1 - h) + np.einsum("ij,ijk->ik", b[some], dark[f[some]]) * h
    if (~hit).any():
        from scipy.ndimage import distance_transform_edt

        _, (iy, ix) = distance_transform_edt(~hit, return_indices=True)
        out = np.where(hit[..., None], out, out[iy, ix])
    return out.clip(0, 1)
