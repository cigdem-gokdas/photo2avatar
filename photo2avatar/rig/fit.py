"""Fit the template head to the statue: similarity from face landmarks, a smooth landmark warp, then a
Laplacian-regularised surface fit of the face (the rest of the head is pushed just inside the statue so
the statue's hair and clothes cover it).

Everything is in the statue's glTF frame (metres, y up, face towards +z).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import trimesh
from scipy.interpolate import RBFInterpolator
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree

from .template import Template

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
             148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
CHIN, MOUTH_L, MOUTH_R, NOSE_BASE = 152, 291, 61, 2
# eye contours: lids on a clay render are guesses, so only the corners take part in the fit and the lids
# keep the template's shape (closed-looking statue eyes would otherwise close the template's lids)
EYE_RINGS = ([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
             [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466])
EYE_CORNERS = {33, 133, 263, 362}
EYES = {*EYE_RINGS[0], *EYE_RINGS[1], *range(468, 478)} - EYE_CORNERS
# inner lip contour: on the template the front ray slips through the lip line into the mouth
LIPS_INNER = {78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191}
UNRELIABLE = sorted(EYES | LIPS_INNER)
INSET_M = 0.003          # hidden template surface sits this far inside the statue ...
INSET_NEAR_M = 0.0006    # ... but only this far right outside the face oval, ramping up over
INSET_RAMP_M = 0.02      # this distance, so the statue's cut edge lies on it without a visible step
EYE_BLEND_M = 0.012      # the eye blocks fade into the fitted face over this distance
CAVITY_GAP_M = 0.003     # the mouth's lining stays this far behind the skin (or as far as the template's)
LID_SHARE = 0.15         # ... which hold every vertex a blink moves by this share of the lid's travel
EYE_HAIR_M = 0.006       # an eye behind a fringe stays this far behind it
REST_BLINK = 0.45        # the lids rest closed by at most this share of a blink
EYE_SCALE = (0.88, 1.12) # an eye may be this much smaller or larger than the template's
HAIR_INSET_M = 0.004     # the face stays this far under hair that hangs over it
HOLE_INSET_M = 0.006     # the statue keeps a band this wide inside the oval, over the (slightly sunk) template


def sstep(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def umeyama(A: np.ndarray, B: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """s, R, t minimising |s R A + t - B|² (rows are points)."""
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (a * a).sum(1).mean())
    return s, R, mb - s * R @ ma


def graph_laplacian(n: int, tris: np.ndarray) -> sp.csr_matrix:
    """D - A over the mesh edges: xᵀKx is the sum of squared differences along edges (a membrane)."""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    A.data[:] = 1
    return (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()


def vertex_normals(v, t):
    return trimesh.Trimesh(v, t, process=False).vertex_normals


def inside_polygon(xy: np.ndarray, poly: np.ndarray, grow: float = 0.0) -> np.ndarray:
    import shapely

    poly = poly[np.isfinite(poly).all(1)]
    g = shapely.Polygon(poly)
    if grow:
        g = g.buffer(grow)
    return shapely.contains_xy(g, xy[:, 0], xy[:, 1])


@dataclass
class Fit:
    s: float
    R: np.ndarray
    t: np.ndarray
    verts: dict = field(default_factory=dict)       # role -> fitted (n, 3)
    keys: dict = field(default_factory=dict)        # role -> (K, n, 3) deltas in the statue frame
    bone_head: np.ndarray | None = None
    bone_tail: np.ndarray | None = None
    face: np.ndarray | None = None                  # body vertices of the visible face region
    mouth: np.ndarray | None = None                 # body vertices inside the mouth
    lid: np.ndarray | None = None                   # weight of each body vertex as eyelid skin
    keep: np.ndarray | None = None                  # body vertices kept in the avatar (head and neck)
    landmarks: np.ndarray | None = None             # fitted template landmarks
    stats: dict = field(default_factory=dict)

    def sim(self, P):
        return self.s * np.asarray(P, float) @ self.R.T + self.t


def closest_within(mesh: trimesh.Trimesh, P: np.ndarray, reach: float, chunk: int = 4000):
    """trimesh's closest_point for the points within `reach` of the mesh: (points, distances, triangles), with
    infinite distance for the others. Asked for the feet of a body, a small head offers most of its triangles for each
    point, and a full body took 7 GB."""
    from scipy.spatial import cKDTree

    P = np.asarray(P, float)
    at, dist, tri = P.copy(), np.full(len(P), np.inf), np.zeros(len(P), int)
    used = np.unique(mesh.faces)
    d, _ = cKDTree(mesh.vertices[used]).query(P, distance_upper_bound=reach + mesh.edges_unique_length.max())
    near = np.nonzero(np.isfinite(d))[0]
    for i in range(0, len(near), chunk):
        k = near[i:i + chunk]
        at[k], dist[k], tri[k] = trimesh.proximity.closest_point(mesh, P[k])
    return at, dist, tri


def regions(tpl: Template) -> dict:
    """Template-space vertex masks: face (inside the face oval, facing forward), mouth interior, kept head."""
    V, T = tpl.mesh("body")
    L = tpl.landmarks()
    N = vertex_normals(V, T)
    oval = L[FACE_OVAL][:, :2]
    inside = inside_polygon(V[:, :2], oval) & (V[:, 2] > np.nanmin(L[FACE_OVAL, 2]) - 0.02)
    lip_z = np.nanmin(L[[0, 17], 2])                   # outer lip midpoints
    mx = sorted(L[[MOUTH_L, MOUTH_R], 0])
    my = L[[0, 17], 1].mean()
    box = ((V[:, 0] > mx[0] - 0.004) & (V[:, 0] < mx[1] + 0.004) & (np.abs(V[:, 1] - my) < 0.025)
           & (V[:, 2] < lip_z - 0.002) & (V[:, 2] > lip_z - 0.1))
    eyes = np.zeros(len(V), bool)
    eye_ring = np.zeros(len(V), bool)
    for ring in EYE_RINGS:
        front = V[:, 2] > np.nanmin(L[ring, 2]) - 0.015
        eyes |= inside_polygon(V[:, :2], L[ring][:, :2], grow=0.004) & front
        eye_ring |= inside_polygon(V[:, :2], L[ring][:, :2], grow=0.009) & front
    eye_ring &= ~eyes
    # seen from the front: drops the mouth cavity, nostrils and the inside of the ears
    body = trimesh.Trimesh(V, T, process=False)
    seen = ~body.ray.intersects_any(V + [0, 0, 2e-4], np.tile([0.0, 0.0, 1.0], (len(V), 1)))
    mouth = box & ~seen
    face = inside & seen & (N[:, 2] > 0.15) & ~mouth & ~eyes
    # signed 2D distance to the face oval (positive inside): seams are placed relative to it
    import shapely

    ring = oval[np.isfinite(oval).all(1)]
    oval_d = shapely.distance(shapely.Polygon(ring).exterior, shapely.points(V[:, :2]))
    oval_d = np.where(inside_polygon(V[:, :2], oval), oval_d, -oval_d)
    names = list(tpl.data["bones/names"])
    neck_y = tpl.data["bones/head"][names.index("Neck"), 1]
    keep = V[:, 1] > neck_y - 0.035
    # everything behind the lids' front: the lining of the sockets
    socket = np.zeros(len(V), bool)
    E = tpl.data["eyes/verts"].astype(float)
    for m in (E[:, 0] < 0, E[:, 0] >= 0):
        c = E[m].mean(0)
        r = np.linalg.norm(E[m] - c, axis=1).max()
        socket |= (np.hypot(V[:, 0] - c[0], V[:, 1] - c[1]) < 1.4 * r) & (V[:, 2] < E[m][:, 2].max()) \
            & (V[:, 2] > c[2] - 2 * r) & ~seen
    # the mouth's whole lining, cheeks included (`mouth` is only the part behind the lips), below the nostrils
    cavity = (inside & ~seen & ~socket & (V[:, 1] < L[NOSE_BASE, 1] + 0.004) & (V[:, 1] > L[CHIN, 1] + 0.01)
              & (np.abs(V[:, 0]) < 0.05) & (V[:, 2] > lip_z - 0.1))
    lips = np.zeros(len(V), bool)
    lips |= inside & seen & (np.abs(V[:, 0]) < 0.8 * mx[1]) & (np.abs(V[:, 1] - my) < 0.012)
    return {"socket": socket, "lips": lips, "cavity": cavity | mouth, "face": face, "inside": inside, "eyes": eyes,
            "eye_ring": eye_ring, "mouth": mouth, "keep": keep,
            "oval_d": oval_d, "neck_y": neck_y, "chin_y": L[CHIN, 1]}


def _idw(src: np.ndarray, vals: np.ndarray, query: np.ndarray, k: int = 8) -> np.ndarray:
    d, i = cKDTree(src).query(query, k=k)
    w = 1 / np.maximum(d, 1e-6) ** 2
    w /= w.sum(1, keepdims=True)
    return np.einsum("ij,ijk->ik", w, vals[i])


def eye_blocks(V: np.ndarray, V0: np.ndarray, X: np.ndarray, reg: dict, centres: np.ndarray, trust: np.ndarray,
               R: np.ndarray) -> list[dict]:
    """How each eye (lids, eyeball, lashes) moves as one piece: p -> c + k (p - c) + move, measured on the ring
    of skin round it. Lids that followed the statue's surface vertex by vertex no longer matched the eyeball
    or their own blink: the closed lid creased and the iris showed through it.

    V: template vertices, V0: the same after the similarity, X: fitted; centres: (2, 3) eyeballs in V0's
    frame, the subject's right (x < 0) first; trust: vertices fitted to the face itself. An eye under a fringe
    has nothing to measure and takes the other eye's change, mirrored."""
    out: list = []
    right = R @ np.array([1.0, 0.0, 0.0])
    for c, side in zip(centres, (V[:, 0] < 0, V[:, 0] >= 0), strict=True):
        ring = reg["eye_ring"] & reg["face"] & side
        ok = ring & trust
        if ok.sum() < max(8, 0.5 * ring.sum()):
            out.append(None)
            continue
        ma, mb = V0[ok].mean(0), X[ok].mean(0)
        a, b = (V0[ok] - ma) @ right, (X[ok] - mb) @ right      # widths: a statue's half-closed eyes say
        k = float(np.clip((a @ b) / max(float(a @ a), 1e-12), *EYE_SCALE))      # little about their height
        out.append({"k": k, "move": mb - c - k * (ma - c)})
    if out[0] is None and out[1] is None:
        return [{"k": 1.0, "move": np.zeros(3)}] * 2
    mirror = R @ np.diag([-1.0, 1.0, 1.0]) @ R.T
    for i in (0, 1):
        if out[i] is None:
            out[i] = {"k": out[1 - i]["k"], "move": mirror @ out[1 - i]["move"]}
    return out


def skin_depth(P: np.ndarray, X: np.ndarray, skin_tris: np.ndarray, fwd: np.ndarray) -> np.ndarray:
    """How far each point lies behind the skin's front along `fwd` (negative: in front; NaN: no skin there)."""
    skin = trimesh.Trimesh(X, skin_tris, process=False)
    start = P - 0.15 * fwd
    loc, ray, _ = skin.ray.intersects_location(start, np.tile(fwd, (len(P), 1)), multiple_hits=True)
    h = np.full(len(P), -np.inf)
    np.maximum.at(h, ray, (loc - start[ray]) @ fwd)
    return np.where(np.isfinite(h), h - 0.15, np.nan)


def seat_cavity(V: np.ndarray, X: np.ndarray, T: np.ndarray, reg: dict, R: np.ndarray, s: float) -> float:
    """Keep the mouth's lining behind the face (X in place). Only the visible skin is fitted to the statue:
    where that sank the lips or cheeks, the lining stayed and came out through them, patches round the mouth
    that tore open with every word. Returns the largest push (m)."""
    skin = T[(reg["face"] | reg["lips"])[T].any(1) & ~reg["cavity"][T].any(1)]
    idx = np.nonzero(reg["cavity"])[0]
    fwd = R @ np.array([0.0, 0.0, 1.0])
    want = np.minimum(np.nan_to_num(skin_depth(V[idx], V, skin, np.array([0.0, 0.0, 1.0])), nan=0.0) * s * 0.8,
                      CAVITY_GAP_M)
    have = skin_depth(X[idx], X, skin, fwd)
    need = np.zeros(len(V))
    need[idx] = np.nan_to_num(want - have, nan=0.0).clip(0, 0.03)
    # spread over the lining, so it moves as a sheet: neighbours follow, a little less with each edge
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    e = e[reg["cavity"][e].all(1)]
    for _ in range(12):
        nxt = need.copy()
        np.maximum.at(nxt, e[:, 0], 0.85 * need[e[:, 1]])
        np.maximum.at(nxt, e[:, 1], 0.85 * need[e[:, 0]])
        need = nxt
    X[idx] -= need[idx, None] * fwd
    return float(need.max())


def under_hair(blocks, centres, f, E0, eye_side, statue, hair_at, R) -> None:
    """Move an eye that hair covers (its block in `blocks`, in place) back until it lies behind the hair."""
    fwd = R @ np.array([0.0, 0.0, 1.0])
    for bl, c, side in zip(blocks, centres, eye_side, strict=True):
        P = c + bl["k"] * (f.sim(E0[side]) - c) + bl["move"]
        P = P[(P - P.mean(0)) @ fwd > 0]                     # the front half
        # the surface in front of (or, where the eye pokes out, just behind) each point
        start = P - 0.03 * fwd
        loc, ray, _ = statue.ray.intersects_location(start, np.tile(fwd, (len(P), 1)), multiple_hits=True)
        if not len(loc):
            continue
        h = (loc - start[ray]) @ fwd - 0.03
        front = np.full(len(P), -np.inf)
        np.maximum.at(front, ray, np.where(h < 0.05, h, -np.inf))
        ok = np.isfinite(front)
        ok[ok] = hair_at(P[ok] + front[ok, None] * fwd)
        if ok.sum() < 0.3 * len(P):
            continue
        back = EYE_HAIR_M - float(np.percentile(front[ok], 5))
        if back > 0:
            bl["move"] = bl["move"] - min(back, 0.03) * fwd


def mouth_shift(V0: np.ndarray, X: np.ndarray, reg: dict, R: np.ndarray) -> np.ndarray:
    """One translation for the teeth and tongue: the lips' own, but as far back as the lips' most sunken
    part, so the teeth stay behind them."""
    d = (X - V0)[reg["lips"]]
    fwd = R @ np.array([0.0, 0.0, 1.0])
    depth = d @ fwd
    return d.mean(0) + (np.percentile(depth, 10) - depth.mean()) * fwd


def rest_lids(f: Fit, tpl: Template, lm: np.ndarray) -> None:
    """Lids as far down as in the photo: with the template's wide-open eyes everyone stares. What the lids have
    already moved comes off their blink."""
    rest = []
    for key, (top, low, a, b) in (("eyeBlinkRight", (159, 145, 33, 133)), ("eyeBlinkLeft", (386, 374, 263, 362))):
        def opening(p, at=(top, low, a, b)):
            return np.linalg.norm(p[at[0]] - p[at[1]]) / np.linalg.norm(p[at[2]] - p[at[3]])

        k = 1 - opening(lm[:, :2]) / opening(f.landmarks)
        k = float(np.clip(k, 0, REST_BLINK)) if np.isfinite(k) else 0.0
        rest.append(round(k, 3))
        for role in ("body", "lashes"):
            names = list(tpl.data[f"{role}/key_names"]) if f"{role}/key_names" in tpl.data else []
            if key in names:
                i = names.index(key)
                f.verts[role] = f.verts[role] + k * f.keys[role][i]
                f.keys[role][i] = (1 - k) * f.keys[role][i]
    f.stats["rest_blink"] = rest


def fit(tpl: Template, statue: trimesh.Trimesh, lm: np.ndarray, iterations=(8.0, 4.0, 2.0, 1.0, 0.6),
        hair_at=None) -> Fit:
    """`hair_at(points) -> bool`: statue points the photo shows as hair. The face is not fitted to them (a
    fringe is not a forehead), it only stays HAIR_INSET_M inside them, and landmarks there do not count."""
    V, T = tpl.mesh("body")
    n = len(V)
    Lt = tpl.landmarks()
    reg = regions(tpl)
    ok = np.isfinite(Lt[:, 0]) & np.isfinite(lm[:, 0])
    ok[UNRELIABLE] = False
    if hair_at is not None:
        ok[ok] = ~hair_at(lm[ok])
    if ok.sum() < 100:
        raise ValueError(f"only {ok.sum()} face landmarks on both meshes")

    # 1. similarity, refitted without the worst landmarks
    use = ok.copy()
    for _ in range(2):
        s, R, t = umeyama(Lt[use], lm[use])
        res = np.linalg.norm(s * Lt @ R.T + t - lm, axis=1)
        use = ok & (res < 2.5 * np.nanmedian(res[ok]))
    f = Fit(s, R, t)
    V0, L0 = f.sim(V), f.sim(Lt)
    f.stats["similarity_rms_mm"] = round(float(np.sqrt(np.nanmean(res[ok] ** 2)) * 1000), 2)

    # 2. smooth warp from the landmark residuals, fading out down the neck
    head_w = sstep(reg["neck_y"] - 0.03, reg["chin_y"], V[:, 1])
    rbf = RBFInterpolator(L0[use], lm[use] - L0[use], kernel="linear", degree=0, smoothing=1e-5)
    V1 = V0 + head_w[:, None] * rbf(V0)

    # 3. surface fit: face on the statue surface, the rest of the kept head just inside it. The displacement
    # from V1 is a membrane (harmonic where unconstrained): a thin-plate energy would carry the slope at the
    # lips into the mouth cavity and inflate it.
    K = graph_laplacian(n, T)
    rows = np.where(ok)[0]
    lm_w = np.ones(len(rows))
    B = sp.coo_matrix(((lm_w[:, None] * tpl.lm_bary[rows]).ravel(),
                       (np.repeat(np.arange(len(rows)), 3), T[tpl.lm_tri[rows]].ravel())), (len(rows), n)).tocsr()
    lm_rhs = lm_w[:, None] * lm[rows]
    fixed = head_w < 1e-3
    face, hidden = reg["face"], reg["keep"] & ~reg["inside"] & ~fixed
    data_idx = np.where(face | hidden)[0]
    X = V1.copy()
    W_LM, W_FACE, W_IN, W_FIX = 4.0, 1.0, 0.5, 1e3
    for alpha in iterations:
        c, dist, tri_id = trimesh.proximity.closest_point(statue, X[data_idx])
        nrm = statue.face_normals[tri_id]
        nX = vertex_normals(X, T)[data_idx]
        w = np.zeros(len(data_idx))
        target = X[data_idx].copy()
        isf = face[data_idx]
        agree = (nX * nrm).sum(1) > 0.3
        under = isf & hair_at(c) if hair_at is not None else np.zeros(len(c), bool)
        wf = isf & agree & (dist < 0.025) & ~under
        sink = INSET_NEAR_M * (1 - sstep(HOLE_INSET_M, HOLE_INSET_M + 0.004, reg["oval_d"][data_idx]))
        w[wf], target[wf] = W_FACE, c[wf] - sink[wf, None] * nrm[wf]
        signed = ((X[data_idx] - c) * nrm).sum(1)
        inset = INSET_NEAR_M + (INSET_M - INSET_NEAR_M) * sstep(0, INSET_RAMP_M, -reg["oval_d"][data_idx])
        out = ~isf & (signed > -inset)
        w[out], target[out] = W_IN, c[out] - inset[out, None] * nrm[out]
        low = under & (signed > -HAIR_INSET_M) & (dist < 0.025)
        w[low], target[low] = W_IN, c[low] - HAIR_INSET_M * nrm[low]
        Wd = np.zeros(n)
        Wd[data_idx] = w
        Td = np.zeros((n, 3))
        Td[data_idx] = target
        Wd[fixed] = W_FIX
        Td[fixed] = V1[fixed]
        A = (alpha * K + W_LM * (B.T @ B) + sp.diags(Wd)).tocsc()
        solve = factorized(A)
        rhs = alpha * (K @ V1) + W_LM * (B.T @ lm_rhs) + Wd[:, None] * Td
        X = np.column_stack([solve(rhs[:, k]) for k in range(3)])
    # the eyes: lids, eyeballs and lashes move as one piece each, blending into the fitted skin round them
    E0 = tpl.data["eyes/verts"].astype(float)
    eye_side = (E0[:, 0] < 0, E0[:, 0] >= 0)
    eye_c = np.array([E0[m].mean(0) for m in eye_side])
    trust = np.zeros(n, bool)
    trust[data_idx[wf]] = True
    centres = f.sim(eye_c)
    blocks = eye_blocks(V, V0, X, reg, centres, trust, R)
    # what a blink moves noticeably belongs to the eye, up to the crease of the lid
    names_k = list(tpl.data["body/key_names"])
    blink = sum(np.linalg.norm(tpl.data["body/keys"][names_k.index(k)], axis=1)
                for k in ("eyeBlinkLeft", "eyeBlinkRight") if k in names_k)
    core = reg["eyes"] | reg["socket"] | (reg["keep"] & (blink > LID_SHARE * np.max(blink)))
    if hair_at is not None:
        under_hair(blocks, centres, f, E0, eye_side, statue, hair_at, R)
    d_eye, _ = cKDTree(V[core]).query(V)
    eye_w = 1 - sstep(0.0, EYE_BLEND_M, d_eye)
    eye_w[~reg["keep"]] = 0
    key_k = np.ones(n)
    for i, side in enumerate((V[:, 0] < 0, V[:, 0] >= 0)):
        c0, bl = centres[i], blocks[i]
        rigid = c0 + bl["k"] * (V0[side] - c0) + bl["move"]
        X[side] += eye_w[side, None] * (rigid - X[side])
        key_k[side] += (bl["k"] - 1) * eye_w[side]
    f.stats["mouth_pushed_mm"] = round(seat_cavity(V, X, T, reg, R, s) * 1000, 1)
    c, dist, _ = trimesh.proximity.closest_point(statue, X[face])
    f.stats["face_surface_mm"] = {"median": round(float(np.median(dist)) * 1000, 2),
                                  "p95": round(float(np.percentile(dist, 95)) * 1000, 2)}
    f.landmarks = tpl.landmarks(X)
    f.stats["landmark_mm"] = round(float(np.nanmedian(np.linalg.norm(f.landmarks[ok] - lm[ok], axis=1))) * 1000, 2)
    f.verts["body"] = X
    # painted dark: the lining, from a little way inside the lips
    skin = T[(face | reg["lips"])[T].any(1) & ~reg["cavity"][T].any(1)]
    cand = np.nonzero(reg["cavity"])[0]
    f.mouth = np.zeros(n, bool)
    f.mouth[cand] = np.nan_to_num(skin_depth(V[cand], V, skin, np.array([0.0, 0.0, 1.0])), nan=1.0) > 0.0015
    f.face, f.keep = reg["face"], reg["keep"]
    # skin the blink pulls over the eye: painted as skin, not with the open eye's crease and lashes
    # (up to the brow, whose colour a closing lid otherwise drags down in a stripe)
    f.lid = np.maximum(reg["eyes"] | reg["socket"], sstep(0.04, 0.15, blink / np.max(blink)) * reg["keep"])

    # 4. everything else follows the body's displacement; eyes move rigidly
    disp = X - V0
    for role in ("eyes", "lashes", "teeth", "tongue"):
        P = tpl.data[f"{role}/verts"].astype(float)
        P0 = f.sim(P)
        if role in ("eyes", "lashes"):
            for i, side in enumerate((P[:, 0] < 0, P[:, 0] >= 0)):
                c0, bl = centres[i], blocks[i]
                P0[side] = c0 + bl["k"] * (P0[side] - c0) + bl["move"]
            f.verts[role] = P0
        else:
            # teeth and tongue in one piece as well: warped with the lips they poked through them
            f.verts[role] = P0 + mouth_shift(V0, X, reg, R)
    for role in ("body", "eyes", "lashes", "teeth", "tongue"):
        f.keys[role] = s * tpl.data[f"{role}/keys"].astype(float) @ R.T
    f.keys["body"] *= key_k[None, :, None]
    for role in ("eyes", "lashes"):
        x = tpl.data[f"{role}/verts"][:, 0]
        f.keys[role] *= np.where(x < 0, blocks[0]["k"], blocks[1]["k"])[None, :, None]
    rest_lids(f, tpl, lm)
    f.stats["eye_scale"] = [round(bl["k"], 3) for bl in blocks]
    heads, tails = tpl.data["bones/head"].astype(float), tpl.data["bones/tail"].astype(float)
    # positions follow the fit, directions stay the template's (upright): players may set
    # absolute bone rotations, so a skeleton tilted with the photo's head pose would tilt the whole avatar
    # one translation for the whole skeleton, taken at the Head joint: per-joint displacements bent the
    # Neck->Head offset forward by up to 20° more than the template's, so the head nodded about a pivot
    # behind it whenever the neck turned
    names = list(tpl.data["bones/names"])
    h = names.index("Head")
    f.bone_head = s * (heads - heads[h]) + (f.sim(heads[h:h + 1]) + _idw(V, disp, heads[h:h + 1]))
    f.bone_tail = f.bone_head + s * (tails - heads)
    f.stats["head_tilt_deg"] = round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), 1)
    E = tpl.data["eyes/verts"]
    for bone, side in (("LeftEye", E[:, 0] >= 0), ("RightEye", E[:, 0] < 0)):
        i = names.index(bone)
        shift = f.verts["eyes"][side].mean(0) - f.sim(E[side].mean(0, keepdims=True))[0]
        f.bone_head[i] = f.sim(heads[i:i + 1])[0] + shift
        f.bone_tail[i] = f.bone_head[i] + s * (tails[i] - heads[i])
    return f
