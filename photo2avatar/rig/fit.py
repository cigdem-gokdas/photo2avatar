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
CHIN, MOUTH_L, MOUTH_R = 152, 291, 61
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
    keep: np.ndarray | None = None                  # body vertices kept in the avatar (head and neck)
    landmarks: np.ndarray | None = None             # fitted template landmarks
    stats: dict = field(default_factory=dict)

    def sim(self, P):
        return self.s * np.asarray(P, float) @ self.R.T + self.t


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
    return {"face": face, "inside": inside, "eyes": eyes, "eye_ring": eye_ring, "mouth": mouth, "keep": keep,
            "oval_d": oval_d, "neck_y": neck_y, "chin_y": L[CHIN, 1]}


def _idw(src: np.ndarray, vals: np.ndarray, query: np.ndarray, k: int = 8) -> np.ndarray:
    d, i = cKDTree(src).query(query, k=k)
    w = 1 / np.maximum(d, 1e-6) ** 2
    w /= w.sum(1, keepdims=True)
    return np.einsum("ij,ijk->ik", w, vals[i])


def fit(tpl: Template, statue: trimesh.Trimesh, lm: np.ndarray, iterations=(8.0, 4.0, 2.0, 1.0, 0.6)) -> Fit:
    V, T = tpl.mesh("body")
    n = len(V)
    Lt = tpl.landmarks()
    reg = regions(tpl)
    ok = np.isfinite(Lt[:, 0]) & np.isfinite(lm[:, 0])
    ok[UNRELIABLE] = False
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
        wf = isf & agree & (dist < 0.025)
        sink = INSET_NEAR_M * (1 - sstep(HOLE_INSET_M, HOLE_INSET_M + 0.004, reg["oval_d"][data_idx]))
        w[wf], target[wf] = W_FACE, c[wf] - sink[wf, None] * nrm[wf]
        signed = ((X[data_idx] - c) * nrm).sum(1)
        inset = INSET_NEAR_M + (INSET_M - INSET_NEAR_M) * sstep(0, INSET_RAMP_M, -reg["oval_d"][data_idx])
        out = ~isf & (signed > -inset)
        w[out], target[out] = W_IN, c[out] - inset[out, None] * nrm[out]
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
    c, dist, _ = trimesh.proximity.closest_point(statue, X[face])
    f.stats["face_surface_mm"] = {"median": round(float(np.median(dist)) * 1000, 2),
                                  "p95": round(float(np.percentile(dist, 95)) * 1000, 2)}
    f.landmarks = tpl.landmarks(X)
    f.stats["landmark_mm"] = round(float(np.nanmedian(np.linalg.norm(f.landmarks[ok] - lm[ok], axis=1))) * 1000, 2)
    f.verts["body"] = X
    # mouth interior: candidates from the template that ended up well behind the (closed-mouth) statue surface
    cand = np.where(reg["mouth"])[0]
    f.mouth = np.zeros(n, bool)
    if len(cand):
        c, _, tri_id = trimesh.proximity.closest_point(statue, X[cand])
        depth = ((X[cand] - c) * statue.face_normals[tri_id]).sum(1)
        f.mouth[cand[depth < -0.004]] = True
    f.face, f.keep = reg["face"], reg["keep"]

    # 4. everything else follows the body's displacement; eyes move rigidly
    disp = X - V0
    for role in ("eyes", "lashes", "teeth", "tongue"):
        P = tpl.data[f"{role}/verts"].astype(float)
        if role == "eyes":
            # each eyeball follows its own lids (the opening and the ring round it): the displacement
            # near the eye's centre also takes in brows and a fringe of hair, which pulled eyes out of the face
            out = f.sim(P)
            rim = reg["eyes"] | reg["eye_ring"]
            for side, vside in ((P[:, 0] < 0, V[:, 0] < 0), (P[:, 0] >= 0, V[:, 0] >= 0)):
                if (rim & vside).sum() >= 8:
                    out[side] += disp[rim & vside].mean(0)
                else:
                    out[side] += _idw(V, disp, P[side].mean(0, keepdims=True))
            f.verts[role] = out
        else:
            f.verts[role] = f.sim(P) + _idw(V, disp, P)
    for role in ("body", "eyes", "lashes", "teeth", "tongue"):
        f.keys[role] = s * tpl.data[f"{role}/keys"].astype(float) @ R.T
    f.stats["lid_pushed_mm"] = seat_lids(f, T, list(tpl.data["body/key_names"]), R)
    heads, tails = tpl.data["bones/head"].astype(float), tpl.data["bones/tail"].astype(float)
    # positions follow the fit, directions stay the template's (upright): players such as TalkingHead set
    # absolute bone rotations, so a skeleton tilted with the photo's head pose would tilt the whole avatar
    # one translation for the whole skeleton, taken at the Head joint: per-joint displacements bent the
    # Neck->Head offset forward by up to 20° more than the template's, so the head nodded about a pivot
    # behind it whenever TalkingHead turned the neck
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


EYE_LID_GAP_M = 0.0012       # a closed lid stays this far in front of the eyeball
LID_DEPTH_M = 0.004          # lid vertices at most this far behind the cornea are brought forward
EYE_BACK_MAX_M = 0.02        # how far an eye may move back to sit behind its closed lid
LID_FORWARD_MAX_M = 0.0025   # how far a closing lid may be brought forward over what is left


def _sphere(P: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares sphere through points: centre, radius."""
    A = np.c_[2 * P, np.ones(len(P))]
    sol = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
    c = sol[:3]
    return c, float(np.sqrt(sol[3] + c @ c))


def seat_lids(f: Fit, T: np.ndarray, key_names: list, R: np.ndarray) -> list:
    """Bring the closed lids in front of the eyeballs. The eyes move rigidly with the face fit while the lids
    follow the statue's surface: where that is flatter than the template, a blink closed the lid behind the
    cornea and the iris showed through. Each lid vertex the blink moves is pushed forward in that blink's
    shape until it clears the eyeball sphere; the open eye is unchanged. Returns the largest push per eye
    (mm). Lids far behind the eye move the eye back instead."""
    fwd = R @ np.array([0.0, 0.0, 1.0])
    X, E = f.verts["body"], f.verts["eyes"]
    across = (E - E.mean(0)) @ (R @ np.array([1.0, 0.0, 0.0]))
    out = []
    for name, side in (("eyeBlinkRight", across < 0), ("eyeBlinkLeft", across >= 0)):
        if name not in key_names:
            continue
        k = key_names.index(name)
        D = f.keys["body"][k]
        moved = np.linalg.norm(D, axis=1) > 5e-4
        q = X + D
        outer = vertex_normals(q, T) @ fwd > 0.3            # the lid's skin, not the lining of the socket

        def depth(c, r, q=q):
            rel = q - c
            h = rel @ fwd
            rho2 = (rel ** 2).sum(1) - h ** 2
            return h - np.sqrt(np.clip(r * r - rho2, 0, None)), rho2

        c, r = _sphere(E[side])
        d, rho2 = depth(c, r)
        mag = np.linalg.norm(D, axis=1)
        lid = (mag > 0.4 * mag.max()) & outer & (rho2 < (0.6 * r) ** 2)     # the closing lid itself
        back = 0.0
        if lid.sum() >= 3 and np.percentile(d[lid], 25) < EYE_LID_GAP_M:
            # the eye sits in front of its closed lid (the sclera shows round the open eye, too): back it goes
            back = EYE_LID_GAP_M - float(np.percentile(d[lid], 25))
        back = min(back, EYE_BACK_MAX_M)
        if back > 0:
            E[side] -= back * fwd
            c, r = _sphere(E[side])
            d, rho2 = depth(c, r)
        inside = moved & outer & (rho2 < (0.8 * r) ** 2) & (d > -LID_DEPTH_M) & (mag > 0.6 * mag.max())
        need = np.clip(EYE_LID_GAP_M - d[inside], 0, None) * mag.max() / mag[inside]
        # the rest: the lid forward in proportion to how far each vertex moves in the blink (a smooth lid)
        scale = min(float(np.percentile(need, 97)), LID_FORWARD_MAX_M) if inside.any() else 0.0
        push = scale * mag / mag.max()
        D += push[:, None] * fwd
        out.append({"eye_back": round(back * 1000, 2), "lid_forward": round(float(push.max()) * 1000, 2)})
    return out
