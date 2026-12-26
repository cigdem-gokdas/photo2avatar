"""Free limbs that touch: an arm against the body, a hand on a skirt, crossed legs.

Image-to-3D models return one closed surface, so whatever touches in the photo is grown together. Turning such an
arm to the rest pose stretched the cloth into a web, and cutting the web left holes. Here the solid is cut before
it is painted: a thin sheet, shaped like the limb, is subtracted, which leaves both sides closed. The texture stage
then paints the new surfaces like every other place the camera did not see.

The limb's shape comes from the directions in which it is free; where it touches, the radius is carried over from
its free neighbours. Limbs that do not touch anything are left alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..blender.limbs import GAP, Divide, Tube, frames

ANGLES = 48
STEP = 0.006                 # m between rings, and between the points of the leg sheet
MARGIN = 0.002               # m the sheet stays off the limb where the limb is free
THICKNESS = {"shoulder": 0.050, "elbow": 0.042, "wrist": 0.030, "tip": 0.030}   # usual radii, light clothing
LOOSE = 3.2                  # a sleeve up to this many times as wide as usual is followed
ARM_JOINED = 0.42            # share of the upper arm that stays part of the shoulder
HAND_LENGTH = 0.78           # of the forearm
MIN_FREE = 0.3               # a limb free in fewer directions than this is inside the cloth: nothing to follow
CLOTHES, SKIN = 4, 2         # parts.png labels
DRAPED = 0.2                 # a clothed arm blocked more than this shares one cloth with the body
TOUCHING = 0.06              # share of directions blocked, over the free part, that counts as a contact
LEG_JOINED = 0.22            # share of the thigh below the hip joints that is never cut
SHEET_HALF = 0.15            # m to each side of the legs' middle


@dataclass
class Split:
    mesh: trimesh.Trimesh
    arms: dict[str, Tube] = field(default_factory=dict)
    legs: Divide | None = None
    joints: dict[str, np.ndarray] = field(default_factory=dict)      # depths corrected where the photo misleads
    draped: list[str] = field(default_factory=list)      # arms under a cape or in a wide coat: the cloth stays whole
    warnings: list[str] = field(default_factory=list)

    def save(self, path) -> None:
        data = {f"joint/{k}": v for k, v in self.joints.items()}
        for side, tube in self.arms.items():
            data |= tube.pack(side)
        if self.legs is not None:
            data |= self.legs.pack()
        np.savez(path, draped=np.array(self.draped, dtype="U5"), **data)


def _first_exit(mesh, origins, dirs):
    """Distance to where each ray leaves the solid; NaN if its start is not inside."""
    loc, ray, tri = mesh.ray.intersects_location(origins, dirs, multiple_hits=False)
    out = np.full(len(origins), np.nan)
    leaving = (mesh.face_normals[tri] * dirs[ray]).sum(1) > 0
    out[ray[leaving]] = np.linalg.norm(loc[leaving] - origins[ray[leaving]], axis=1)
    return out


def _smooth(X: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(X, sigma, axis=0, mode="nearest")


def _front(mesh, xy: np.ndarray) -> np.ndarray:
    """z of the foremost surface under each (x, y), NaN beside the statue."""
    o = np.c_[xy, np.full(len(xy), mesh.bounds[1, 2] + 1.0)]
    loc, ray, _ = mesh.ray.intersects_location(o, np.tile([0, 0, -1.0], (len(xy), 1)), multiple_hits=False)
    z = np.full(len(xy), np.nan)
    z[ray] = loc[:, 2]
    return z


def _line(points: np.ndarray, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evenly spaced centres along a joint line with its corners rounded; usual radius and share along it."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(int(s[-1] / STEP), 8))
    C = np.stack([np.interp(t, s, points[:, i]) for i in range(3)], 1)
    inner = _smooth(C, 3)
    w = np.clip(np.minimum(np.arange(len(C)), np.arange(len(C))[::-1]) / 6, 0, 1)[:, None]
    return C * (1 - w) + inner * w, np.interp(t, s, radii), t


def measure(mesh, C: np.ndarray, usual: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Radius (K, A) of the limb round its line and where it was seen (free) rather than carried over.
    `axis`: x, z of the body's middle: a sleeve shows its true width on the side away from it."""
    ang = np.arange(ANGLES) * 2 * np.pi / ANGLES
    _, U, V = frames(C)
    D = np.cos(ang)[None, :, None] * U[:, None] + np.sin(ang)[None, :, None] * V[:, None]
    d = _first_exit(mesh, np.repeat(C, ANGLES, 0), D.reshape(-1, 3)).reshape(len(C), ANGLES)
    away = C[:, [0, 2]] - axis
    away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
    outer = (D[..., [0, 2]] * away[:, None]).sum(-1) > 0.3
    near = np.where(np.isfinite(d) & (d < LOOSE * usual[:, None]) & outer, d, np.nan)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            own = np.nanmedian(near, axis=1)
    own = np.where(np.isfinite(own), own, usual)
    own = _smooth(np.clip(own, 0.6 * usual, LOOSE * usual), 3)
    near = np.where(np.isfinite(d), d, np.nan)
    free = np.isfinite(near) & (near < 1.45 * own[:, None])
    R = np.empty_like(d)
    for k in range(len(C)):
        i = np.nonzero(free[k])[0]
        if len(i) < 4:
            R[k] = own[k]
            continue
        R[k] = np.interp(np.arange(ANGLES), i, near[k, i], period=ANGLES)
        R[k, ~free[k]] = np.minimum(R[k, ~free[k]], 1.1 * own[k])
    # carried-over parts are smooth along the limb; seen parts keep their shape
    soft = _smooth(R, 4)
    return np.where(free, R, soft), free


def _recentre(C, R, free):
    """Move the line towards the middle of what was seen of the limb (a joint is a guess, often off by 1-2 cm)."""
    ang = np.arange(ANGLES) * 2 * np.pi / ANGLES
    _, U, V = frames(C)
    shift = np.zeros((len(C), 2))
    for k in range(len(C)):
        i = free[k]
        if i.sum() < ANGLES * MIN_FREE:
            continue
        p = np.stack([R[k, i] * np.cos(ang[i]), R[k, i] * np.sin(ang[i])], 1)
        A = np.c_[2 * p, np.ones(len(p))]                        # circle through the seen points
        c = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0][:2]
        size = np.linalg.norm(c)
        shift[k] = c * min(1.0, 0.45 * R[k].mean() / max(size, 1e-9))
    shift = _smooth(shift, 5)
    return C + shift[:, :1] * U + shift[:, 1:] * V


def arm_tube(mesh, J: dict, side: str) -> tuple[Tube, np.ndarray] | None:
    """The arm from shoulder to fingertips, and where it is free. None if a joint is missing."""
    sh, el, wr = (J.get(f"{side}_{j}") for j in ("shoulder", "elbow", "wrist"))
    if sh is None or el is None or wr is None:
        return None
    ix = J.get(f"{side}_index")
    fore = float(np.linalg.norm(wr - el))
    d = ix - wr if ix is not None and np.linalg.norm(ix - wr) > 0.02 else wr - el
    tip = wr + HAND_LENGTH * fore * d / np.linalg.norm(d)
    usual = np.array([THICKNESS[k] for k in ("shoulder", "elbow", "wrist", "tip")])
    C, r, t = _line(np.array([sh, el, wr, tip]), usual)
    # depth: an arm in front of the body is as thick as an arm, not as arm and body together
    zf = _front(mesh, C[:, :2])
    deep = np.isfinite(zf) & (zf - C[:, 2] > 1.5 * r) & (np.arange(len(C)) > 6)
    C[:, 2] = np.where(deep, zf - r, C[:, 2])
    C[:, 2] = _smooth(C[:, 2], 4)
    middle = [J[k][[0, 2]] for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip") if k in J]
    axis = np.mean(middle, axis=0)
    R, free = measure(mesh, C, r, axis)
    for _ in range(2):
        C = _recentre(C, R, free)
        R, free = measure(mesh, C, r, axis)
    tube = Tube(C, R, 0.0)
    tube.start = ARM_JOINED * float(np.linalg.norm(el - sh))
    return tube, free


def _closed(rings: np.ndarray, start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed surface through rings (K, A, 3), with a middle point at both ends."""
    K, A = rings.shape[:2]
    V = np.r_[rings.reshape(-1, 3), start[None], end[None]]
    i, j = np.meshgrid(np.arange(K - 1), np.arange(A), indexing="ij")
    a, b = i * A + j, i * A + (j + 1) % A
    F = [np.stack([a, b, a + A], -1).reshape(-1, 3), np.stack([b, b + A, a + A], -1).reshape(-1, 3)]
    k = np.arange(A)
    F.append(np.stack([np.full(A, K * A), (k + 1) % A, k], 1))
    F.append(np.stack([np.full(A, K * A + 1), (K - 1) * A + k, (K - 1) * A + (k + 1) % A], 1))
    return V, np.concatenate(F)


def _solid(V, F):
    import manifold3d as m3

    if trimesh.Trimesh(V, F, process=False).volume < 0:
        F = F[:, ::-1]
    m = m3.Manifold(m3.Mesh(vert_properties=np.asarray(V, np.float32), tri_verts=np.asarray(F, np.uint32)))
    if m.status() != m3.Error.NoError:
        raise ValueError(f"not a closed surface: {m.status()}")
    return m


def _tube_solid(tube: Tube, grow: float, first: int):
    K = len(tube.C)
    k = np.arange(first, K)
    rings = np.stack([tube.ring(i, grow) for i in k])
    end = tube.C[-1] + tube.T[-1] * (0.012 + grow)
    return _solid(*_closed(rings, tube.C[first], end))


def arm_sheet(tube: Tube):
    """The space between the limb's surface and one a little further out, open at the shoulder end."""
    first = int(np.searchsorted(tube.s, tube.start))
    return _tube_solid(tube, MARGIN + GAP, first) - _tube_solid(tube, MARGIN, max(first - 1, 0))


def leg_divide(mesh, J: dict, hem: float | None = None) -> Divide | None:
    """The surface between the legs, from below the crotch or the hem to the floor. None if they do not touch.
    `hem`: height where bare legs begin, when the photo shows it."""
    need = [f"{s}_{j}" for s in ("left", "right") for j in ("hip", "knee", "ankle")]
    if any(k not in J for k in need):
        return None
    floor = float(mesh.bounds[0, 1])
    hip_y = min(J["left_hip"][1], J["right_hip"][1])
    knee_y = (J["left_knee"][1] + J["right_knee"][1]) / 2
    y = np.arange(hip_y - LEG_JOINED * (hip_y - knee_y), floor - 0.01, -STEP)
    xs, zs, width = [], [], 0.05
    for s in ("left", "right"):
        an = J[f"{s}_ankle"]
        toe = J.get(f"{s}_foot_index", an)
        line = np.array([J[f"{s}_hip"], J[f"{s}_knee"], an, [(an[0] + toe[0]) / 2, floor, (an[2] + toe[2]) / 2]])
        xs.append(np.interp(-y, -line[:, 1], line[:, 0]))
        zs.append(np.interp(-y, -line[:, 1], line[:, 2]))
    X = np.array(xs)
    # depth: where one leg hides the other, only the front one is seen; carry each over from where both show
    apart = np.abs(X[0] - X[1]) > 1.6 * width
    Z = np.array(zs)
    for i in (0, 1):
        o = np.c_[X[i], y, np.full(len(y), mesh.bounds[1, 2] + 1.0)]
        loc, ray, _ = mesh.ray.intersects_location(o, np.tile([0, 0, -1.0], (len(y), 1)), multiple_hits=True)
        mid = np.full(len(y), np.nan)
        for k in range(len(y)):
            z = np.sort(loc[ray == k, 2])[::-1]
            if len(z) >= 2 and z[0] - z[1] < 0.22:
                mid[k] = (z[0] + z[1]) / 2
        ok = apart & np.isfinite(mid)
        if ok.sum() >= 5:
            Z[i] = np.interp(np.arange(len(y)), np.nonzero(ok)[0], mid[ok])
    Z = _smooth(Z.T, 6).T
    mid = np.stack([X.mean(0), Z.mean(0)], 1)
    n = np.stack([X[0] - X[1], Z[0] - Z[1]], 1)
    gap = np.linalg.norm(n, axis=1)
    if gap.min() < 0.02:                     # one leg inside the other: the depths are not known
        n = _smooth(n, 6)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    # solid between the legs? cloth of a skirt lies level with the legs' fronts, touching legs leave a furrow
    centre = np.c_[mid[:, 0], y, mid[:, 1]]
    solid = mesh.contains(centre)
    front = np.fmax(_front(mesh, np.c_[X[0], y]), _front(mesh, np.c_[X[1], y]))
    furrow = front - _front(mesh, np.c_[mid[:, 0], y])
    start = 0
    for k in range(len(y)):
        if solid[k] and not furrow[k] > 0.012 and apart[k]:
            start = k + 1
        elif not solid[k] or furrow[k] > 0.012:
            break
    # the skirt's inside is hollow or filled, but its cloth hides the legs' furrow down to the hem
    cloth = [k for k in range(len(y)) if apart[k] and np.isfinite(furrow[k]) and furrow[k] <= 0.012 and solid[k]]
    if cloth and cloth[-1] > start and np.mean([c < cloth[-1] for c in cloth]) > 0.5:
        run = np.diff(cloth, prepend=cloth[0]) <= 2
        last = cloth[int(np.argmin(run)) - 1] if not run.all() else cloth[-1]
        start = max(start, last + 1)
    if hem is not None:
        start = int(np.searchsorted(-y, -(hem - 0.01)))
    if start >= len(y) - 10 or solid[start:].mean() < 0.04:
        return None
    return Divide(y[start:], mid[start:], n[start:])


def own_feet(mesh, J: dict, d: Divide) -> dict[str, np.ndarray]:
    """Ankle, heel and toe of each foot from its own points only: crossed feet stand within a foot's width."""
    from types import SimpleNamespace

    from ..rig.body import fix_feet

    V = np.asarray(mesh.vertices)
    low = V[V[:, 1] < d.top]
    left = d.side(low) > 0
    out = {}
    for side, mine in (("left", left), ("right", ~left)):
        own = {k: v.copy() for k, v in J.items() if k.startswith(side)}
        if mine.sum() > 20:
            fix_feet(SimpleNamespace(vertices=low[mine]), own)
            out |= {k: own[k] for k in (f"{side}_ankle", f"{side}_heel", f"{side}_foot_index") if k in own}
    return out


def leg_sheet(d: Divide):
    """A strip along the divide, GAP thick, reaching SHEET_HALF to both sides."""
    along = np.stack([-d.n[:, 1], d.n[:, 0]], 1)
    K = len(d.y)
    corners = []
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        q = d.mid + a * SHEET_HALF * along + b * GAP / 2 * d.n
        corners.append(np.c_[q[:, 0], d.y, q[:, 1]])
    rings = np.stack(corners, 1)                                 # (K, 4, 3)
    rings[-1, :, 1] -= 0.02
    return _solid(*_closed(rings, rings[0].mean(0), rings[K - 1].mean(0)))


def hem_height(parts: np.ndarray, proj, J: dict) -> float | None:
    """Height at which cloth ends and bare legs begin, read from the photo's labels; None in trousers."""
    ends = []
    for s in ("left", "right"):
        if f"{s}_hip" not in J or f"{s}_knee" not in J or f"{s}_ankle" not in J:
            return None
        line = np.array([J[f"{s}_hip"], J[f"{s}_knee"], J[f"{s}_ankle"]])
        y = np.arange(line[0, 1], line[2, 1], -0.004)
        px = proj.px(np.c_[np.interp(-y, -line[:, 1], line[:, 0]), y, np.zeros(len(y))]).round().astype(int)
        H, W = parts.shape[:2]
        lab = parts[px[:, 1].clip(0, H - 1), px[:, 0].clip(0, W - 1)]
        skin = np.nonzero(lab == SKIN)[0]
        if len(skin) < 25 or not (lab == CLOTHES).any():
            return None
        ends.append(y[skin[0]])
    return float(min(ends))


def hand_grown_on(mesh: trimesh.Trimesh, J: dict, side: str) -> bool:
    """Whether the hand is one piece with a hip or a skirt: with a slice of the wrist taken out, a free hand comes off
    the body. (How far its rays get says little: a half closed hand blocks its own.)"""
    el, wr, ix = J[f"{side}_elbow"], J[f"{side}_wrist"], J.get(f"{side}_index")
    fore = (wr - el) / max(np.linalg.norm(wr - el), 1e-6)
    d = ix - wr if ix is not None and np.linalg.norm(ix - wr) > 0.02 else fore
    d = d / np.linalg.norm(d)
    m = trimesh.Trimesh(np.asarray(mesh.vertices).round(6), mesh.faces, process=True)     # UV seams closed
    V, E = np.asarray(m.vertices), m.edges_unique

    def along(P, axis):
        t = P @ axis
        return t, np.linalg.norm(P - t[:, None] * axis, axis=1)

    t, r = along(V - wr, d)
    palm = (t > 0.03) & (t < 0.09) & (r < 0.045)
    t, r = along(V - wr, fore)
    for at in (0.0, -0.015, -0.03):                    # the joint is not exact: one clean cut is enough
        gone = (np.abs(t - at) < 0.012) & (r < 0.055)
        e = E[~gone[E].any(1)]
        n, piece = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2), False)
        body = np.bincount(piece[~gone]).argmax()
        hand = palm & ~gone
        if not hand.any() or (piece[hand] == body).mean() < 0.5:
            return False
    return True


def covered_arms(parts: np.ndarray, pose: dict) -> set[str]:
    """Sides whose arm the photo shows in clothes down to near the wrist."""
    H, W = parts.shape
    out = set()
    for side in ("left", "right"):
        a, b, c = (np.array(pose[f"{side}_{j}"][:2]) for j in ("shoulder", "elbow", "wrist"))
        at = np.array([p + t * (q - p) for p, q in ((a, b), (b, c)) for t in (0.3, 0.5, 0.7)]).round().astype(int)
        seen = parts[at[:, 1].clip(0, H - 1), at[:, 0].clip(0, W - 1)]
        if (seen[3:] == CLOTHES).all() and not (seen == SKIN).any():       # hair may hang over the upper arm
            out.add(side)
    return out


def split_limbs(mesh: trimesh.Trimesh, J: dict[str, np.ndarray], hem: float | None = None,
                covered: set[str] = frozenset()) -> Split:
    """Cut touching limbs free. `J`: the joints in the mesh's frame (rig.body.joints_3d). `covered`: arms in long
    sleeves; where such an arm is one with the cloth beside it, a cut would tear the garment: it only gets
    softer weights (assemble.py)."""

    out = Split(mesh)
    sheets = []
    tubes = {side: arm_tube(mesh, J, side) for side in ("left", "right")}
    # the arm that is more one with the cloth first: it tells how the other is to be taken
    for side in sorted(tubes, key=lambda s: np.inf if tubes[s] is None else tubes[s][1].mean()):
        found = tubes[side]
        if found is None:
            continue
        tube, free = found
        wrist = float(np.linalg.norm(J[f"{side}_elbow"] - J[f"{side}_shoulder"])
                      + np.linalg.norm(J[f"{side}_wrist"] - J[f"{side}_elbow"]))
        below = (tube.s > tube.start + 0.04) & (tube.s < wrist - 0.02)
        blocked = 1 - float(free[below].mean())
        if blocked < TOUCHING and not hand_grown_on(mesh, J, side):
            continue
        if side in covered and (blocked > DRAPED or out.draped):       # both sleeves are of one garment
            out.draped.append(side)
            continue
        if 1 - blocked < MIN_FREE:
            out.warnings.append(f"the {side} arm is hidden in the clothes: it cannot be freed from them")
            continue
        sheets.append(arm_sheet(tube))
        out.arms[side] = tube
        at = {"elbow": float(np.linalg.norm(J[f"{side}_elbow"] - J[f"{side}_shoulder"])), "wrist": wrist}
        for j, s in at.items():
            out.joints[f"{side}_{j}"] = np.array([np.interp(s, tube.s, tube.C[:, i]) for i in range(3)])
    if out.draped:                           # the other sleeve of the same garment, its wrist hidden
        out.draped += [s for s in covered if s not in out.draped and s not in out.arms]
    out.legs = leg_divide(mesh, J, hem)
    if out.legs is not None:
        sheets.append(leg_sheet(out.legs))
        out.joints |= own_feet(mesh, J, out.legs)
    if not sheets:
        return out
    solid = _solid(np.asarray(mesh.vertices), np.asarray(mesh.faces))
    for sheet in sheets:
        solid = solid - sheet
    parts = solid.decompose()
    keep = max(parts, key=lambda p: p.volume())
    lost = sum(p.volume() for p in parts) - keep.volume()
    if lost > 0.02 * keep.volume():          # a limb came off whole: something was measured wrong
        out.warnings.append("the touching limbs could not be separated cleanly; the pose is kept as it is")
        return Split(mesh, warnings=out.warnings)
    m = keep.to_mesh()
    out.mesh = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False)
    return out
