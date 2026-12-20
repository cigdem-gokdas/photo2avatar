"""Full-body skeleton: joints from the photo's pose landmarks, placed inside the statue.

The photo gives each joint's x and y (MediaPipe Pose on person.png, which the statue lines up with through
the post.json projection); its depth is the middle of the statue's cross-section under that pixel. The arms
and legs get bones in the photo's pose; assemble.py then skins the statue to them, turns the limbs to the
template's A-pose (the pose TalkingHead's bone axes assume) and makes that the rest pose.
"""

from __future__ import annotations

import numpy as np
import trimesh

from ..post.align import Projection

MIN_VISIBILITY = 0.3
LIMB_JOINTS = ("shoulder", "elbow", "wrist", "index", "hip", "knee", "ankle", "heel", "foot_index")
# the template's limb bones that are re-posed; their children (fingers, toe ends) follow rigidly
ARM = ("Shoulder", "Arm", "ForeArm", "Hand")
LEG = ("UpLeg", "Leg", "Foot", "ToeBase")


def _section_depth(mesh: trimesh.Trimesh, xy: np.ndarray, mode: str) -> float | None:
    """z of the joint under (x, y): the middle of the first solid span along a ray from the front ("limb"),
    or the middle of the whole cross-section ("torso")."""
    z0 = mesh.bounds[1, 2] + 1.0
    locs, _, _ = mesh.ray.intersects_location([[xy[0], xy[1], z0]], [[0.0, 0.0, -1.0]], multiple_hits=True)
    if len(locs) < 2:
        return None
    z = np.sort(locs[:, 2])[::-1]            # front to back
    return float((z[0] + z[1]) / 2) if mode == "limb" else float((z[0] + z[-1]) / 2)


def _nearest_depth(mesh: trimesh.Trimesh, xy: np.ndarray, r: float = 0.03) -> float:
    """Fallback when the ray misses (the landmark sits just outside the silhouette): mean z of the vertices
    closest in x/y."""
    d = np.hypot(mesh.vertices[:, 0] - xy[0], mesh.vertices[:, 1] - xy[1])
    near = d < max(r, float(np.partition(d, 50)[50]))
    return float(mesh.vertices[near, 2].mean())


def joints_3d(mesh: trimesh.Trimesh, pose: dict, proj: Projection,
              ankle_height: float = 0.08) -> dict[str, np.ndarray]:
    """{"left_elbow": (x, y, z), ...} in the statue's frame (glTF, metres) for the visible limb joints;
    ankle_height: the template's, scaled (ankles sit inside the foot, the photo cannot say where)."""
    out = {}
    for side in ("left", "right"):
        for j in LIMB_JOINTS:
            k = f"{side}_{j}"
            if k not in pose or pose[k][2] < MIN_VISIBILITY:
                continue
            xy = proj.unproject(np.array([pose[k][:2]]))[0]
            mode = "torso" if j in ("shoulder", "hip") else "limb"
            z = _section_depth(mesh, xy, mode)
            out[k] = np.array([xy[0], xy[1], _nearest_depth(mesh, xy) if z is None else z])
    fix_feet(mesh, out, ankle_height)
    return out


def fix_feet(mesh: trimesh.Trimesh, J: dict[str, np.ndarray], ankle_height: float = 0.08) -> None:
    """Toes and heels from the statue, not the photo: a camera above the feet puts the toes too low and their
    depth is a guess. Toe tip = the foremost point of the foot near the floor, heel = the rearmost."""
    V = mesh.vertices
    floor = float(V[:, 1].min())
    for side in ("left", "right"):
        an = J.get(f"{side}_ankle")
        if an is None:
            continue
        foot = V[(V[:, 1] < floor + 0.6 * max(an[1] - floor, 0.02)) & (np.abs(V[:, 0] - an[0]) < 0.07)]
        if len(foot) < 20:
            continue
        toe, heel = foot[foot[:, 2].argmax()], foot[foot[:, 2].argmin()]
        J[f"{side}_foot_index"] = np.array([toe[0], floor + 0.02, toe[2] - 0.015])
        J[f"{side}_heel"] = np.array([heel[0], floor + 0.02, heel[2] + 0.015])
        J[f"{side}_ankle"] = np.array([an[0], floor + ankle_height, heel[2] + 0.05])


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:                        # opposite: any perpendicular axis
        p = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _children(names: list[str], parents: dict[str, str], root: str) -> list[str]:
    out, todo = [], [root]
    while todo:
        n = todo.pop()
        kids = [c for c in names if parents.get(c) == n]
        out += kids
        todo += kids
    return out


def place_limbs(names: list[str], parents: dict[str, str], heads: np.ndarray, tails: np.ndarray,
                tpl_heads: np.ndarray, tpl_tails: np.ndarray, s: float, J: dict[str, np.ndarray]) -> list[str]:
    """Move the limb bones (in place, glTF coordinates) onto the joints J; the torso stays where the face fit
    put it, except Hips, which goes between the hip joints. Returns the limb bones that were placed (their
    A-pose directions are the template's)."""
    idx = {n: i for i, n in enumerate(names)}
    placed = []

    def move_subtree(bone: str, R: np.ndarray, pivot_old: np.ndarray, pivot_new: np.ndarray):
        """Children of `bone` follow it rigidly (template offsets, rotated by R)."""
        for c in _children(names, parents, bone):
            i = idx[c]
            heads[i] = pivot_new + s * (tpl_heads[i] - pivot_old) @ R.T
            tails[i] = pivot_new + s * (tpl_tails[i] - pivot_old) @ R.T

    def set_bone(bone: str, head: np.ndarray, tail: np.ndarray):
        i = idx[bone]
        heads[i], tails[i] = head, tail
        placed.append(bone)

    for side, Side in (("left", "Left"), ("right", "Right")):
        sh, el, wr, ix = (J.get(f"{side}_{j}") for j in ("shoulder", "elbow", "wrist", "index"))
        if sh is not None and el is not None and wr is not None:
            clav = idx[f"{Side}Shoulder"]
            set_bone(f"{Side}Shoulder", heads[clav].copy(), sh)
            set_bone(f"{Side}Arm", sh, el)
            set_bone(f"{Side}ForeArm", el, wr)
            h = idx[f"{Side}Hand"]
            hand_len = s * np.linalg.norm(tpl_tails[h] - tpl_heads[h])
            d = (ix - wr) if ix is not None and np.linalg.norm(ix - wr) > 1e-3 else (wr - el)
            d = d / np.linalg.norm(d)
            set_bone(f"{Side}Hand", wr, wr + hand_len * d)
            R = _rotation_between(tpl_tails[h] - tpl_heads[h], d)
            move_subtree(f"{Side}Hand", R, tpl_heads[h], wr)
        hp, kn, an, ft = (J.get(f"{side}_{j}") for j in ("hip", "knee", "ankle", "foot_index"))
        if hp is not None and kn is not None and an is not None:
            set_bone(f"{Side}UpLeg", hp, kn)
            set_bone(f"{Side}Leg", kn, an)
            if ft is not None:
                # the template's foot (its slope and length, which TalkingHead's foot rotations assume) turned
                # to the photo's heading; a foot shaped from the photo pointed its toes down once re-posed
                f_ = idx[f"{Side}Foot"]
                fwd = ft - an
                ang = np.arctan2(fwd[0], fwd[2]) - np.arctan2(*(tpl_tails[f_] - tpl_heads[f_])[[0, 2]])
                c, sn = np.cos(ang), np.sin(ang)
                Ry = np.array([[c, 0, sn], [0, 1, 0], [-sn, 0, c]])
                set_bone(f"{Side}Foot", an, an + s * Ry @ (tpl_tails[f_] - tpl_heads[f_]))
                toe = idx[f"{Side}ToeBase"]
                ball = tails[f_].copy()
                set_bone(f"{Side}ToeBase", ball, ball + s * Ry @ (tpl_tails[toe] - tpl_heads[toe]))
                move_subtree(f"{Side}ToeBase", Ry, tpl_heads[toe], ball)
    # Hips between the hip joints; the buttocks follow it
    if "left_hip" in J and "right_hip" in J:
        i = idx["Hips"]
        new = (J["left_hip"] + J["right_hip"]) / 2
        shift = new - heads[i]
        heads[i], tails[i] = new, tails[i] + shift
        for b in ("LeftButtock", "RightButtock"):
            heads[idx[b]] += shift
            tails[idx[b]] += shift
        # Spine and Spine1 spread between the new Hips and Spine2 (which the face fit placed)
        s2 = heads[idx["Spine2"]]
        th, t2 = tpl_heads[idx["Hips"]], tpl_heads[idx["Spine2"]]
        for b in ("Spine", "Spine1"):
            k = idx[b]
            f = (tpl_heads[k, 1] - th[1]) / max(t2[1] - th[1], 1e-6)
            old = heads[k].copy()
            heads[k] = new + f * (s2 - new) + s * (tpl_heads[k] - (th + f * (t2 - th)))
            tails[k] = heads[k] + s * (tpl_tails[k] - tpl_heads[k])
            if b == "Spine1":
                for c in ("LeftBreast", "RightBreast"):
                    heads[idx[c]] += heads[k] - old
                    tails[idx[c]] += heads[k] - old
    return placed
