"""Face rig and skeleton: the textured statue becomes a talking avatar.

The face, eyes, mouth and skeleton come from a template (an MPFB human, CC0, with our own skeleton) fitted to the
statue; clothes are the statue's own surface, hair is locks laid over the statue's (hair.py), both skinned to
the skeleton.

    avatar/avatar.glb   Mixamo bone names, 52 ARKit + 15 Oculus viseme morphs, LeftEye/RightEye bones
    avatar/rig.json     fit quality, chosen eye texture, timings
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import Delaunay, cKDTree

from .. import blender
from ..post import BROWS, EAR_L, EAR_R, load_landmarks
from ..post.texture import save_png, welded
from .fit import CHIN, HOLE_INSET_M, Fit, closest_within, fit, regions, sstep
from .jaw import END, chin_front, clean_neck, hidden_skin, settle, spare, to_end, under_jaw
from .shoes import SHOE_ASSET, build_shoes, shoe_colour
from .template import Template, ensure_template
from .texture import (
    even_tone,
    eye_texture_iris,
    head_texture,
    iris_rgb,
    paint_skin,
    pick_eye_texture,
    recolour_eye,
    tone_texture,
)

COVER_M = 0.015          # statue surface this close to the template face is replaced by it
EYE_COVER_M = 0.006      # ... and this close to an eyeball
HAIR_LABEL = 1           # prep's part labels
SKIN_GRAIN = 0.08            # natural log: pores and fine lines, no mole twice
BODY_SKIN, FACE_LABEL = 2, 3
SHELL_DIVE_M = 0.0025    # depth the statue's cut edge reaches under the template face ...
SHELL_DIVE_FADE_M = 0.008  # ... back to the surface over this distance from the cut
SCRAP = 0.006             # m off the head within which the statue's skin is left out beside the face
TUCK_FADE, TUCK_UNDER = 0.02, 0.001        # m over which the statue's cut skin is laid under the head, and how deep
SKIN_LAY_M = 0.02         # ... and beside it bare skin is laid onto the template over this distance
MIN_SHELL_ISLAND = 300   # faces; smaller statue pieces left inside the face are dropped
NECK_R = 0.062           # m from the neck's axis: template below the neck joint further out is shoulder
SKIN_MIN_SAT = 0.15      # forearm texels that count as skin for the hands' colour
DEFAULT_IRIS = np.array([0.36, 0.24, 0.17])
# the mouth's inside and the lashes: file, gain per channel in linear light, size. A viewer has no shadow
# inside the mouth, so MPFB's textures lit up there: a bright pink tongue, blown-out teeth, grey lashes
INNER_TEXTURES = {"teeth": ("teeth/teeth_base/teeth.png", (0.42, 0.38, 0.34), 1024),
                  "tongue": ("tongue/tongue01/tongue01_diffuse.png", (0.12, 0.065, 0.07), 512),
                  "lashes": ("eyelashes/eyelashes01/eyelashes01.png", (0.05, 0.04, 0.04), 512)}
HAND_SKIN = "young_caucasian_female/young_lightskinned_female_diffuse.png"   # MPFB CC0, tinted per photo


def photo_hair(prep_dir: Path, post: dict, statue: trimesh.Trimesh):
    """A test for points on the statue that the photo shows as hair (a fringe over the forehead or an eye), or
    None without a part map or projection. Only the surface the camera sees counts: the photo says nothing
    about what lies behind it."""
    from PIL import Image

    from ..post.align import Projection

    pr = post.get("projection")
    if pr is None or not (prep_dir / "parts.png").exists():
        return None
    hair = np.asarray(Image.open(prep_dir / "parts.png")) == HAIR_LABEL
    proj = Projection(pr["s"], pr["cx"], pr["cy"], pr.get("iou", 0.0))
    H, W = hair.shape

    def hair_at(P):
        P = np.asarray(P, float)
        uv = np.round(proj.px(P)).astype(int)
        out = hair[uv[:, 1].clip(0, H - 1), uv[:, 0].clip(0, W - 1)].copy()
        i = np.nonzero(out)[0]
        if len(i):
            loc, ray, _ = statue.ray.intersects_location(P[i] + [0, 0, 1e-3], np.tile([0.0, 0.0, 1.0], (len(i), 1)))
            deep = np.zeros(len(i))
            np.maximum.at(deep, ray, loc[:, 2] - P[i][ray, 2])
            out[i] = deep < 0.01
        return out

    return hair_at


def photo_beard(prep_dir: Path) -> np.ndarray | None:
    """The beard's pixels in the prepared photo, None without a beard or without part labels."""
    from PIL import Image

    from ..post.beard import beard_mask

    if not (prep_dir / "parts.png").exists():
        return None
    rgba = np.asarray(Image.open(prep_dir / "person.png").convert("RGBA"), np.float32) / 255
    marks = np.array(json.loads((prep_dir / "face.json").read_text())["landmarks"], float)
    return beard_mask(rgba, np.asarray(Image.open(prep_dir / "parts.png")), marks)


def slim_sides(statue: trimesh.Trimesh, weight: np.ndarray, f: Fit, prep_dir: Path, post: dict) -> np.ndarray:
    """outline.pull_in for this photo: the statue's hidden skin (weight, per vertex) and the face it shows."""
    from PIL import Image

    from ..post.align import Projection
    from .outline import pull_in

    pr = post["projection"]
    face = json.loads((prep_dir / "face.json").read_text())
    proj = Projection(pr["s"], pr["cx"], pr["cy"], pr.get("iou", 0.0))
    V, parts = np.asarray(statue.vertices), np.asarray(Image.open(prep_dir / "parts.png"))
    uv = np.round(proj.px(V)).astype(int)
    shows = parts[uv[:, 1].clip(0, parts.shape[0] - 1), uv[:, 0].clip(0, parts.shape[1] - 1)] == FACE_LABEL
    skin = even(V, np.maximum(weight, shows))
    return pull_in(V, skin, proj.unproject(np.array(face["landmarks"], float)[:, :2]), f.landmarks,
                   face.get("yaw_deg", 0.0))


def tuck(shell: trimesh.Trimesh, drop: np.ndarray, share: np.ndarray, head: trimesh.Trimesh) -> np.ndarray:
    """The shell's vertices with the skin at the edge of the faces `drop` laid just under the head: the cut runs from
    triangle to triangle, and where it stood off the head one saw its teeth."""
    V, F = np.array(shell.vertices, float), np.asarray(shell.faces)
    gone, stay = np.zeros(len(V), bool), np.zeros(len(V), bool)
    gone[F[drop]] = stay[F[~drop]] = True
    inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)[1].ravel()       # islands of the texture share places
    n = inv.max() + 1
    edge = ((np.bincount(inv, gone, n) > 0) & (np.bincount(inv, stay, n) > 0))[inv] & (share < 0.5)
    if not edge.any():
        return V
    far = cKDTree(V[edge]).query(V, distance_upper_bound=TUCK_FADE)[0]
    i = np.nonzero(np.isfinite(far) & (share < 0.5))[0]
    c, off, tri = trimesh.proximity.closest_point(head, V[i])
    w = (1 - sstep(0.2 * TUCK_FADE, TUCK_FADE, far[i])) * (off < TUCK_FADE)
    V[i] += w[:, None] * (c - TUCK_UNDER * head.face_normals[tri] - V[i])
    return V


def over_face(shell: trimesh.Trimesh, head: trimesh.Trimesh, low: float, back: float) -> np.ndarray:
    """Faces of the statue just off the head, above `low` and in front of z = `back`: the jaw, not the neck. The head
    under them is whole and moves with the mouth; they were scraps that stayed behind when it talked."""
    mid = np.asarray(shell.triangles_center)
    i = np.nonzero((mid[:, 1] > low) & (mid[:, 2] > back))[0]
    out = np.zeros(len(mid), bool)
    if len(i):
        edges, count = np.unique(head.edges_sorted, axis=0, return_counts=True)
        c, off, _ = trimesh.proximity.closest_point(head, mid[i])
        out[i] = (off < SCRAP) & (cKDTree(head.vertices[np.unique(edges[count == 1])]).query(c)[0] > 0.001)
    return out


def bare_ears(shell: trimesh.Trimesh, share: np.ndarray, L: np.ndarray) -> np.ndarray:
    """The share of hair without locks on an ear that shows: where most of the ear is skin, all of it is."""
    V, F = np.asarray(shell.vertices), np.asarray(shell.faces)
    share, middle = np.array(share, float), L[[EAR_L, EAR_R], 0].mean()
    for ear in L[[EAR_L, EAR_R]]:
        out = (V[:, 0] - middle) / (ear[0] - middle)
        near = (out > 0.95) & (np.abs(V[:, 1] - ear[1]) < 0.035) & (np.abs(V[:, 2] - ear[2] + 0.015) < 0.025)
        whole = near | ((out > 1.0) & (np.abs(V[:, 1] - ear[1]) < 0.045) & (np.abs(V[:, 2] - ear[2] + 0.025) < 0.035))
        f = near[F].all(1)
        if f.any() and np.average(share[F[f]].mean(1), weights=shell.area_faces[f]) < 0.5:
            share[whole] = 0.0
    return share


def own_hair(shell, share, head, X, T, tpl, reg, L, beard):
    """rig/hair.py: locks for the statue's hair, and all skin on the head below them. beard: (n,) 0-1 on the
    head, left as it is. Also returns the new hair's points, or None when there is too little hair for this."""
    from .hair import bare_head, dress

    chin = L[CHIN, 1]
    use = reg["keep"]
    P = X[use & (X[:, 1] > chin - 0.02)]
    mid = np.asarray(shell.triangles_center)
    # the statue's skin round the head goes; its neck stays, which may be wider than the template's
    ears = np.nanmean(L[[EAR_L, EAR_R]], 0)
    half = max(abs(L[EAR_L, 0] - L[EAR_R, 0]) / 2, 1e-3)
    aside = sstep(0.8, 0.95, np.abs(mid[:, 0] - ears[0]) / half)          # the ears themselves go whole
    back = sstep(0.0, 0.02, ears[2] - mid[:, 2]) * (1 - aside)
    from_ = chin + back * (ears[1] - 0.01 - chin)              # from the jaw's edge; behind it, from the ears' height
    drop = cKDTree(P).query(mid)[0] < 0.03 * ((mid[:, 1] - from_) / 0.03).clip(0, 1)
    share = bare_ears(shell, share, L)
    before = np.array(shell.vertices)
    surface = trimesh.Trimesh(X, T[use[T].all(1)], process=False)
    scraps = over_face(shell, surface, chin + 0.012, ears[2] - 0.01)
    shell.vertices = tuck(shell, drop, share, surface)
    drop |= scraps
    V = np.asarray(shell.vertices)
    if (share > 0.5).any() and np.percentile(V[share > 0.5, 1], 5) > chin - 0.02:
        # short hair ends at the ears: what is on the jaw is beard or shadow
        share[(V[:, 1] < ears[1] - 0.025) & (V[:, 1] > chin) & (V[:, 2] > ears[2] - 0.02)] = 0.0
    from ..post.texture import bilinear

    front = reg["inside"] & (reg["oval_d"] > 0.012)
    at = tpl.head_uv.reshape(-1, 2)[front[T].ravel()] * len(head)
    skin = np.median(bilinear(head, np.c_[at[:, 0], len(head) - at[:, 1]]), 0)
    made = dress(shell, share, L, drop, skin, P)
    if made is None:
        shell.vertices = before
        return shell, head, None
    shell, volume = made
    sure = front | (reg["under"] & (np.abs(X[:, 0] - L[CHIN, 0]) < 0.03)) | (beard > 0.1)
    head = bare_head(head, X, T, tpl.head_uv, use, sure | reg["eyes"] | reg["mouth"], volume,
                     L[10, 1] + 0.01, ears[2] - 0.03)
    return shell, head, volume.metadata["hair"]


def shell_faces(statue: trimesh.Trimesh, f: Fit, tpl: Template, reg: dict,
                hair: np.ndarray | None = None) -> np.ndarray:
    """Statue faces to keep: everything except what the template face (and eyes) now cover. `hair`: statue
    vertices the photo shows as hair; they stay."""
    X, T = f.verts["body"], tpl.data["body/tris"]
    keep_t = T[reg["keep"][T].all(1)]
    cover = reg["inside"] & (reg["oval_d"] > HOLE_INSET_M)
    if "jaw" in reg:
        cover |= reg["jaw"]
    face_mesh = trimesh.Trimesh(X, keep_t, process=False)
    eyes = trimesh.Trimesh(f.verts["eyes"], tpl.data["eyes/tris"], process=False)
    V = statue.vertices
    # dense samples of the template face (vertices, edge midpoints, centroids) are enough at COVER_M
    # (of the whole head: a point belongs to the face when the nearest part of the head is the face, at any
    # small distance; a tight distance left strips of statue skin where the fit smooths over a crease, beside
    # the nose and on the chin, and they stood still while the face moved)
    edges, used = face_mesh.edges_unique, np.unique(keep_t)
    pts = np.vstack([X[used], X[edges].mean(1), face_mesh.triangles_center])
    nrm = np.vstack([face_mesh.vertex_normals[used],
                     face_mesh.vertex_normals[edges].mean(1), face_mesh.face_normals])
    over = np.r_[cover[used], cover[edges].all(1), cover[keep_t].all(1)]
    d1, i1 = cKDTree(pts).query(V)
    agree = over[i1] & ((statue.vertex_normals * nrm[i1]).sum(1) > -0.2)
    E = eyes.vertices
    d2, _ = cKDTree(np.vstack([E, eyes.triangles_center])).query(V)
    limit, low = np.full(len(pts), COVER_M), np.zeros(len(pts), bool)
    if "jaw" in reg:                                  # down the neck both surfaces lie together: no gap beyond the last
        y = np.r_[tpl.data["body/verts"][used, 1], tpl.data["body/verts"][edges, 1].mean(1),
                  tpl.data["body/verts"][keep_t, 1].mean(1)]
        low = np.r_[reg["jaw"][used], reg["jaw"][edges].any(1), reg["jaw"][keep_t].any(1)]
        limit[low] = np.interp(y[low], [reg["chin_y"] - 0.012, reg["chin_y"] - 0.002], [0.008, COVER_M])
    gone = (agree & (d1 < limit[i1])) | (d2 < EYE_COVER_M)
    if hair is not None:
        gone &= ~hair
    # on the neck a face goes only when all of it is covered: the two surfaces have to overlap there
    neck = low[i1]
    keep = ~((gone & ~neck)[statue.faces].any(1) | gone[statue.faces].all(1))
    # drop small islands left inside the face
    # (statue vertices are split along UV seams: label components on the position-welded mesh)
    sub, _ = welded(trimesh.Trimesh(statue.vertices, statue.faces[keep], process=False))
    labels = trimesh.graph.connected_component_labels(sub.face_adjacency, node_count=len(sub.faces))
    counts = np.bincount(labels)
    idx = np.where(keep)[0]
    keep[idx[counts[labels] < MIN_SHELL_ISLAND]] = False
    return keep


def dive_shell(statue: trimesh.Trimesh, keep: np.ndarray, body: trimesh.Trimesh, skin: np.ndarray | None = None
               ) -> trimesh.Trimesh:
    """The statue with its cut edge (the border of the faces in `keep`) taken under the template surface
    `body`: SHELL_DIVE_M behind it at the edge, fading to no change SHELL_DIVE_FADE_M away. Depths are measured
    from the template itself, not from the statue: the face is fitted to the statue only to within a
    millimetre or so, and an edge pushed a fixed distance in from the statue was left in front of the face
    wherever the fit came out deeper, a jagged step that rendered as a dark crack along the seam.
    `skin`: vertices of bare skin; they are laid onto the template's clean cheek as well, along
    its normals; the folds of the statue there looked like flakes along the face."""
    out = statue.copy()
    weld, inv = welded(statue)

    def edges(faces):
        e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
        return e[:, 0].astype(np.int64) * len(weld.vertices) + e[:, 1]

    # the cut: edges of kept faces that a removed face shares (the statue's own open borders stay put)
    kept, cut = edges(weld.faces[keep]), edges(weld.faces[~keep])
    u, cnt = np.unique(kept, return_counts=True)
    once = u[cnt == 1]
    once = once[np.isin(once, cut)]
    border = np.unique(np.r_[once // len(weld.vertices), once % len(weld.vertices)])
    if not len(border) or not len(body.faces):
        return out
    V = np.asarray(statue.vertices)
    to_edge, _ = cKDTree(weld.vertices[border]).query(V)
    near = np.where(to_edge < SHELL_DIVE_FADE_M)[0]
    c, dist, tri = trimesh.proximity.closest_point(body, V[near])
    n = body.face_normals[tri]
    depth = SHELL_DIVE_M * (1 - sstep(0.0, SHELL_DIVE_FADE_M, to_edge[near]))
    # only where the template lies over the statue (not across the head, nor facing away from it)
    over = (dist < COVER_M) & ((np.asarray(statue.vertex_normals)[near] * n).sum(1) > 0.2)
    push = np.where(over, np.clip(((V[near] - c) * n).sum(1) + depth, 0, None), 0.0)
    Vn = V.copy()
    Vn[near] -= push[:, None] * n
    if skin is not None:
        i = np.nonzero(skin & (to_edge < SKIN_LAY_M))[0]
        if len(i):
            c, dist, tri = trimesh.proximity.closest_point(body, V[i])
            n = body.face_normals[tri]
            depth = SHELL_DIVE_M * (1 - sstep(0.0, SHELL_DIVE_FADE_M, to_edge[i]))
            w = (1 - sstep(0.5 * SKIN_LAY_M, SKIN_LAY_M, to_edge[i])) * (1 - sstep(0.5 * COVER_M, COVER_M, dist))
            Vn[i] += (w * (((c - Vn[i]) * n).sum(1) - depth))[:, None] * n
    # coincident copies (UV seams) move together
    _, first = np.unique(inv, return_index=True)
    Vn = Vn[first][inv]
    out.vertices = Vn
    return out


def neck_column(V: np.ndarray, neck: np.ndarray) -> np.ndarray:
    """Template vertices that belong to a head and neck: all above the neck joint, below it only those round its
    axis. The rest of that slice are the tops of the shoulders, two flaps 15 cm to either side: hidden under
    the statue in the rest pose, they came out like wings beside the collar as soon as the shoulders moved."""
    return (V[:, 1] > neck[1]) | (np.hypot(V[:, 0] - neck[0], V[:, 2] - neck[2]) < NECK_R)


def hand_skin(rgba: np.ndarray, parts: np.ndarray, pose: dict | None) -> np.ndarray:
    """The photo's skin colour nearest the hands: body skin along the forearms' lower halves (the hand itself
    is often in shadow or against the clothes), else the hands' own lit part, else all body skin (which may be
    tanned legs), else face skin."""
    ok = rgba[..., 3] > 0.9
    H, W = parts.shape[:2]
    if pose:
        yy, xx = np.mgrid[0:H, 0:W]
        near = np.zeros((H, W), bool)
        for side in ("left", "right"):
            e, w = pose.get(f"{side}_elbow"), pose.get(f"{side}_wrist")
            if not e or not w or min(e[2], w[2]) < 0.5:
                continue
            a, b = np.array(w[:2]), np.array(e[:2])
            ab = b - a
            L2 = max(float(ab @ ab), 1.0)
            t = (((xx - a[0]) * ab[0] + (yy - a[1]) * ab[1]) / L2).clip(0.15, 0.5)   # clear of the hand
            dist = np.hypot(xx - (a[0] + t * ab[0]), yy - (a[1] + t * ab[1]))
            near |= dist < 0.2 * np.sqrt(L2)
        m = near & ok & (parts == 2)
        if m.sum() > 100 and m.sum() > 0.6 * (near & ok).sum():                  # bare forearms, not sleeves
            return np.median(rgba[m][:, :3], 0), True
        hand = np.zeros((H, W), bool)
        for side in ("left", "right"):
            w, i = pose.get(f"{side}_wrist"), pose.get(f"{side}_index")
            if not w or not i or min(w[2], i[2]) < 0.5:
                continue
            a, b = np.array(w[:2]), np.array(i[:2])
            hand |= np.hypot(xx - (a + b)[0] / 2, yy - (a + b)[1] / 2) < 0.9 * np.linalg.norm(b - a)
        m = hand & ok & (parts == 2)
        if m.sum() > 60:
            px = rgba[m][:, :3]
            lum = px.sum(1)
            return np.median(px[lum >= np.median(lum)], 0), False
    for labels in ((2,), (3,)):
        m = ok & np.isin(parts, labels)
        if m.sum() > 200:
            return np.median(rgba[m][:, :3], 0), False
    return np.array([0.75, 0.6, 0.52]), False


SAME_SKIN = 28           # Lab distance from the photo's skin up to which a forearm's texel is skin


def forearm_albedo(statue: trimesh.Trimesh, joints: dict, like: np.ndarray | None = None) -> np.ndarray | None:
    """Median of the statue's own texture around the forearms' lower halves: the hands then match the arms
    they join, whatever the photo-to-texture step did to the colour. `like`: the photo's skin as albedo; a red
    dress beside the arm passes every rule for skin but this one."""
    vis = statue.visual
    img = getattr(getattr(vis, "material", None), "baseColorTexture", None)
    if img is None or getattr(vis, "uv", None) is None:
        return None
    tex = np.asarray(img.convert("RGB"), np.float64) / 255
    H, W = tex.shape[:2]
    V, uv = np.asarray(statue.vertices), np.asarray(vis.uv)
    sel = np.zeros(len(V), bool)
    for side in ("left", "right"):
        if f"{side}_wrist" not in joints or f"{side}_elbow" not in joints:
            continue
        w, e = np.array(joints[f"{side}_wrist"]), np.array(joints[f"{side}_elbow"])
        ab = e - w
        t = ((V - w) @ ab / max(float(ab @ ab), 1e-9)).clip(0.15, 0.5)
        sel |= np.linalg.norm(V - (w + t[:, None] * ab), axis=1) < 0.25 * np.linalg.norm(ab)
    if sel.sum() < 50:
        return None
    px = tex[((1 - uv[sel, 1]) * (H - 1)).round().astype(int).clip(0, H - 1),
             (uv[sel, 0] * (W - 1)).round().astype(int).clip(0, W - 1)]
    # skin only: an arm hanging against the body also samples the clothes beside it (grey leggings made a
    # grey hand)
    mx, mn = px.max(1), px.min(1)
    skin = (px[:, 0] >= px[:, 1]) & (px[:, 1] >= px[:, 2]) & ((mx - mn) / np.maximum(mx, 1e-6) > SKIN_MIN_SAT)
    if skin.sum() >= 0.2 * len(px) and skin.sum() >= 30:
        px = px[skin]
    if like is not None:
        from ..post.hidden import to_lab

        close = np.linalg.norm(to_lab(px) - to_lab(np.asarray(like)[None]), axis=1) < SAME_SKIN
        if close.sum() < 30:
            return None
        px = px[close]
    return np.median(px, 0)


def template_hand_uv(tpl) -> np.ndarray:
    """UVs of the template's hand triangles (beyond the wrists), where the hands sample the skin texture."""
    d = tpl.data
    names = list(d["bones/names"])
    V, T = d["body/verts"], d["body/tris"]
    hand = np.zeros(len(V), bool)
    for side in ("Left", "Right"):
        wx = d["bones/head"][names.index(side + "Hand")][0]
        hand |= V[:, 0] * np.sign(wx) > abs(wx)
    return d["body/uv"][hand[T].all(1)].reshape(-1, 2)


WRIST_FADE = 0.06        # m past the wrist over which the hand's texture takes over from the arm's colour


def template_wrist(tpl) -> tuple[np.ndarray, np.ndarray]:
    """The template's triangles from the lower forearm to the fingertips: (UVs, distance past the wrist)."""
    d = tpl.data
    names = list(d["bones/names"])
    V, T = d["body/verts"].astype(float), d["body/tris"]
    along = np.full(len(V), -np.inf)
    for side in ("Left", "Right"):
        w, e = (d["bones/head"][names.index(side + b)].astype(float) for b in ("Hand", "ForeArm"))
        u = (w - e) / np.linalg.norm(w - e)
        near = np.linalg.norm(V - w - np.outer((V - w) @ u, u), axis=1) < 0.15
        along = np.where(near & (V[:, 0] * np.sign(w[0]) > 0), np.maximum(along, (V - w) @ u), along)
    on = (along[T] > -0.06).all(1)
    return d["body/uv"][on].astype(float), along[T[on]]


def hand_texture(rgba: np.ndarray, parts: np.ndarray, base_png: Path, out_png: Path, pose: dict | None = None,
                 arm_albedo: np.ndarray | None = None, size: int = 1024, hand_uv: np.ndarray | None = None,
                 wrist: tuple | None = None) -> list:
    """MPFB's CC0 skin texture (for the template hands, which keep the template's UVs) tinted in linear light
    to the skin colour near the hands: the statue's bare forearms when the photo shows them, else the photo's
    skin. wrist (template_wrist): fades the texture into that colour at the wrist. Returns that colour."""
    from PIL import Image

    from ..post.texture import skin_chroma, to_albedo
    from .texture import rasterize

    rgb, bare_forearm = hand_skin(rgba, parts, pose)
    target = arm_albedo if bare_forearm and arm_albedo is not None else to_albedo(rgb, skin_chroma(rgb))
    lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)  # noqa: E731
    if Path(base_png).exists():
        base = np.asarray(Image.open(base_png).convert("RGB").resize((size, size), Image.LANCZOS), np.float64) / 255
    else:                                        # an MPFB data layout without that skin: a flat colour
        base = np.full((size, size, 3), 0.7)
    bl = lin(base)
    if hand_uv is not None and len(hand_uv) > 50:     # the hands' own part of the skin: lighter than the rest
        px = (hand_uv * (size - 1)).round().astype(int).clip(0, size - 1)
        ref = np.median(bl[size - 1 - px[:, 1], px[:, 0]], 0)
    else:
        ref = np.median(bl[bl.sum(-1) > 0.15], 0)
    gain = np.tile(lin(target) / np.maximum(ref, 1e-4), (size, size, 1))
    if wrist is not None:
        # at the wrist the texture's own broad light and dark give way to the arm's plain colour, or the hand
        # starts in a slightly different tone all round
        uv3, along = wrist
        tid, bary = rasterize(uv3, size)
        on = tid >= 0
        f = np.zeros((size, size))
        f[on] = 1 - sstep(0.0, WRIST_FADE, np.einsum("ij,ij->i", bary[on], along[tid[on]]))
        _, (iy, ix) = ndimage.distance_transform_edt(~on, return_indices=True)
        f = f[iy, ix][..., None]
        weight = ndimage.gaussian_filter(on.astype(float), size / 80)
        broad = np.stack([ndimage.gaussian_filter(np.where(on, bl[..., c], 0), size / 80) for c in range(3)], -1)
        broad = np.where(weight[..., None] > 0.02, broad / np.maximum(weight, 0.02)[..., None], ref)
        gain = gain * (1 - f) + lin(target) / np.maximum(broad, 1e-4) * f
    out = (bl * gain).clip(0, 1)
    out = np.where(out <= 0.0031308, out * 12.92, 1.055 * out ** (1 / 2.4) - 0.055)
    save_png(out, out_png)
    return target.round(4).tolist()


def lip_rim(T: np.ndarray, mouth: np.ndarray, lips: np.ndarray) -> np.ndarray:
    """(n,) 1 on the lips and on the vertices next to the mouth's lining."""
    rim = np.zeros(len(mouth), bool)
    rim[T[mouth[T].any(1)]] = True
    return ((rim & ~mouth) | lips).astype(float)


def ear_flap(V: np.ndarray, N: np.ndarray, statue: trimesh.Trimesh, near: np.ndarray) -> np.ndarray:
    """Of the `near` vertices, those on the ear itself: where the statue is thin, a little way round, and what
    the thin rim encloses (the ear's hollow, which is as deep as the skull behind it)."""
    i = np.nonzero(near)[0]
    out = np.zeros(len(V), bool)
    if not len(i):
        return out
    o = V[i] - N[i] * 1e-3
    loc, ray, _ = statue.ray.intersects_location(o, -N[i], multiple_hits=False)
    thin = i[ray[np.linalg.norm(loc - o[ray], axis=1) < 0.015]]
    if len(thin):
        out[i] = cKDTree(V[thin]).query(V[i])[0] < 0.005
        side = V[thin][:, [2, 1]]                              # seen from the side
        if len(thin) > 10 and np.linalg.matrix_rank(side - side.mean(0)) == 2:
            out[i] |= (Delaunay(side).find_simplex(V[i][:, [2, 1]]) >= 0) & (N[i, 0] * np.sign(V[i, 0]) > -0.5)
    return out


def even(V: np.ndarray, w: np.ndarray, reach: float = 0.007) -> np.ndarray:
    """Vertex weights (0-1) with an even border: set vertex by vertex, it ran in a zigzag of triangles, and hair ended
    on the cheek in a row of spikes."""
    if not (w > 0).any():
        return np.zeros(len(V))
    near = cKDTree(V[w > 0]).query(V, distance_upper_bound=2.5 * reach)[0]
    i = np.nonzero(np.isfinite(near))[0]
    P, at = np.unique(V[i].round(6), axis=0, return_inverse=True)       # seams count once
    x = np.zeros(len(P))
    np.maximum.at(x, at.ravel(), w[i])
    far, j = cKDTree(P).query(P, k=min(250, len(P)), distance_upper_bound=2.5 * reach)
    k = np.where(np.isfinite(far), np.exp(-0.5 * (np.where(np.isfinite(far), far, 0) / reach) ** 2), 0)
    mean = (k * np.r_[x, 0.0][j]).sum(1) / k.sum(1)
    out = np.zeros(len(V))
    out[i] = sstep(0.3, 0.7, mean)[at.ravel()]
    return out


def bare_skin(statue: trimesh.Trimesh, f, tpl, reg: dict, prep_dir: Path, post: dict, lm: np.ndarray, hair_at,
              beard: np.ndarray | None = None):
    """Take hair colour off hidden skin: (weight, reference colour) per statue vertex, or None.

    What the photo does not show was coloured from the nearest part it does show, which beside long hair or
    cropped sides is hair: brown patches on the jaw, grey ears. The template knows where the skin is. Hidden
    vertices on its cheeks, jaw and ears are weighted here; `paint_skin` repaints those that do not look like
    the visible skin nearby. In front of an ear the photo shows, nothing above it counts (sideburns)."""
    from PIL import Image

    from ..post.align import Projection
    from .texture import bilinear, smoothstep, statue_texture

    if hair_at is None or not (np.asarray(Image.open(prep_dir / "parts.png")) == FACE_LABEL).any():
        return None
    if not np.isfinite(lm[[EAR_L, EAR_R]]).all() or not np.isfinite(lm[BROWS, 1]).any():
        return None
    parts = np.asarray(Image.open(prep_dir / "parts.png"))
    pr = post["projection"]
    proj = Projection(pr["s"], pr["cx"], pr["cy"], pr.get("iou", 0.0))
    H, W = parts.shape

    def label(P, parts=parts):
        uv = np.round(proj.px(P)).astype(int)
        return parts[uv[:, 1].clip(0, H - 1), uv[:, 0].clip(0, W - 1)]

    V, N = np.asarray(statue.vertices), np.asarray(statue.vertex_normals)
    # at a grazing angle the photo's pixel is as much the hair beside the cheek as the cheek: not seen
    seen = (N[:, 2] > 0.45) & ~statue.ray.intersects_any(V + N * 2e-3, np.tile([0.0, 0.0, 1.0], (len(V), 1)))
    # the reference is skin well inside the face: its rim already took up some of the hair's colour
    face = parts == FACE_LABEL
    inner = ndimage.distance_transform_edt(np.pad(face, 1))[1:-1, 1:-1] > 0.08 * np.ptp(np.nonzero(face.any(0))[0])
    ref = seen & label(V, inner)
    if ref.sum() < 50:
        return None
    X, T = f.verts["body"], tpl.data["body/tris"]
    head = trimesh.Trimesh(X, T[reg["keep"][T].all(1)], process=False)
    c, d, t = closest_within(head, V, 0.02)
    under = reg["under"][head.faces].any(1)[t] if "under" in reg else np.zeros(len(V), bool)
    w = smoothstep(0.012, 0.005, d) * (np.einsum("ij,ij->i", N, head.face_normals[t]) > 0.2)
    ears, cx = lm[[EAR_L, EAR_R]], float(lm[[EAR_L, EAR_R], 0].mean())
    brow = float(np.nanmean(lm[BROWS, 1]))
    for ear in ears:
        side = np.sign(ear[0] - cx)
        mine = (V[:, 0] - cx) * side >= 0
        out = ear + np.array([[side * x, y, 0.0] for x in (0.004, 0.007, 0.01) for y in (-0.005, 0.0, 0.005)])
        if (label(out) == HAIR_LABEL).mean() < 0.5:             # no hair beside the face: the ear shows
            on_ear = ((V[:, 0] - ear[0]) * side > 0.002) & (V[:, 1] < ear[1] + 0.045)
            on_ear &= mine & (V[:, 1] > ear[1] - 0.03) & (np.abs(V[:, 2] - ear[2] + 0.025) < 0.045)
            on_ear = ear_flap(V, N, statue, on_ear)
            w[on_ear] = 1                                       # its folds face every way
            ok = (V[:, 1] < ear[1]) | on_ear
        else:
            # hair hangs over the ear: the skin ends softly in front of it, or a wedge of cheek lies on the hair
            ok = V[:, 1] < brow
            on_ear = np.zeros(len(V), bool)
            w[mine] *= (smoothstep(0.0, 0.015, brow - V[:, 1])
                        * smoothstep(ear[2] - 0.018, ear[2] - 0.004, V[:, 2]))[mine]
        w[mine & ~(ok & (V[:, 2] > ear[2] - np.where(on_ear, 0.062, 0.035)))] = 0
    # under the jaw folds face every way, and all of it that lies on the template is skin
    w[under] = np.maximum(w, smoothstep(0.015, 0.009, d))[under]
    w *= (V[:, 1] > lm[CHIN, 1] - 0.05) & ~seen
    if not (w > 0).any():
        return None
    tex = statue_texture(statue)
    uv = np.asarray(statue.visual.uv)
    col = bilinear(tex, np.c_[uv[:, 0] * tex.shape[1], (1 - uv[:, 1]) * tex.shape[0]])
    _, j = cKDTree(V[ref]).query(V, k=min(60, int(ref.sum())))
    tone = np.median(col[ref][j], 1)
    # hair colour often ends between two points, a little into the skin next door: a thin line was left
    # there. Two rings of points that look like skin are taken in (a texture seam doubles its points).
    like = np.abs(np.log((col + 0.02) / (tone + 0.02))).max(1) < 0.3
    # the skin right beside a spot, hidden or not, says best what colour it has: no patch with an edge of its own
    good = ref | ((np.abs(np.log((col + 0.02) / (tone + 0.02))).max(1) < 0.12) & (w > 0))
    # and the neck in view: painted in the face's pink alone, the chin's underside ended in a step of colour there
    good |= seen & (label(V) == BODY_SKIN) & (V[:, 1] < lm[CHIN, 1]) & (V[:, 1] > lm[CHIN, 1] - 0.1)
    far, j = cKDTree(V[good]).query(V, k=min(200, int(good.sum())))
    near = 1 / (far + 0.004) ** 2
    tone = np.einsum("ij,ijk->ik", near, col[good][j]) / near.sum(1, keepdims=True)
    if beard is not None and (there := seen & (label(V, beard.astype(np.uint8)) > 0)).sum() > 30:
        from ..post.beard import grown

        k, c = grown(V, there, col, V)                          # the beard's own colour runs on round the jaw
        tone = tone * (1 - k[:, None]) + c * k[:, None]
        # painted with its bristles already: evened out they were gone
        w[(k > 0.5) & (np.abs(np.log((col + 0.02) / (c + 0.02))).max(1) < 0.6)] = 0
    _, at = np.unique(V.round(6), axis=0, return_inverse=True)
    at = at.ravel()
    e = at[statue.edges_unique]
    x = np.zeros(at.max() + 1)
    np.maximum.at(x, at, w)

    def ring(x, f):
        y = x.copy()
        f.at(y, e[:, 0], x[e[:, 1]])
        f.at(y, e[:, 1], x[e[:, 0]])
        return y

    wide = ring(ring(x, np.maximum), np.maximum)
    whole = ring(wide, np.maximum)                      # and gaps up to six points wide are closed
    for _ in range(3):
        whole = ring(whole, np.minimum)
    return even(V, np.where(like, np.maximum(w, wide[at]), np.maximum(w, whole[at]))), tone


def build_rig(statue_dir: str | Path, prep_dir: str | Path, out_dir: str | Path, tex: int = 2048) -> dict:
    t0 = time.time()
    statue_dir, prep_dir, out = Path(statue_dir), Path(prep_dir), Path(out_dir)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    tpl = ensure_template()
    statue = trimesh.load(statue_dir / "statue.glb", force="mesh", process=False)
    lm = load_landmarks(statue_dir / "post.json")
    post = json.loads((statue_dir / "post.json").read_text())
    hair_at = photo_hair(prep_dir, post, statue)
    hair = hair_at(statue.vertices) if hair_at else np.zeros(len(statue.vertices), bool)
    f = fit(tpl, statue, lm, hair_at=hair_at)
    reg = regions(tpl)
    names = list(tpl.data["bones/names"])
    reg["keep"] &= neck_column(tpl.data["body/verts"], tpl.data["bones/head"][names.index("Neck")])
    jaw = under_jaw(tpl, reg)
    reg["keep"] &= ~spare(f.verts["body"], tpl.data["body/tris"], tpl, reg, jaw, statue, hair_at)
    jaw &= reg["keep"]
    f.verts["body"] = settle(f.verts["body"], tpl.data["body/tris"], jaw, reg, statue, hair_at)
    reg["jaw"] = jaw & (to_end(f.verts["body"], tpl.data["body/tris"], reg["keep"], jaw) > END)
    reg["under"] = jaw
    beard = photo_beard(prep_dir)
    skin = bare_skin(statue, f, tpl, reg, prep_dir, post, lm, hair_at, beard)
    if skin is not None:
        paint_skin(statue, *skin)
        statue.vertices = slim_sides(statue, skin[0], f, prep_dir, post)

    # full-body photos: limbs on the photo's joints (assemble.py turns them to the A-pose)
    face = json.loads((prep_dir / "face.json").read_text())
    full = post.get("framing") == "full" and bool(face.get("pose"))
    keep = post.get("pose") == "keep"        # the statue stands as in the photo; only head and trunk move
    apose, joints = {}, {}
    limbs_npz = statue_dir / "work" / "limbs.npz"
    if full:
        from ..post.align import Projection
        from .body import joints_3d, place_limbs

        pr = post["projection"]
        th, tt = tpl.data["bones/head"].astype(float), tpl.data["bones/tail"].astype(float)
        ankle_h = f.s * float(th[names.index("LeftFoot"), 1] - min(th[:, 1].min(), tt[:, 1].min()))
        joints = joints_3d(statue, face["pose"], Projection(pr["s"], pr["cx"], pr["cy"], pr.get("iou", 0.0)),
                           ankle_height=ankle_h)
        if limbs_npz.exists():               # depths measured on the limbs that were cut free
            with np.load(limbs_npz) as npz:
                joints |= {k.removeprefix("joint/"): npz[k] for k in npz.files if k.startswith("joint/")}
        parents = dict(zip(names, (str(x) for x in tpl.data["bones/parent"]), strict=True))
        limbs = place_limbs(names, parents, f.bone_head, f.bone_tail, th, tt, f.s, joints)
        apose = {n: (tt[names.index(n)] - th[names.index(n)]).tolist() for n in limbs}
        full = bool(limbs) and not keep

    keep_faces = shell_faces(statue, f, tpl, reg, hair)
    body = trimesh.Trimesh(f.verts["body"], tpl.data["body/tris"][reg["keep"][tpl.data["body/tris"]].all(1)],
                           process=False)
    bare = None
    if skin is not None:                              # on the neck the template already lies on the statue
        kept = np.nonzero(reg["keep"])[0]
        bare = (skin[0] > 0.5) & ~hair & ~reg["under"][kept[cKDTree(f.verts["body"][kept]).query(statue.vertices)[1]]]
    dived = dive_shell(statue, keep_faces, body, bare)
    shell = dived.submesh([np.where(keep_faces)[0]], append=True)
    share_at = statue_dir / "work" / "hair_share.npy"
    share = None
    if share_at.exists() and not face.get("hat"):
        share = np.load(share_at)
        share = share[cKDTree(dived.vertices).query(shell.vertices)[1]] if len(share) == len(dived.vertices) else None

    # stand on the skeleton's feet: viewers frame a person of real height
    lift = np.zeros(3) if full or keep else np.array([0.0, -min(f.bone_head[:, 1].min(), f.bone_tail[:, 1].min()), 0.0])
    for role in f.verts:
        f.verts[role] = f.verts[role] + lift
    f.bone_head, f.bone_tail, f.landmarks = f.bone_head + lift, f.bone_tail + lift, f.landmarks + lift
    shell.apply_translation(lift)
    np.save(work / "hair.npy", (np.asarray(statue.vertices)[hair] + lift).astype(np.float32))

    X, T = f.verts["body"], tpl.data["body/tris"]
    lifted = statue.copy()
    lifted.apply_translation(lift)
    from PIL import Image

    from ..post.align import FaceWarp, Projection
    from ..post.texture import PhotoSource, bilinear, face_rim

    rgba = np.asarray(Image.open(prep_dir / "person.png").convert("RGBA"), np.float32) / 255
    pr = post["projection"]
    proj = Projection(pr["s"], pr["cx"], pr["cy"], pr.get("iou", 0.0))
    photo_px = np.array(face["landmarks"], float)[:, :2]
    geo_px = proj.px(np.nan_to_num(lm))
    bad = ~np.isfinite(lm).all(1)
    geo_px[bad] = photo_px[bad]
    photo_map = FaceWarp(proj.after(1.0, lift), geo_px, photo_px)
    from ..post.beard import cheek_mask, pores

    parts = np.asarray(Image.open(prep_dir / "parts.png"))
    cheeks = cheek_mask(parts, np.array(face["landmarks"], float))
    head = head_texture(X, T, tpl.head_uv, lifted, f.mouth, eyes=f.lid,
                          eye_ring=reg["eye_ring"] & (f.lid < 0.05),
                          side=tpl.data["body/verts"][:, 0].astype(float), size=tex,
                          photo=PhotoSource.load(prep_dir), photo_map=photo_map,
                          alpha=rgba[..., 3] * face_rim(parts),
                          lips=lip_rim(T, f.mouth, reg["lips"]),
                          grain=lambda P: pores(rgba, cheeks, P, pr["s"], SKIN_GRAIN))
    if beard is None:                        # it would shave it off
        head = clean_neck(head, T, tpl.head_uv, X, reg["under"] | hidden_skin(tpl, reg), chin_front(tpl, reg))
    hold = np.zeros(len(X))
    if beard is not None:
        from scipy.ndimage import gaussian_filter

        near = gaussian_filter(beard.astype(np.float32), 0.004 * pr["s"])[..., None]
        hold = np.clip(2 * bilinear(near, photo_map.px(X))[:, 0], 0, 1)
    head = even_tone(head, X, T, tpl.head_uv, reg["keep"], hold, shell)
    if full:                                  # bone heat fails on hundreds of locks: weights come from this one
        shell.export(work / "whole.glb")
    if share is not None:
        shell, head, locks = own_hair(shell, share, head, X, T, tpl, reg, f.landmarks, hold)
        if locks is not None:                 # or they would follow the mouth as skin does
            np.save(work / "hair.npy", np.r_[np.load(work / "hair.npy"), locks.astype(np.float32)])
    shell.export(work / "shell.glb")
    save_png(head, work / "head.png")

    eye_dir = tpl.mpfb_data / "eyes" / "materials"
    cands = {p.stem.removesuffix("_eye"): eye_texture_iris(p) for p in sorted(eye_dir.glob("*_eye.png"))}
    src = PhotoSource.load(prep_dir)
    lm_photo = np.array(face["landmarks"], float)
    if src is not None:                      # the full-resolution photo: full-body irises are a few pixels
        lm_src = lm_photo.copy()
        lm_src[:, :2] = src.px(lm_photo[:, :2])
        iris = iris_rgb(src.img, lm_src)
    else:
        iris = iris_rgb(rgba, lm_photo)
    if face.get("coloured_light"):            # a stage's blue light made brown eyes blue: only how dark they are counts
        iris = None if iris is None else DEFAULT_IRIS * np.clip(iris.mean() / np.mean(DEFAULT_IRIS), 0.4, 1)
    eye = pick_eye_texture(iris, cands)
    eye_path = eye_dir / f"{eye}_eye.png"
    # the nearest texture's pattern in the photo's iris colour, or a plain dark brown where the photo's irises
    # are too small to read (MPFB's own brown looks red under a viewer's lights)
    if iris is not None:
        recolour_eye(eye_path, iris, work / "eye.png")
    else:
        recolour_eye(eye_path, DEFAULT_IRIS, work / "eye.png", hue=1.0)
    eye_path = work / "eye.png"
    toned = {}
    for role, (rel, gain, size) in INNER_TEXTURES.items():
        if (tpl.mpfb_data / rel).exists():
            tone_texture(tpl.mpfb_data / rel, work / f"{role}.png", gain, size)
            toned[role] = str(work / f"{role}.png")

    npz = {f"{r}/verts": v for r, v in f.verts.items()} | {f"{r}/keys": k for r, k in f.keys.items()}
    npz |= {"bones/names": tpl.data["bones/names"], "bones/head": f.bone_head, "bones/tail": f.bone_tail}
    np.savez(work / "fit.npz", **npz)
    np.save(work / "keep.npy", reg["keep"])
    hands = None
    if full:
        hands = {"texture": str(work / "hands.png"),
                 "bare": bool(hand_skin(rgba, np.asarray(Image.open(prep_dir / "parts.png")), face.get("pose"))[1])}
        from ..post.texture import skin_chroma, to_albedo

        seen = hand_skin(rgba, np.asarray(Image.open(prep_dir / "parts.png")), face.get("pose"))[0]
        skin_albedo = to_albedo(seen, skin_chroma(seen))
        hands["skin_rgb"] = hand_texture(rgba, np.asarray(Image.open(prep_dir / "parts.png")),
                                         tpl.mpfb_data / "skins" / HAND_SKIN, work / "hands.png",
                                         pose=face.get("pose"), arm_albedo=forearm_albedo(statue, joints, skin_albedo),
                                         hand_uv=template_hand_uv(tpl), wrist=template_wrist(tpl))
    shoes = None
    shoe_rgb = shoe_colour(rgba, np.asarray(Image.open(prep_dir / "parts.png")), face.get("pose")) if full else None
    asset = tpl.mpfb_data / "clothes" / SHOE_ASSET
    if shoe_rgb is not None and (asset / f"{SHOE_ASSET}.obj").exists():
        shoes = build_shoes(asset, tpl.data["body/verts"].astype(float), names,
                            tpl.data["bones/head"].astype(float), shoe_rgb, work)
    from .glasses import build_glasses

    pair = work / "glasses.npz"
    flat = proj.after(1.0, lift)
    worn = build_glasses(prep_dir, trimesh.Trimesh(X, T[reg["keep"][T].all(1)], process=False), f.landmarks,
                         flat.unproject, pair)
    params = {
        "glasses": str(pair) if worn else None,
        "full": full, "standing": keep, "apose": apose, "hands": hands, "shoes": shoes,
        "limbs": str(limbs_npz) if full and limbs_npz.exists() else None,
        "hair": str(work / "hair.npy"),
        "fit": str(work / "fit.npz"), "keep": str(work / "keep.npy"), "head_texture": str(work / "head.png"),
        "eye_texture": str(eye_path), "inner": toned, "shell": str(work / "shell.glb"),
        "whole": str(work / "whole.glb"),
        "out": str(out / "avatar.glb"), "blend": str(work / "avatar.blend"),
        "weights": {"neck": f.bone_head[names.index("Neck")].tolist(),
                    "chin_y": float(f.landmarks[CHIN, 1]),
                    "spine2_y": float(f.bone_head[names.index("Spine2"), 1]),
                    "r0": 0.07 * f.s, "r1": 0.12 * f.s,
                    "trunk": [[n, float(f.bone_head[names.index(n), 1])] for n in ("Hips", "Spine", "Spine1", "Spine2")]
                    if keep else None},
    }
    (work / "params.json").write_text(json.dumps(params, indent=1))
    blender.run("assemble.py", work / "params.json", blend=tpl.blend)
    info = {"seconds": round(time.time() - t0, 1), "scale": round(f.s, 4), "fit": f.stats, "eye_texture": eye,
            "iris_rgb": None if iris is None else [round(float(c), 3) for c in iris],
            "shell_faces": int(keep_faces.sum()), "statue_faces": len(statue.faces),
            "lift_m": round(float(lift[1]), 4), "body": "full" if full else "standing" if keep else "bust",
            "shoes": None if shoes is None else shoes["colour"],
            "hips_y": round(float(f.bone_head[names.index("Hips"), 1]), 4),
            "joints": {k: [round(float(x), 4) for x in v] for k, v in joints.items()}}
    (out / "rig.json").write_text(json.dumps(info, indent=1))
    return info
