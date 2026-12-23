"""Face rig and skeleton: the textured statue becomes a TalkingHead avatar.

The face, eyes, mouth and skeleton come from a template (MPFB, CC0, with TalkingHead's CC0 rig) fitted to the
statue; hair and clothes are the statue's own surface, skinned to the head, neck and upper spine.

    avatar/avatar.glb   Mixamo bone names, 52 ARKit + 15 Oculus viseme morphs, LeftEye/RightEye bones
    avatar/rig.json     fit quality, chosen eye texture, timings
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .. import blender
from ..post import load_landmarks
from ..post.texture import save_png, welded
from .fit import CHIN, HOLE_INSET_M, Fit, fit, regions, sstep
from .shoes import SHOE_ASSET, build_shoes, shoe_colour
from .template import Template, ensure_template
from .texture import eye_texture_iris, head_texture, iris_rgb, pick_eye_texture, recolour_eye

COVER_M = 0.006          # statue surface this close to the template face is replaced by it
SHELL_DIVE_M = 0.0025    # depth the statue's cut edge reaches under the template face ...
SHELL_DIVE_FADE_M = 0.008  # ... back to the surface over this distance from the cut
MIN_SHELL_ISLAND = 300   # faces; smaller statue pieces left inside the face are dropped
SKIN_MIN_SAT = 0.15      # forearm texels that count as skin for the hands' colour
HAND_SKIN = "young_caucasian_female/young_lightskinned_female_diffuse.png"   # MPFB CC0, tinted per photo


def shell_faces(statue: trimesh.Trimesh, f: Fit, tpl: Template, reg: dict) -> np.ndarray:
    """Statue faces to keep: everything except what the template face (and eyes) now cover."""
    X, T = f.verts["body"], tpl.data["body/tris"]
    cover = reg["inside"] & reg["keep"] & (reg["oval_d"] > HOLE_INSET_M)
    ft = T[cover[T].all(1)]
    face_mesh = trimesh.Trimesh(X, ft, process=False)
    eyes = trimesh.Trimesh(f.verts["eyes"], tpl.data["eyes/tris"], process=False)
    V = statue.vertices
    # dense samples of the template face (vertices, edge midpoints, centroids) are enough at COVER_M
    edges = face_mesh.edges_unique
    pts = np.vstack([X[np.unique(ft)], X[edges].mean(1), face_mesh.triangles_center])
    nrm = np.vstack([face_mesh.vertex_normals[np.unique(ft)],
                     face_mesh.vertex_normals[edges].mean(1), face_mesh.face_normals])
    d1, i1 = cKDTree(pts).query(V)
    agree = (statue.vertex_normals * nrm[i1]).sum(1) > 0.2
    E = eyes.vertices
    d2, _ = cKDTree(np.vstack([E, eyes.triangles_center])).query(V)
    gone = (agree & (d1 < COVER_M)) | (d2 < COVER_M)
    keep = ~gone[statue.faces].any(1)
    # drop small islands left inside the face
    # (statue vertices are split along UV seams: label components on the position-welded mesh)
    sub, _ = welded(trimesh.Trimesh(statue.vertices, statue.faces[keep], process=False))
    labels = trimesh.graph.connected_component_labels(sub.face_adjacency, node_count=len(sub.faces))
    counts = np.bincount(labels)
    idx = np.where(keep)[0]
    keep[idx[counts[labels] < MIN_SHELL_ISLAND]] = False
    return keep


def dive_shell(statue: trimesh.Trimesh, keep: np.ndarray, body: trimesh.Trimesh) -> trimesh.Trimesh:
    """The statue with its cut edge (the border of the faces in `keep`) taken under the template surface
    `body`: SHELL_DIVE_M behind it at the edge, fading to no change SHELL_DIVE_FADE_M away. Depths are measured
    from the template itself, not from the statue: the face is fitted to the statue only to within a
    millimetre or so, and an edge pushed a fixed distance in from the statue was left in front of the face
    wherever the fit came out deeper, a jagged step that rendered as a dark crack along the seam."""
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
    over = (dist < 0.01) & ((np.asarray(statue.vertex_normals)[near] * n).sum(1) > 0.2)
    push = np.where(over, np.clip(((V[near] - c) * n).sum(1) + depth, 0, None), 0.0)
    Vn = V.copy()
    Vn[near] -= push[:, None] * n
    # coincident copies (UV seams) move together
    _, first = np.unique(inv, return_index=True)
    Vn = Vn[first][inv]
    out.vertices = Vn
    return out


def hand_skin(rgba: np.ndarray, parts: np.ndarray, pose: dict | None) -> np.ndarray:
    """The photo's skin colour nearest the hands: body skin along the forearms' lower halves (the hand itself
    is often in shadow or against the clothes), else all body skin, else face skin."""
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
    for labels in ((2,), (3,)):
        m = ok & np.isin(parts, labels)
        if m.sum() > 200:
            return np.median(rgba[m][:, :3], 0), False
    return np.array([0.75, 0.6, 0.52]), False


def forearm_albedo(statue: trimesh.Trimesh, joints: dict) -> np.ndarray | None:
    """Median of the statue's own texture around the forearms' lower halves: the hands then match the arms
    they join, whatever the photo-to-texture step did to the colour."""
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


def hand_texture(rgba: np.ndarray, parts: np.ndarray, base_png: Path, out_png: Path, pose: dict | None = None,
                 arm_albedo: np.ndarray | None = None, size: int = 1024, hand_uv: np.ndarray | None = None) -> list:
    """MPFB's CC0 skin texture (for the template hands, which keep the template's UVs) tinted in linear light
    to the skin colour near the hands: the statue's bare forearms when the photo shows them, else the photo's
    skin. Returns that colour."""
    from PIL import Image

    from ..post.texture import to_albedo

    rgb, bare_forearm = hand_skin(rgba, parts, pose)
    target = arm_albedo if bare_forearm and arm_albedo is not None else to_albedo(rgb[None])[0]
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
    out = (bl * (lin(target) / np.maximum(ref, 1e-4))).clip(0, 1)
    out = np.where(out <= 0.0031308, out * 12.92, 1.055 * out ** (1 / 2.4) - 0.055)
    save_png(out, out_png)
    return target.round(4).tolist()


def build_rig(statue_dir: str | Path, prep_dir: str | Path, out_dir: str | Path, tex: int = 2048) -> dict:
    t0 = time.time()
    statue_dir, prep_dir, out = Path(statue_dir), Path(prep_dir), Path(out_dir)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    tpl = ensure_template()
    statue = trimesh.load(statue_dir / "statue.glb", force="mesh", process=False)
    lm = load_landmarks(statue_dir / "post.json")
    f = fit(tpl, statue, lm)
    reg = regions(tpl)
    names = list(tpl.data["bones/names"])

    # full-body photos: limbs on the photo's joints (assemble.py turns them to the A-pose)
    post = json.loads((statue_dir / "post.json").read_text())
    face = json.loads((prep_dir / "face.json").read_text())
    full = post.get("framing") == "full" and bool(face.get("pose"))
    apose, joints = {}, {}
    if full:
        from ..post.align import Projection
        from .body import joints_3d, place_limbs

        pr = post["projection"]
        th, tt = tpl.data["bones/head"].astype(float), tpl.data["bones/tail"].astype(float)
        ankle_h = f.s * float(th[names.index("LeftFoot"), 1] - min(th[:, 1].min(), tt[:, 1].min()))
        joints = joints_3d(statue, face["pose"], Projection(pr["s"], pr["cx"], pr["cy"], pr.get("iou", 0.0)),
                           ankle_height=ankle_h)
        parents = dict(zip(names, (str(x) for x in tpl.data["bones/parent"]), strict=True))
        limbs = place_limbs(names, parents, f.bone_head, f.bone_tail, th, tt, f.s, joints)
        apose = {n: (tt[names.index(n)] - th[names.index(n)]).tolist() for n in limbs}
        full = bool(limbs)

    keep_faces = shell_faces(statue, f, tpl, reg)
    body = trimesh.Trimesh(f.verts["body"], tpl.data["body/tris"][reg["keep"][tpl.data["body/tris"]].all(1)],
                           process=False)
    shell = dive_shell(statue, keep_faces, body).submesh([np.where(keep_faces)[0]], append=True)

    # stand on the skeleton's feet: viewers such as TalkingHead frame a person of real height
    lift = np.zeros(3) if full else np.array([0.0, -min(f.bone_head[:, 1].min(), f.bone_tail[:, 1].min()), 0.0])
    for role in f.verts:
        f.verts[role] = f.verts[role] + lift
    f.bone_head, f.bone_tail, f.landmarks = f.bone_head + lift, f.bone_tail + lift, f.landmarks + lift
    shell.apply_translation(lift)
    shell.export(work / "shell.glb")

    X, T = f.verts["body"], tpl.data["body/tris"]
    lifted = statue.copy()
    lifted.apply_translation(lift)
    from PIL import Image

    from ..post.align import FaceWarp, Projection
    from ..post.texture import PhotoSource

    rgba = np.asarray(Image.open(prep_dir / "person.png").convert("RGBA"), np.float32) / 255
    pr = post["projection"]
    proj = Projection(pr["s"], pr["cx"], pr["cy"], pr.get("iou", 0.0))
    photo_px = np.array(face["landmarks"], float)[:, :2]
    geo_px = proj.px(np.nan_to_num(lm))
    bad = ~np.isfinite(lm).all(1)
    geo_px[bad] = photo_px[bad]
    photo_map = FaceWarp(proj.after(1.0, lift), geo_px, photo_px)
    save_png(head_texture(X, T, tpl.head_uv, lifted, f.mouth, eyes=reg["eyes"], eye_ring=reg["eye_ring"],
                          side=tpl.data["body/verts"][:, 0].astype(float), size=tex,
                          photo=PhotoSource.load(prep_dir), photo_map=photo_map, alpha=rgba[..., 3]),
             work / "head.png")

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
    eye = pick_eye_texture(iris, cands)
    eye_path = eye_dir / f"{eye}_eye.png"
    if iris is not None:                     # the nearest texture's pattern in the photo's iris colour
        recolour_eye(eye_path, iris, work / "eye.png")
        eye_path = work / "eye.png"

    npz = {f"{r}/verts": v for r, v in f.verts.items()} | {f"{r}/keys": k for r, k in f.keys.items()}
    npz |= {"bones/names": tpl.data["bones/names"], "bones/head": f.bone_head, "bones/tail": f.bone_tail}
    np.savez(work / "fit.npz", **npz)
    np.save(work / "keep.npy", reg["keep"])
    hands = None
    if full:
        hands = {"texture": str(work / "hands.png")}
        hands["skin_rgb"] = hand_texture(rgba, np.asarray(Image.open(prep_dir / "parts.png")),
                                         tpl.mpfb_data / "skins" / HAND_SKIN, work / "hands.png",
                                         pose=face.get("pose"), arm_albedo=forearm_albedo(statue, joints),
                                         hand_uv=template_hand_uv(tpl))
    shoes = None
    shoe_rgb = shoe_colour(rgba, np.asarray(Image.open(prep_dir / "parts.png"))) if full else None
    asset = tpl.mpfb_data / "clothes" / SHOE_ASSET
    if shoe_rgb is not None and (asset / f"{SHOE_ASSET}.obj").exists():
        shoes = build_shoes(asset, tpl.data["body/verts"].astype(float), names,
                            tpl.data["bones/head"].astype(float), shoe_rgb, work)
    params = {
        "full": full, "apose": apose, "hands": hands, "shoes": shoes,
        "fit": str(work / "fit.npz"), "keep": str(work / "keep.npy"), "head_texture": str(work / "head.png"),
        "eye_texture": str(eye_path), "shell": str(work / "shell.glb"),
        "axes": str(tpl.dir / "rig" / "axes.json"), "out": str(out / "avatar.glb"), "blend": str(work / "avatar.blend"),
        "weights": {"neck": f.bone_head[names.index("Neck")].tolist(),
                    "chin_y": float(f.landmarks[CHIN, 1]),
                    "spine2_y": float(f.bone_head[names.index("Spine2"), 1]),
                    "r0": 0.07 * f.s, "r1": 0.12 * f.s},
    }
    (work / "params.json").write_text(json.dumps(params, indent=1))
    blender.run("assemble.py", work / "params.json", blend=tpl.blend)
    info = {"seconds": round(time.time() - t0, 1), "scale": round(f.s, 4), "fit": f.stats, "eye_texture": eye,
            "iris_rgb": None if iris is None else [round(float(c), 3) for c in iris],
            "shell_faces": int(keep_faces.sum()), "statue_faces": len(statue.faces),
            "lift_m": round(float(lift[1]), 4), "body": "full" if full else "bust",
            "shoes": None if shoes is None else shoes["colour"],
            "hips_y": round(float(f.bone_head[names.index("Hips"), 1]), 4),
            "joints": {k: [round(float(x), 4) for x in v] for k, v in joints.items()}}
    (out / "rig.json").write_text(json.dumps(info, indent=1))
    return info
