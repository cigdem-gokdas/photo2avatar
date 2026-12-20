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
from ..post.texture import save_png
from .fit import CHIN, HOLE_INSET_M, Fit, fit, regions, sstep
from .template import Template, ensure_template
from .texture import eye_texture_iris, head_texture, iris_rgb, pick_eye_texture

COVER_M = 0.006          # statue surface this close to the template face is replaced by it
SHELL_DIVE_M = 0.0025    # depth the statue's cut edge reaches under the template face ...
SHELL_DIVE_FADE_M = 0.008  # ... back to the surface over this distance from the cut
MIN_SHELL_ISLAND = 300   # faces; smaller statue pieces left inside the face are dropped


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
    from ..post.texture import welded

    sub, _ = welded(trimesh.Trimesh(statue.vertices, statue.faces[keep], process=False))
    labels = trimesh.graph.connected_component_labels(sub.face_adjacency, node_count=len(sub.faces))
    counts = np.bincount(labels)
    idx = np.where(keep)[0]
    keep[idx[counts[labels] < MIN_SHELL_ISLAND]] = False
    return keep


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
        joints = joints_3d(statue, face["pose"], Projection(pr["s"], pr["cx"], pr["cy"], pr.get("iou", 0.0)))
        th, tt = tpl.data["bones/head"].astype(float), tpl.data["bones/tail"].astype(float)
        parents = dict(zip(names, (str(x) for x in tpl.data["bones/parent"]), strict=True))
        limbs = place_limbs(names, parents, f.bone_head, f.bone_tail, th, tt, f.s, joints)
        apose = {n: (tt[names.index(n)] - th[names.index(n)]).tolist() for n in limbs}
        full = bool(limbs)

    keep_faces = shell_faces(statue, f, tpl, reg)
    # the statue dives under the template towards its cut edge, so the two surfaces cross smoothly instead
    # of the edge showing as a line
    sunk = statue.copy()
    gone = np.setdiff1d(np.arange(len(sunk.vertices)), np.unique(sunk.faces[keep_faces]))
    if len(gone):
        to_hole, _ = cKDTree(sunk.vertices[gone]).query(sunk.vertices)
        push = SHELL_DIVE_M * (1 - sstep(0.0, SHELL_DIVE_FADE_M, to_hole))
        sunk.vertices = sunk.vertices - sunk.vertex_normals * push[:, None]
    shell = sunk.submesh([np.where(keep_faces)[0]], append=True)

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
    save_png(head_texture(X, T, tpl.head_uv, lifted, f.mouth, eyes=reg["eyes"], eye_ring=reg["eye_ring"],
                          side=tpl.data["body/verts"][:, 0].astype(float), size=tex), work / "head.png")

    eye_dir = tpl.mpfb_data / "eyes" / "materials"
    cands = {p.stem.removesuffix("_eye"): eye_texture_iris(p) for p in sorted(eye_dir.glob("*_eye.png"))}
    from PIL import Image

    rgba = np.asarray(Image.open(prep_dir / "person.png").convert("RGBA"), np.float32) / 255
    iris = iris_rgb(rgba, np.array(face["landmarks"], float))
    eye = pick_eye_texture(iris, cands)

    npz = {f"{r}/verts": v for r, v in f.verts.items()} | {f"{r}/keys": k for r, k in f.keys.items()}
    npz |= {"bones/names": tpl.data["bones/names"], "bones/head": f.bone_head, "bones/tail": f.bone_tail}
    np.savez(work / "fit.npz", **npz)
    np.save(work / "keep.npy", reg["keep"])
    params = {
        "full": full, "apose": apose,
        "fit": str(work / "fit.npz"), "keep": str(work / "keep.npy"), "head_texture": str(work / "head.png"),
        "eye_texture": str(eye_dir / f"{eye}_eye.png"), "shell": str(work / "shell.glb"),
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
            "hips_y": round(float(f.bone_head[names.index("Hips"), 1]), 4),
            "joints": {k: [round(float(x), 4) for x in v] for k, v in joints.items()}}
    (out / "rig.json").write_text(json.dumps(info, indent=1))
    return info
