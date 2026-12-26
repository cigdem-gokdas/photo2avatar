"""Raw generated mesh -> clean, metric, textured statue (GLB).

    statue/statue.glb    decimated mesh, UVs, baseColor texture from the photo (glTF: y up, face +z, metres)
    statue/albedo.png    the texture
    statue/post.json     projection photo <-> mesh, scale, 478 face landmarks in 3D, stats
    statue/views.png     textured turnaround
    statue/work/         intermediates (dense clean mesh, UV mesh, baked maps)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from .. import blender
from ..blender.limbs import Limbs
from .align import (
    HUMAN,
    PERSONAL,
    FaceWarp,
    fit_projection,
    inside_face,
    landmarks_3d,
    match_outline,
    reshape_face,
    unfold,
)
from .beard import beard_mask
from .clean import clean
from .light import face_gain, relit
from .texture import make_texture, mask_hands, save_png
from .wisps import lay_strands

BROWS = [105, 334, 66, 296]          # MediaPipe face mesh: upper brow points
MOUTH_TOP = 0                        # upper lip, middle: the nape lies about this high
EAR_L, EAR_R = 454, 234              # face oval at the ears
HEAD_WIDTH = 1.15                    # the back of the skull is a little wider than ear to ear


def postprocess(raw_glb: str | Path, prep_dir: str | Path, out_dir: str | Path, faces: int = 60000,
                tex: int = 2048, render: bool = True, pose: str = "auto") -> dict:
    """`pose` for full bodies: "keep" leaves arms and legs as they are in the photo; "free" makes them movable and
    cuts them loose where they touch; "auto" is "free" unless something touches."""
    t0 = time.time()
    prep, out = Path(prep_dir), Path(out_dir)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    raw = trimesh.load(raw_glb, force="mesh")
    rgba = np.asarray(Image.open(prep / "person.png").convert("RGBA"), np.float32) / 255
    parts = np.asarray(Image.open(prep / "parts.png"))
    face_meta = json.loads((prep / "face.json").read_text())
    gain = face_gain(rgba, parts, np.array(face_meta["landmarks"], float))
    if gain is not None:
        rgba = np.dstack([relit(rgba[..., :3], gain), rgba[..., 3]])
    lm_px = np.array(face_meta["landmarks"])[:, :2]
    full = face_meta.get("framing") == "full"

    proj = fit_projection(raw.vertices, rgba[..., 3])
    lm_raw = landmarks_3d(raw, lm_px, proj)
    c = clean(raw, lm_raw, cut_frac=0.0 if full else 0.015)
    proj = proj.after(c.k, c.t)
    warnings, limbs, crown = [], None, 0.0
    for old in ("limbs.npz", "hair_share.npy"):          # of another photo in the same folder
        (work / old).unlink(missing_ok=True)
    keep = full and pose == "keep"
    skirt, tubes = None, None
    if full and face_meta.get("pose"):       # arms on the body, crossed legs
        from ..rig.body import joints_3d
        from .split import covered_arms, hem_height, split_limbs

        J = joints_3d(c.mesh, face_meta["pose"], proj)
        hem = hem_height(parts, proj, J)
        limbs = split_limbs(c.mesh, J, hem, covered_arms(parts, face_meta["pose"]))
        touching = bool(limbs.arms or limbs.draped or limbs.legs is not None or limbs.warnings)
        keep = keep or (touching and pose == "auto")
        if keep:                             # a whole statue looks better than limbs that were guessed apart
            if limbs.arms:                   # where the arms are still tells skin from cloth
                limbs.save(work / "tubes.npz")
                tubes = Limbs.load(work / "tubes.npz")
            limbs, skirt = None, None if hem is None else (hem, J)
        else:                                # cut free before anything is painted
            warnings += limbs.warnings
            c.mesh = limbs.mesh
        if touching and not keep:
            limbs.save(work / "limbs.npz")
            tubes = Limbs.load(work / "limbs.npz")
    c.mesh.export(work / "clean.glb")

    # the geometry's own facial landmarks: clay render through the same projection + MediaPipe
    from ..prep.face import detect_face

    size = rgba.shape[0]
    # small faces (full-body shots) are rendered zoomed in around the face, then mapped back
    face_w = float(np.ptp(lm_px[:, 0]))
    z = float(np.clip(0.3 * size / max(face_w, 1.0), 1.0, 6.0))
    u0, v0 = (lm_px.min(0) + lm_px.max(0)) / 2 if z > 1.2 else (size / 2, size / 2)
    if z <= 1.2:
        z = 1.0
    blender.run("render_front.py", work / "clean.glb", work / "front.png", proj.s * z,
                (proj.cx - u0) * z + size / 2, (proj.cy - v0) * z + size / 2, size)
    geo = detect_face(Image.open(work / "front.png").convert("RGB"))
    if geo is not None and z != 1.0:
        geo.landmarks[:, :2] = (geo.landmarks[:, :2] - size / 2) / z + np.array([u0, v0])
        geo.landmarks[:, 2] /= z
    if geo is None:
        warnings.append("no face found on the mesh render: texture not corrected, landmarks from the photo")
        photo_map, lm = proj, lm_raw * c.k + c.t
    else:
        from ..rig.template import ensure_template
        from .crown import round_crown

        tpl = ensure_template()
        warp = FaceWarp(proj, geo.landmarks[:, :2], lm_px)
        F = np.asarray(c.mesh.faces)
        own = prep / "head.npz"               # a head fitted to the photo, if there is one
        head = np.load(own)["landmarks"] if own.exists() else tpl.landmarks()
        raw = landmarks_3d(c.mesh, geo.landmarks[:, :2], proj)
        V = reshape_face(c.mesh.vertices, warp, raw,
                         np.array(face_meta["landmarks"], float), head, F, PERSONAL if own.exists() else HUMAN)
        V = match_outline(V, F, proj, rgba[..., 3], lm_px)
        front = inside_face(proj.px(V), lm_px) & (V[:, 2] > np.nanmin(raw[:468, 2]) - 0.02)
        c.mesh = trimesh.Trimesh(unfold(c.mesh.vertices, V, F, front), F, process=False)
        c.mesh, crown = round_crown(c.mesh, landmarks_3d(c.mesh, lm_px, proj), tpl)
        c.mesh.export(work / "clean.glb")
        photo_map, lm = proj, landmarks_3d(c.mesh, lm_px, proj)      # the statue's face is the photo's now

    brow_y = float(np.nanmean(lm[BROWS, 1])) if np.isfinite(lm[BROWS, 1]).any() else None
    back_of_head = None
    if np.isfinite(lm[[MOUTH_TOP, EAR_L, EAR_R]]).all():
        ears = lm[[EAR_L, EAR_R]]
        back_of_head = (float(lm[MOUTH_TOP, 1]), float(ears[:, 2].min()), float(ears[:, 0].mean()),
                        float(abs(ears[0, 0] - ears[1, 0])) * 0.5 * HEAD_WIDTH)
    # a hat's brim is thin too
    c.mesh, strands = (c.mesh, 0) if face_meta.get("hat") else lay_strands(c.mesh, parts, proj)
    if strands:
        c.mesh.export(work / "clean.glb")
    blender.run("uv_bake.py", work / "clean.glb", work, "--faces", str(faces), "--tex", str(tex))
    low = trimesh.load(work / "uv.glb", force="mesh", process=False)
    tex_rgba = mask_hands(rgba, face_meta["pose"]) if full and not keep and face_meta.get("pose") else rgba
    albedo, stats = make_texture(low, np.load(work / "texpos.npy"), np.load(work / "texnrm.npy"),
                                 tex_rgba, photo_map, parts=parts, hair_above_y=brow_y,
                                 back_of_head=back_of_head, solid=rgba[..., 3] > 0.5,
                                 pose=face_meta.get("pose") if full else None, own_hands=keep,
                                 limbs=tubes, skirt=skirt, hat=bool(face_meta.get("hat")),
                                 work_hair=work / "hair_share.npy",
                                 beard=beard_mask(rgba, parts, np.array(face_meta["landmarks"], float)))
    save_png(albedo, out / "albedo.png")
    low.visual = trimesh.visual.TextureVisuals(
        uv=low.visual.uv,
        material=trimesh.visual.material.PBRMaterial(
            name="Statue", baseColorTexture=Image.open(out / "albedo.png"), metallicFactor=0.0, roughnessFactor=0.8),
    )
    low.export(out / "statue.glb")

    info = {
        "faces": len(low.faces), "vertices": len(low.vertices), "texture": tex, "framing": "full" if full else "bust",
        "pose": ("keep" if keep else "free") if full else None,
        "height_m": round(float(low.bounds[1, 1] - low.bounds[0, 1]), 3), "scale": c.k,
        "translation": c.t.tolist(), "removed_components": c.removed_components,
        "projection": proj.to_dict(), **stats, "warnings": warnings,
        "crown_filled_m": round(crown, 4), "strands_laid": strands,
        "split": [] if limbs is None else [*limbs.arms, *(["legs"] if limbs.legs is not None else [])],
        "face_shift_px": None if geo is None else {"median": round(float(np.median(warp.shift)), 1),
                                                   "max": round(float(warp.shift.max()), 1)},
        "landmarks": [None if not np.isfinite(p).all() else [round(float(x), 5) for x in p] for p in lm],
    }
    if render:
        blender.render_views(out / "statue.glb", out / "views.png", textured=True)
    info["seconds"] = round(time.time() - t0, 1)
    (out / "post.json").write_text(json.dumps(info, indent=1, default=float))
    return info


def load_landmarks(post_json: str | Path) -> np.ndarray:
    """(478, 3) landmarks from post.json, NaN where the mesh had none."""
    pts = json.loads(Path(post_json).read_text())["landmarks"]
    return np.array([p if p is not None else [np.nan] * 3 for p in pts], float)
