---
name: photo-to-avatar
description: Turn a photo of a person into a rigged, talking 3D avatar (GLB with Mixamo skeleton, 52 ARKit + 15 viseme blendshapes and its own motions) with photo2avatar, then show it talking in the browser. Use when the user wants an avatar, a 3D model, a talking head or a lip-synced character from a photo or selfie.
argument-hint: "[photo path]"
---

# Photo to talking avatar

photo2avatar runs locally: prepare the photo, generate the shape (TripoSG, own MIT implementation), clean
it up in Blender, fit a face template with blendshapes and a skeleton, export a ~3 MB GLB. The MCP tools
of this plugin do the work; this page is the playbook.

## Steps

1. **Photo**: one person, face visible and roughly frontal, shoulders in the frame (or head to toe). If the user gave no
   path, ask for one. Do not use photos of other people without the user saying they may.
2. **Machine**: on the first use call `check_setup`.
   - "not installed yet": call `install` (clones the project into the plugin's data folder and runs
     `uv sync`; needs `uv` and `git`; takes several minutes). Then
     `check_setup` again.
   - For each `[fail]` line, tell the user the `fix:` line. Blender 4.2+ with the MPFB extension and its
     CC0 asset packs, and an NVIDIA GPU with 8 GB, are required for a local build. Node.js is optional
     (compression). Installing system software (drivers, apt packages, Blender) is the user's call: show
     the command, do not run `sudo` yourself.
   - No suitable GPU: offer `notebooks/colab.ipynb` from the repository (free Colab T4), or
     `where="hf"` (below).
3. **Build**: `build_avatar(image_path)`. It takes about 3 minutes (the first run also downloads ~7.5 GB
   of model weights). Tell the user before starting. The result has a preview image: look at it and
   say honestly how it came out (face likeness, hair, clothes).
4. **Preview**: `preview_avatar(folder)` starts the viewer and opens the browser: photo, statue, and the
   avatar talking. The user can type a sentence in English or Turkish and press *Speak*.
5. Hand over the path of `avatar.glb` and mention how to use it: photo2avatar's own web player
   (`photo2avatar/player/player.js`; see docs/player.md), three.js, or any glTF viewer.

## Remote generation (`where="hf"`)

Only when the user agrees to upload the photo to a third-party service: the shape is generated on the
model's public Hugging Face Space (`backend` = `triposg`, `trellis` or `hunyuan`). The anonymous quota is a
few minutes a day; an `HF_TOKEN` environment variable gives more. Hunyuan3D-2.1's license does not cover
the EU, the UK or South Korea: say so before using it.

## When something fails

- Read the log the tool returns; the last lines name the stage (`[2/6] generating ...`).
- "no face found": the photo needs a clearer, more frontal face.
- Out of GPU memory: close other GPU programs; 8 GB is the minimum.
- Re-run `check_setup` and pass its `fix:` lines on.

## Good to know

- Output: `out/<photo name>/avatar.glb` next to the photo; `avatar/views.png` is the preview,
  `statue/` the textured mesh before rigging.
- Lighting in the photo ends up in the texture; even, soft light gives the best skin.
- A head-to-toe photo gives a full body with moving arms, hands and legs. Where an arm or a leg touches something,
  the photo's pose is kept and only face, head and trunk move; `pose="free"` moves the limbs, at the risk of tears.
  A face in the shade: `light=2`. A small or badly lit face in a full-body photo: ask for a closer photo of the same
  person and pass it as `face_path`. For a better likeness from the side, offer `photo2avatar setup-head` once
  (about 5 GB of disk): it fits a head to the photo, and builds use it by themselves from then on. In a bust the arms are part of the
  clothes and do not move; the face, eyes, jaw, head and neck do.
