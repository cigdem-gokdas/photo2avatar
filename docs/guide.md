# Guide

[Back to the README](../README.md) · [Türkçe](rehber.md)

## Your avatar, step by step
1. **Install** (once): see [Install](#install). `uv run photo2avatar doctor` must end with `0 problem(s)`; each line
   that is not OK says how to fix it. The first build also downloads the model weights (a few GB).
2. **Pick the photo**, a JPEG or PNG (export iPhone HEIC photos as JPEG). One person, sharp, facing the camera. Any background works: the person is cut out.
   - Full body: head to toe in the frame, feet visible, arms a little away from the body, nothing in front of
     you. Hold the phone upright at chest height and let the person fill most of the picture's height: the
     face is only as detailed as its pixels (`prep` warns below 120 px).
   - Bust: head and shoulders, the face at least 300 px wide.
   - Even light. Hard sun or a strong lamp from one side stays in the texture. A face in the shade comes out dark:
     `--light 2` makes the colours brighter.
   - A full-body photo shows the face small. `--face closer.jpg` takes it from a second photo of the same person,
     facing the camera the same way; hair, clothes and body stay the first one's.
3. **Check the cut-out first** (about 20 seconds):
   ```bash
   uv run photo2avatar prep me.jpg          # -> out/me/prep/preview.jpg, and warnings about the photo
   ```
   Look at `preview.jpg`: the person must be whole, with no background left on. If not, take another photo; a
   later step cannot repair it.
4. **Build** (about 3 minutes on an 8 GB card, 6 with the head model):
   ```bash
   uv run photo2avatar build me.jpg         # -> out/me/avatar.glb, preview in out/me/avatar/views.png
   ```
   Close other programs that use the GPU or much memory; the build needs about 6 GB of RAM. If the shape
   itself came out odd, try another one with `--seed 7`.
5. **Look at it and let it talk:**
   ```bash
   uv run photo2avatar view out/me          # http://127.0.0.1:8765/ : type a sentence, try the motions
   ```
6. **Use it:** `out/me/avatar.glb` is one ordinary file for our [player](player.md), three.js, Blender or a game engine.
   After updating the code, `uv run python scripts/rebuild.py out/me` redoes texture and rig in about a
   minute and keeps the shape.

Your photo stays on your computer (unless you choose `--where hf`), and `out/` is not tracked by git.

## Install
Linux with an NVIDIA GPU and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/cigdem-gokdas/photo2avatar && cd photo2avatar
uv sync --extra triposg            # torch, transformers ... ; TripoSG weights (MIT) come on first run
uv run photo2avatar doctor
```

### A better likeness from the side

Optional:

```bash
uv run photo2avatar setup-head     # once; about 5 GB of disk with the models
```

A single photo says little about a face's depth, so by default the relief comes mostly from a typical head. With this
step [GNM](https://github.com/google/GNM) (Google, code and weights Apache-2.0) fits a head to the photo, in an
environment of its own: 2 minutes more per build on the CPU, 6 GB of RAM. Builds use it by themselves once it is
there (`--head auto|gnm|template`), and fall back to the typical head if it does not fit.

`doctor` checks the GPU and which backends fit in its VRAM, PyTorch, Blender 4.2+,
ONNX Runtime on CUDA, the MPFB extension with its CC0 asset packs, Node.js, ffmpeg, free disk space and RAM, and says how to fix
anything that is missing.

## Full bodies
A head-to-toe photo (arms a little away from the sides works best) gives a full-body avatar that
stands, turns and gestures:

![Full-body photos and their avatars: standing, hand up, shrug, namaste](../examples/full_body.jpg)

*Synthetic head-to-toe photos and the avatars built from them. The last photo is the hard case: arms against the body and hands on the skirt.*

- Stand with the arms a little away from the body, head to toe in the frame, feet visible.
- Arms against the body, a hand on the skirt or crossed legs: the avatar keeps the pose of the photo, and the face, head
  and trunk move. `--pose free` cuts the limbs loose anyway (experimental: seams can tear); `--pose keep` keeps the pose
  of any full-body photo.
- Hands and shoes are replaced by the template's, in the photo's colours. Boots become low shoes.

[How it is done](how-it-works.md#full-bodies)

## No big GPU?
**Colab**: [notebooks/colab.ipynb](../notebooks/colab.ipynb) sets up a free T4 runtime
(`scripts/setup_colab.sh`: uv, Blender, MPFB and its CC0 assets, Node.js), builds the avatar from an
uploaded photo and hands you the GLB.

**Hugging Face Spaces** (experimental): generate only the shape on the model's public demo Space, run the
rest locally (Blender and a small GPU or none for MediaPipe):

```bash
uv sync --extra hf
HF_TOKEN=hf_... uv run photo2avatar build selfie.jpg --where hf --backend trellis   # or triposg, hunyuan
```

This **uploads the prepared photo** to a third-party service. Anonymous ZeroGPU quota is a few minutes a
day; a free Hugging Face token gives more. Each Space exports in its own axes: the mesh is turned into
TripoSG's frame by trying the 24 axis-aligned rotations on a quick clay render and keeping the one where
MediaPipe finds an upright, frontal face.

## Claude Code plugin
```
/plugin marketplace add cigdem-gokdas/photo2avatar
/plugin install photo2avatar@photo2avatar
```

Then ask for it in plain words ("make a talking avatar from ~/Pictures/me.jpg") or run
`/photo2avatar:photo-to-avatar ~/Pictures/me.jpg`. The plugin brings a skill (the playbook: check the
machine, build, preview, what to do when something fails) and a small MCP server (needs only
[uv](https://docs.astral.sh/uv/)) with four tools:

| Tool | What it does |
|---|---|
| `check_setup` | runs `photo2avatar doctor` and passes on each fix |
| `install` | clones this repository into the plugin's data folder and runs `uv sync --extra triposg` |
| `build_avatar` | photo -> `avatar.glb`, returns the log and a preview image Claude can look at |
| `preview_avatar` | starts the viewer for a built avatar and opens the browser |

If you already have a clone set up, point the plugin at it with `PHOTO2AVATAR_PROJECT=/path/to/photo2avatar`
instead of `install`. The plugin never runs `sudo`: drivers, Blender and other system software stay your call.
