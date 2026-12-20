# photo2avatar

**One photo in, a rigged, talking 3D avatar out.**

> Status: early development. `build` goes from one photo to a GLB that talks and blinks in TalkingHead;
> the viewer, more backends and the Claude Code plugin are next.

Open image-to-3D models (TripoSG, Hunyuan3D, TRELLIS) produce a good-looking *statue*: no skeleton,
no facial expressions, no way to speak. photo2avatar turns that statue into an avatar you can use:

- Mixamo-named skeleton with `LeftEye` / `RightEye` bones
- 52 ARKit blendshapes + 15 Oculus visemes
- a GLB that loads straight into [TalkingHead](https://github.com/met4citizen/TalkingHead) and speaks with lip sync

```bash
photo2avatar build selfie.jpg      # -> out/selfie/avatar.glb (~3 MB)
photo2avatar view out/selfie       # photo | statue | talking avatar in the browser
```

## Backends and licenses

photo2avatar itself is MIT. Each backend's model weights and inference code are **downloaded on first use,
not shipped here**, and keep their own licenses. Check them before you use the output:

| Backend | Output | VRAM (approx.) | Weights | Inference code |
|---|---|---|---|---|
| **TripoSG** (default) | shape | 8 GB | MIT | partly under the Tencent Hunyuan / FlashVDM Community Licenses: **not licensed in the EU, the UK or South Korea**; downloaded separately on first run |
| Hunyuan3D-2.1 | shape + PBR texture | 10 GB shape, 21 GB texture | Tencent Hunyuan Community: **not licensed in the EU, the UK or South Korea** | same |
| TRELLIS | shape + texture | 16 GB | MIT | MIT |

Other models and assets: BiRefNet (MIT), MediaPipe face landmarker and selfie segmenter (Apache-2.0),
MakeHuman / MPFB assets (CC0), TalkingHead's MPFB rig and weights (CC0, by Mika Suominen; its bone axis
table is read from the MIT-licensed add-on), glTF-Transform for compression (MIT, run with `npx`).

## Photo preparation

```bash
photo2avatar prep selfie.jpg       # -> out/selfie/prep/person.png, face.json, preview.jpg
```

Finds the face (MediaPipe, 478 landmarks + head pose), cuts the person out (BiRefNet portrait), drops
objects the matte picked up along the way (tables, cups, phones), levels the eyes and crops a centred square.
It warns when the head is turned, the face is small or partly hidden.

![prep preview](examples/prep/ayla.jpg)

*Synthetic MakeHuman character, not a real person. See [examples](examples/).*

## From photo to textured statue

```bash
photo2avatar build selfie.jpg      # prep -> TripoSG -> clean-up + texture -> out/selfie/statue/statue.glb
```

![TripoSG raw mesh](examples/triposg/ayla.jpg)
![Textured statue](examples/statue/ayla.jpg)

1. **Shape**: TripoSG, from the prepared cut-out.
2. **Clean-up**: floaters removed, ragged bottom cut and capped, real-world scale from the eyes
   (63 mm apart), y up, face towards +z, decimated to 60k triangles and UV-unwrapped in Blender.
3. **Texture**: the photo is projected wherever the surface faces the camera and is not hidden; the rest
   (back, sides, top of the head) is filled along the surface from the visible colours, hair from hair only.
   The generated face rarely puts eyes and mouth exactly where the photo has them, so MediaPipe also runs on
   a clay render of the mesh and a local warp moves the photo's features onto the geometry's.
4. `post.json` keeps the photo-mesh projection and the 478 face landmarks in 3D for the face rig.

On an 8 GB card a full build takes about 3 minutes; generation peaks at 4.4 GB of VRAM: the transformer leaves the GPU
before surface extraction, and below 12 GB the hierarchical extractor replaces the faster flash one (which
peaks above 8 GB). Weights are converted to fp16 once after download (3.8 GB on disk).

## Face rig and skeleton

```bash
photo2avatar build selfie.jpg      # ... -> out/selfie/avatar.glb
```

![Avatar](examples/avatar/ayla.jpg)

| ![talking](examples/avatar/ayla_talking.jpg) | ![talking](examples/avatar/deniz_talking.jpg) | ![talking](examples/avatar/kerem_talking.jpg) |
|---|---|---|

*Mid-sentence in TalkingHead (headless check, lip sync from word timings).*

A generated statue has no mouth to open and no eyelids to close, so the face comes from a template:
an MPFB human (CC0) with TalkingHead's rig, eyes, teeth, tongue, eyelashes, 52 ARKit and 15 Oculus viseme
shape keys.

1. **Fit**: MediaPipe finds the same 478 points on clay renders of the template and of the statue. A
   similarity transform, a smooth landmark warp and a membrane-regularised surface fit put the template's
   face on the statue's (within 0.6 mm for 95% of the face); eyelids and the mouth keep their own shape.
2. **Hair and clothes** stay the statue's own surface. Where the template face takes over, the statue is
   cut out and dives under the template's edge, so there is no visible seam line; the rest of the template
   head sits just inside the hair.
3. **Texture**: the template's head gets its own UV layout (the face takes about half of it) and reads its
   colours off the statue; eyelids take the surrounding skin tone, the mouth inside is dark, the iris
   texture is the MPFB one closest to the photo's iris colour.
4. **Skeleton**: bones go to the fitted positions with Mixamo/Ready Player Me axes (TalkingHead sets
   absolute bone rotations); hair and clothes are skinned to head, neck and upper spine, copying the
   template's weights where the two meet. The avatar is a bust on a full skeleton: two tiny triangles on the
   toes keep players that stand the lowest point on the floor from sinking it.
5. **Compression**: meshopt geometry and WebP textures with glTF-Transform, about 3 MB.

Check an avatar the way the acceptance test does (headless Chromium, needs Node.js):

```bash
cd scripts/talkinghead_check && npm install && npx playwright install chromium
node run.mjs ../../out/selfie/avatar.glb shot.png    # prints {"ok": true, ...}: loaded, lip-syncs, blinks
```

Known limits: lighting baked into the photo stays in the texture (bright photos look washed out under
TalkingHead's lights); the arms are part of the clothes and do not follow hand gestures.

## Viewer

```bash
photo2avatar view out/selfie       # http://127.0.0.1:8765/ opens in the default browser
```

![Viewer](examples/viewer.jpg)

The photo, the statue on a turntable and the avatar side by side. Type a sentence, pick English or
Turkish and press *Speak*: the browser's own speech synthesis talks (if a voice for that language is
installed) while TalkingHead moves the lips from estimated word timings, or pick an audio file and the
lips follow the typed text over its length. The page loads three.js and TalkingHead from jsDelivr; the
server only hands out the three files it shows.

## Install

Linux with an NVIDIA GPU, the CUDA toolkit (`nvcc`, to compile `diso`) and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/cigdem-gokdas/photo2avatar && cd photo2avatar
uv sync --extra triposg            # torch, diffusers, diso ... ; TripoSG code + weights come on first run
uv run photo2avatar doctor
```

`doctor` checks the GPU and which backends fit in its VRAM, the CUDA toolkit, PyTorch, Blender 4.2+,
ONNX Runtime on CUDA, the MPFB extension with its CC0 asset packs, Node.js, ffmpeg, free disk space and RAM, and says how to fix
anything that is missing.

## License

MIT. See [LICENSE](LICENSE). Third-party models and code keep their own licenses: see
[Backends and licenses](#backends-and-licenses).

Türkçe: [README.tr.md](README.tr.md)
