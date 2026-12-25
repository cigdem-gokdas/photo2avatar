# photo2avatar

**One photo in, a rigged, talking 3D avatar out.**

[![CI](https://github.com/cigdem-gokdas/photo2avatar/actions/workflows/ci.yml/badge.svg)](https://github.com/cigdem-gokdas/photo2avatar/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cigdem-gokdas/photo2avatar/blob/main/notebooks/colab.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![Three avatars talking](examples/talking.gif)

![Photo and avatar side by side](examples/before_after.jpg)

*Synthetic input photos (left of each pair) and the avatars built from them, talking in photo2avatar's own player.*

> Status: early development. `build` goes from one photo to a GLB that talks, blinks and moves,
> `view` shows it talking in Turkish or English, and a Claude Code plugin drives both.

Open image-to-3D models (TripoSG, Hunyuan3D, TRELLIS) produce a good-looking *statue*: no skeleton,
no facial expressions, no way to speak. photo2avatar turns that statue into an avatar you can use:

- a skeleton of our own, fitted to the person, with fingers and eyes (Mixamo bone names)
- 52 ARKit face shapes + 15 mouth shapes for speech
- ten motions inside the file: breathing, nod, wave, a full turn, OK, thumbs up, shrug, namaste ...
- a small web player of our own: lip sync in Turkish and English, blinks, gaze, moods (needs only three.js)

```bash
git clone https://github.com/cigdem-gokdas/photo2avatar && cd photo2avatar
uv sync --extra triposg            # Linux + NVIDIA GPU (8 GB); see Install
uv run photo2avatar doctor         # what is missing and how to fix it
uv run photo2avatar build examples/inputs/ayla.jpg   # -> out/ayla/avatar.glb (~3 MB), about 3 minutes
uv run photo2avatar view out/ayla      # photo | statue | talking avatar in the browser
```

Works on Linux and on Windows through WSL2. No GPU? [Colab](#no-big-gpu) or `--where hf`. In Claude Code:
`/plugin marketplace add cigdem-gokdas/photo2avatar`, then `/plugin install photo2avatar@photo2avatar`.

## Make your own avatar, step by step

1. **Install** (once): see [Install](#install). `uv run photo2avatar doctor` must end with `0 problem(s)`; each line
   that is not OK says how to fix it. The first build also downloads the model weights (a few GB).
2. **Pick the photo**, a JPEG or PNG (export iPhone HEIC photos as JPEG). One person, sharp, facing the camera. Any background works: the person is cut out.
   - Full body: head to toe in the frame, feet visible, arms a little away from the body, nothing in front of
     you. Hold the phone upright at chest height and let the person fill most of the picture's height: the
     face is only as detailed as its pixels (`prep` warns below 120 px).
   - Bust: head and shoulders, the face at least 300 px wide.
   - Even light. Hard sun or a strong lamp from one side stays in the texture. A face in the shade comes out dark:
     `--light 2` makes the colours brighter.
3. **Check the cut-out first** (about 20 seconds):
   ```bash
   uv run photo2avatar prep me.jpg          # -> out/me/prep/preview.jpg, and warnings about the photo
   ```
   Look at `preview.jpg`: the person must be whole, with no background left on. If not, take another photo; a
   later step cannot repair it.
4. **Build** (3 to 4 minutes on an 8 GB card):
   ```bash
   uv run photo2avatar build me.jpg         # -> out/me/avatar.glb, preview in out/me/avatar/views.png
   ```
   Close other programs that use the GPU or much memory; the build needs about 6 GB of RAM. If the shape
   itself came out odd, try another one with `--seed 7`.
5. **Look at it and let it talk:**
   ```bash
   uv run photo2avatar view out/me          # http://127.0.0.1:8765/ : type a sentence, try the motions
   ```
6. **Use it:** `out/me/avatar.glb` is one ordinary file for our [player](#player), three.js, Blender or a game engine.
   After updating the code, `uv run python scripts/rebuild.py out/me` redoes texture and rig in about a
   minute and keeps the shape.

Your photo stays on your computer (unless you choose `--where hf`), and `out/` is not tracked by git.

## Backends and licenses

photo2avatar itself is MIT. Model weights are **downloaded on first use, not shipped here**, and keep their own
licenses. Check them before you use the output:

| Backend | Output | VRAM (approx.) | Weights | Inference code |
|---|---|---|---|---|
| **TripoSG** (default) | shape | 8 GB | MIT | **photo2avatar's own (MIT)**: an independent implementation, see below |
| Hunyuan3D-2.1 (`--where hf` only) | shape + PBR texture | 10 GB shape, 21 GB texture | Tencent Hunyuan Community: **not licensed in the EU, the UK or South Korea** | same, runs on the authors' Space |
| TRELLIS (`--where hf` only) | shape + texture | 16 GB | MIT | MIT, runs on the community Space |
| TRELLIS.2 (`--where hf --backend trellis2`) | shape + texture | 24 GB | MIT | untested: its Space asks for more GPU time than a free account has |

Only the shape is taken from any backend: the texture always comes from your photo.

TripoSG's published inference code is partly under the Tencent Hunyuan / FlashVDM Community Licenses, which
do not apply in the EU, the UK or South Korea. photo2avatar does not use it: `photo2avatar/backends/tsg` is
its own implementation of the networks, the sampler and the surface extraction, written from the paper
([arXiv:2502.06608](https://arxiv.org/abs/2502.06608)), the configs and tensor names of the MIT weights, and
the inputs and outputs of the original modules observed as black boxes (not from the original source). On
the same image and seed each denoising step agrees with the original to fp16 precision (~1e-3); over 50
steps with guidance 7 the rounding differences grow, and the final shapes differ by about 0.4% of their
size. This is an engineering note, not legal advice.

Other models and assets: GNM head model (Apache-2.0, optional, downloaded by `setup-head`), BiRefNet (MIT), MediaPipe face landmarker and selfie segmenter (Apache-2.0),
MakeHuman / MPFB assets (CC0: the template body, skin, eyes, and the `shoes05` sneaker; MakeHuman clothes
released as CC0 in 2020 by Data Collection AB, Joel Palmius and Jonas Hauquier), glTF-Transform for compression
(MIT, run with `npx`), three.js in the web player (MIT). The skeleton, its skin weights, the motions, the lip sync
and the player are photo2avatar's own.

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

On an 8 GB card a full build takes about 3 minutes and peaks at 3.4 GB of VRAM and ~5.5 GB of RAM: each
network sits on the GPU only while it runs, and the surface is extracted coarse to fine (a 129³ grid, then
refined to 513³ only near the surface: ~9 M decoder queries instead of 135 M). Weights are converted to
fp16 once after download (3.8 GB on disk).

## Face rig and skeleton

```bash
photo2avatar build selfie.jpg      # ... -> out/selfie/avatar.glb
```

![Avatar](examples/avatar/ayla.jpg)

| ![talking](examples/avatar/ayla_talking.jpg) | ![talking](examples/avatar/deniz_talking.jpg) | ![talking](examples/avatar/kerem_talking.jpg) |
|---|---|---|

*Mid-sentence in the player.*

A generated statue has no mouth to open and no eyelids to close, so the face comes from a template:
an MPFB human (CC0) with eyes, teeth, tongue, eyelashes, 52 ARKit and 15 Oculus viseme shape keys, on our own
skeleton.

1. **Fit**: MediaPipe finds the same 478 points on clay renders of the template and of the statue. A
   similarity transform, a smooth landmark warp and a membrane-regularised surface fit put the template's
   face on the statue's (within 0.6 mm for 95% of the face); eyelids and the mouth keep their own shape.
2. **Clothes** stay the statue's own surface. Where the template head takes over, the statue is cut out and
   dives under the template's edge, so there is no visible seam line.
   **Hair** takes its length, outline and colours from the statue, but is built anew as locks over a smooth volume
   (`photo2avatar/rig/hair.py`), on a head that is skin all round. Under a hat the statue's own hair stays.
3. **Texture**: the template's head gets its own UV layout (the face takes about half of it) and reads its
   colours off the statue; eyelids take the surrounding skin tone, the mouth inside is dark, the iris
   texture is the MPFB one closest to the photo's iris colour.
4. **Skeleton** (`photo2avatar/blender/skeleton.py`): 67 bones, placed on the joints of the MakeHuman base mesh and
   moved to the fitted positions. One rule sets how they face: trunk and legs to the front, feet up, arms and
   fingers to the palm's side. Skin weights start from Blender's bone heat and are then settled where we know
   better: the face belongs to the head alone, the hand starts at the wrist, a finger is moved only by its own
   bones. Hair and clothes are skinned to head, neck and upper spine, copying the template's weights where the
   two meet. A bust stands on a full skeleton too: two tiny triangles on the toes mark the floor for players that
   look for the lowest point.
5. **Compression**: meshopt geometry and WebP textures with glTF-Transform, about 3 MB.

Check an avatar in headless Chromium (needs Node.js): it loads, talks, blinks, and every motion keeps the skin
whole, the feet on the floor and the hands attached.

```bash
cd scripts/player_check && npm install && npx playwright install chromium
node run.mjs ../../out/selfie/avatar.glb shots       # prints {"ok": true, ...} and writes a picture per motion
```

`node scripts/face_sheet/run.mjs avatar.glb outdir` takes close-ups of blinks, mouth shapes and expressions
(uses the install above); cracks and seams show there first. `scripts/threejs_check` looks at the same file in
plain three.js, without our player.

Known limits: lighting baked into the photo stays in the texture (bright photos look washed out). In a
bust the arms are part of the clothes and do not move; a full-body photo gives moving arms and legs (below).

## Full body (first version)

A head-to-toe photo (arms a little away from the sides works best) gives a full-body avatar that
stands, turns and gestures:

![Full-body photos and their avatars: standing, hand up, shrug, namaste](examples/full_body.jpg)

*Synthetic head-to-toe photos and the avatars built from them. The last photo is the hard case: arms against the body and hands on the skirt.*

- `prep` notices a standing person (taller than ~5.5 face heights), finds a face that is too small for the
  whole photo in a zoomed crop, and reads 33 body landmarks with MediaPipe Pose (Apache-2.0, downloaded on
  first use). It warns about hidden joints, raised arms and arms against the body.
- The clean-up keeps the feet, and the mesh's own face is found in a zoomed clay render.
- The rig puts each limb joint at the photo's x/y and the middle of the statue's cross-section in depth (feet
  from the mesh itself), skins the statue with Blender's bone-heat weights, turns the arms and legs to an
  A-pose and makes that the rest pose. The face rig is the same as for busts.
- Generated hands are mittens, often fused with a hip or the clothes, so they are cut off and replaced by the
  template's hands, with fingers, tinted to the skin of the forearms (or of the face and legs under sleeves).
  The photo's hands are kept out of the texture, and arm weights are held to each arm bone, so a hand that
  rested on a skirt does not drag it along. Where an arm touched the body in the photo, the stretched surface
  between them is cut and closed.
- Arms against the body, a hand on the skirt, crossed legs: there the generated shape is one surface, and cutting it
  apart leaves holes and guesses. Such a photo keeps its pose: the statue stays whole, exactly as photographed,
  and the face, head and trunk move. `--pose free` cuts the limbs loose anyway, for the motions (experimental: seams
  can tear), and `--pose keep` keeps the pose of any full-body photo.
- Generated feet are flat flippers or sock-like stumps, so when the photo shows shoes they are cut below the
  ankle and replaced by a template sneaker (MPFB's `shoes05`, CC0, without its sock) on the foot bones,
  tinted to the photo's shoe colour and standing where the statue's feet stood. Bare or hidden feet keep the
  statue's own.

Weak spots: where a hand or arm touched the clothes in the photo the texture can keep faint marks, prints and
logos are not continued on the back (stripes are), boots become low shoes, and skirts and long loose hair move
with the legs and the head rather than on their own.

### The face

The image-to-3D model draws a whole body at once, so the face gets few of its points and comes out as somebody
else's. The statue's face is therefore moved into the photo's proportions (478 landmarks, with their relief) before
it is painted, the skin beside the face runs on from the face's own colours, and a crown that sunglasses or
a hairband pressed flat is filled out to a skull that fits the face. Light from one side is evened out first, or
half of the face would stay in shadow whichever way the avatar turns. Generated faces are also flat: most of the
relief from the nose to the jaw follows a well-formed head, and the head is as wide as its silhouette in the photo.
From one front view the profile is a likely one, not a measured one.

Glasses are taken off the photo and built again as an object on the head. Behind dark lenses the eyes are a guess, so
`build` warns and asks for a photo without them. Beards and hats keep their own colours.

## Viewer

```bash
photo2avatar view out/selfie       # http://127.0.0.1:8765/ opens in the default browser
```

![Viewer](examples/viewer.jpg)

The photo, the statue on a turntable and the avatar side by side. Type a sentence, pick English or
Turkish and press *Speak*: the browser's own speech synthesis talks, if a voice for that language is installed
(otherwise the lips move alone), or pick an audio file of the text. Choose a mood, a camera and a motion. The page
loads three.js from jsDelivr; the server only hands out the files it shows.

### Player

The player is one small module you can take along (`photo2avatar/player/`: `player.js` and `lips.js`). It needs
three.js in the page's import map and nothing else:

```js
import { Player } from "./player/player.js";
const p = new Player(document.getElementById("stage"));
await p.load("avatar.glb");
p.say("Merhaba!", { lang: "tr" });              // the browser's voice, or { audio: anAudioBuffer }
p.play("wave");                                 // p.motions lists what the file has
p.mood("happy");  p.view("upper");              // neutral happy sad angry surprised; head upper full
```

- **Lips** (`lips.js`): Turkish is read letter by letter as it is written, English by about ninety spelling rules;
  numbers are spelled out. Neighbouring sounds blend into each other, and the lips really close on p, b and m.
  With a recording, words are laid only over the parts where something is heard and vowels open with its
  loudness; with the browser's voice, the lips are pulled back in step at each word it reports. If your speech
  service gives word times, pass `words: [["merhaba", 0.1, 0.6], ...]`.
- **Life**: breathing and a slight sway, blinks (sometimes double), small eye movements, eyes and part of the head
  turned to the camera, little nods while talking.
- **Layers**: rest pose, idle loop, motions fading in and out, then the head's own turns, so a wave can start in
  the middle of a sentence or of another motion.
- `new Player(el, { manual: true, seed: 7 })` runs only when you call `tick(seconds)` and repeats exactly: that is
  how the checks and the pictures here are made.

Bone and shape names follow common conventions, so the file also works in other avatar players, for example
[TalkingHead](https://github.com/met4citizen/TalkingHead).

### Motions

Every avatar carries its own animations inside the GLB, made in Blender for that avatar's proportions: `idle`
(breathing and a slight sway), `nod` (yes) and `shake` (no) for all, and for full bodies `wave`, `turn` (a full turn
in place on small steps, pivoting on the planted foot), `ok`, `handup`, `thumbsup`, `shrug` and `namaste`. Poses are
given as directions in space and solved on each avatar's own bones: where the wrists have to be so that the palms
meet in front of this chest, which way this hand's fingers curl. They are ordinary glTF animations, so three.js
(`AnimationMixer`), model-viewer, Blender or a game engine play them as they are; only the bones a motion needs are
animated.

## Install

Linux with an NVIDIA GPU, the CUDA toolkit (`nvcc`, to compile `diso`) and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/cigdem-gokdas/photo2avatar && cd photo2avatar
uv sync --extra triposg            # torch, transformers, diso ... ; TripoSG weights (MIT) come on first run
uv run photo2avatar doctor
```

Optional, for a better likeness from the side:

```bash
uv run photo2avatar setup-head     # once; about 5 GB of disk with the models
```

A single photo says little about a face's depth, so by default the relief comes mostly from a typical head. With this
step [GNM](https://github.com/google/GNM) (Google, code and weights Apache-2.0) fits a head to the photo, in an
environment of its own: 2 minutes more per build on the CPU, 6 GB of RAM. Builds use it by themselves once it is
there (`--head auto|gnm|template`), and fall back to the typical head if it does not fit.

`doctor` checks the GPU and which backends fit in its VRAM, the CUDA toolkit, PyTorch, Blender 4.2+,
ONNX Runtime on CUDA, the MPFB extension with its CC0 asset packs, Node.js, ffmpeg, free disk space and RAM, and says how to fix
anything that is missing.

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

## No big GPU?

**Colab**: [notebooks/colab.ipynb](notebooks/colab.ipynb) sets up a free T4 runtime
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

## License

MIT. See [LICENSE](LICENSE). Third-party models and code keep their own licenses: see
[Backends and licenses](#backends-and-licenses).

Türkçe: [README.tr.md](README.tr.md)
