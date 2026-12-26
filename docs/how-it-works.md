# How it works

[Back to the README](../README.md)

## Photo preparation
```bash
photo2avatar prep selfie.jpg       # -> out/selfie/prep/person.png, face.json, preview.jpg
```

Finds the face (MediaPipe, 478 landmarks + head pose), cuts the person out (BiRefNet portrait), drops
objects the matte picked up along the way (tables, cups, phones), levels the eyes and crops a centred square.
It warns when the head is turned, the face is small or partly hidden.

![prep preview](../examples/prep/ayla.jpg)

*Synthetic MakeHuman character, not a real person. See [examples](../examples/).*

## From photo to textured statue
```bash
photo2avatar build selfie.jpg      # prep -> TripoSG -> clean-up + texture -> out/selfie/statue/statue.glb
```

![TripoSG raw mesh](../examples/triposg/ayla.jpg)
![Textured statue](../examples/statue/ayla.jpg)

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

![Avatar](../examples/avatar/ayla.jpg)

| ![talking](../examples/avatar/ayla_talking.jpg) | ![talking](../examples/avatar/deniz_talking.jpg) | ![talking](../examples/avatar/kerem_talking.jpg) |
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

## The face
The image-to-3D model draws a whole body at once, so the face gets few of its points and comes out as somebody
else's. The statue's face is therefore moved into the photo's proportions (478 landmarks, with their relief) before
it is painted, the skin beside the face runs on from the face's own colours, and a crown that sunglasses or
a hairband pressed flat is filled out to a skull that fits the face. Light from one side is evened out first, or
half of the face would stay in shadow whichever way the avatar turns. Generated faces are also flat: most of the
relief from the nose to the jaw follows a well-formed head, and the head is as wide as its silhouette in the photo.
From one front view the profile is a likely one, not a measured one.

Glasses are taken off the photo and built again as an object on the head. Behind dark lenses the eyes are a guess, so
`build` warns and asks for a photo without them. Beards and hats keep their own colours.

## Full bodies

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

## Backends
photo2avatar itself is MIT. Model weights are **downloaded on first use, not shipped here**, and keep their own
licenses. Check them before you use the output:

| Backend | Output | VRAM (approx.) | Weights | Inference code |
|---|---|---|---|---|
| **TripoSG** (default) | shape | 8 GB | MIT | **photo2avatar's own (MIT)**: an independent implementation, see below |
| Hunyuan3D-2.1 (`--where hf` only) | shape + PBR texture | 10 GB shape, 21 GB texture | Tencent Hunyuan Community: **not licensed in the EU, the UK or South Korea** | same, runs on the authors' Space |
| TRELLIS (`--where hf` only) | shape + texture | 16 GB | MIT | MIT, runs on the community Space |
| TRELLIS.2 (`--where hf --backend trellis2`) | shape + texture | 24 GB | MIT | untested: its Space asks for more GPU time than a free account has |

Only the shape is taken from any backend: the texture always comes from your photo.

## TripoSG without its restricted code

TripoSG's published inference code is partly under the Tencent Hunyuan / FlashVDM Community Licenses, which
do not apply in the EU, the UK or South Korea. photo2avatar does not use it: `photo2avatar/backends/tsg` is
its own implementation of the networks, the sampler and the surface extraction, written from the paper
([arXiv:2502.06608](https://arxiv.org/abs/2502.06608)), the configs and tensor names of the MIT weights, and
the inputs and outputs of the original modules observed as black boxes (not from the original source). On
the same image and seed each denoising step agrees with the original to fp16 precision (~1e-3); over 50
steps with guidance 7 the rounding differences grow, and the final shapes differ by about 0.4% of their
size. This is an engineering note, not legal advice.

## Models and assets

Other models and assets: GNM head model (Apache-2.0, optional, downloaded by `setup-head`), BiRefNet (MIT), MediaPipe face landmarker and selfie segmenter (Apache-2.0),
MakeHuman / MPFB assets (CC0: the template body, skin, eyes, and the `shoes05` sneaker; MakeHuman clothes
released as CC0 in 2020 by Data Collection AB, Joel Palmius and Jonas Hauquier), glTF-Transform for compression
(MIT, run with `npx`), three.js in the web player (MIT). The skeleton, its skin weights, the motions, the lip sync
and the player are photo2avatar's own.
