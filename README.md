# photo2avatar

**One photo in, a rigged, talking 3D avatar out.**

> Status: early development. `doctor`, `prep` and `build` up to a clean, textured statue work today;
> the face rig and skeleton are next.

Open image-to-3D models (TripoSG, Hunyuan3D, TRELLIS) produce a good-looking *statue*: no skeleton,
no facial expressions, no way to speak. photo2avatar turns that statue into an avatar you can use:

- Mixamo-named skeleton with `LeftEye` / `RightEye` bones
- 52 ARKit blendshapes + 15 Oculus visemes
- a GLB that loads straight into [TalkingHead](https://github.com/met4citizen/TalkingHead) and speaks with lip sync

```bash
photo2avatar build selfie.jpg      # today: out/selfie/statue/statue.glb; soon: out/selfie/avatar.glb
photo2avatar view out/selfie       # before/after viewer, "talk" button   (coming soon)
```

## Backends and licenses

photo2avatar itself is MIT. Each backend's model weights and inference code are **downloaded on first use,
not shipped here**, and keep their own licenses. Check them before you use the output:

| Backend | Output | VRAM (approx.) | Weights | Inference code |
|---|---|---|---|---|
| **TripoSG** (default) | shape | 8 GB | MIT | partly under the Tencent Hunyuan / FlashVDM Community Licenses: **not licensed in the EU, the UK or South Korea**; downloaded separately on first run |
| Hunyuan3D-2.1 | shape + PBR texture | 10 GB shape, 21 GB texture | Tencent Hunyuan Community: **not licensed in the EU, the UK or South Korea** | same |
| TRELLIS | shape + texture | 16 GB | MIT | MIT |

Other models used during preparation: BiRefNet (MIT), MediaPipe face landmarker and selfie segmenter
(Apache-2.0), MakeHuman / MPFB assets (CC0).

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

On an 8 GB card a build takes about 3 minutes; generation peaks at 4.4 GB of VRAM: the transformer leaves the GPU
before surface extraction, and below 12 GB the hierarchical extractor replaces the faster flash one (which
peaks above 8 GB). Weights are converted to fp16 once after download (3.8 GB on disk).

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
