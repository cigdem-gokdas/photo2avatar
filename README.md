# photo2avatar

**One photo in, a rigged, talking 3D avatar out.**

> Status: early development. `photo2avatar doctor` and `photo2avatar prep` work today.

Open image-to-3D models (TripoSG, Hunyuan3D, TRELLIS) produce a good-looking *statue*: no skeleton,
no facial expressions, no way to speak. photo2avatar turns that statue into an avatar you can use:

- Mixamo-named skeleton with `LeftEye` / `RightEye` bones
- 52 ARKit blendshapes + 15 Oculus visemes
- a GLB that loads straight into [TalkingHead](https://github.com/met4citizen/TalkingHead) and speaks with lip sync

```bash
photo2avatar build selfie.jpg      # -> out/selfie/avatar.glb   (coming soon)
photo2avatar view out/selfie       # before/after viewer, "talk" button   (coming soon)
```

## Photo preparation

```bash
photo2avatar prep selfie.jpg       # -> out/selfie/prep/person.png, face.json, preview.jpg
```

Finds the face (MediaPipe, 478 landmarks + head pose), cuts the person out (BiRefNet portrait), drops
objects the matte picked up along the way (tables, cups, phones), levels the eyes and crops a centred square.
It warns when the head is turned, the face is small or partly hidden.

![prep preview](examples/prep/ayla.jpg)

*Synthetic MakeHuman character, not a real person. See [examples](examples/).*

## Check your machine

```bash
uv tool install git+https://github.com/cigdem-gokdas/photo2avatar
photo2avatar doctor
```

`doctor` checks the GPU and which backends fit in its VRAM, the CUDA toolkit, PyTorch, Blender 4.2+,
ONNX Runtime on CUDA, the MPFB extension with its CC0 asset packs, Node.js, ffmpeg, free disk space and RAM, and says how to fix
anything that is missing.

## Backends

| Backend | Output | VRAM (approx.) | License |
|---|---|---|---|
| **TripoSG** (default) | shape | 8 GB | MIT |
| TRELLIS | shape + texture | 16 GB | MIT |
| Hunyuan3D-2.1 | shape + PBR texture | 10 GB shape, 21 GB texture | Tencent Hunyuan Community: **not licensed in the EU, UK or South Korea** |

## License

MIT. See [LICENSE](LICENSE). Model weights are downloaded separately and keep their own licenses
(BiRefNet: MIT; MediaPipe models: Apache-2.0).

Türkçe: [README.tr.md](README.tr.md)
