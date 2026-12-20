# Devlog

## Milestone 1: skeleton + doctor

- Package `photo2avatar` (hatchling, uv), CLI with `build`, `view`, `doctor`. `build` and `view` only define
  their arguments for now.
- `doctor` checks Python, NVIDIA GPU and which backends fit in its VRAM, CUDA toolkit, PyTorch, Blender 4.2+,
  the MPFB extension with the CC0 packs `makehuman_system_assets`, `faceunits01`, `visemes02`, Node.js 20+,
  ffmpeg, disk and RAM. Exit code 1 if anything blocks the pipeline; `--json` for scripts.
- WSL details it catches: the Windows `node` leaking in through `/mnt/c`, the virtual disk reporting ~1 TB
  while the Windows drive holding it is the real limit, and the default RAM cap.
- Default backend: TripoSG (MIT, fits an 8 GB card). Hunyuan3D-2.1 and TRELLIS will need a remote runner
  on such cards.
- Reference machine: RTX 4060 8 GB, WSL2 Ubuntu 22.04, Blender 4.5.18 LTS, CUDA 12.8.

## Milestone 2: photo preparation

- `photo2avatar prep <photo>` writes `person.png` (RGBA 1024², the backends' input), `parts.png`,
  `face.json` (478 landmarks in the output frame, head pose, source->output transform, warnings) and
  `preview.jpg`.
- Face: MediaPipe Face Landmarker; the largest face wins. Eyes are levelled with the iris centres.
- Cut-out: BiRefNet portrait (ONNX) gives clean edges but keeps any salient object, so it is limited to the
  person component of MediaPipe's multiclass segmenter that touches the face. That model calls a held cup
  an "accessory", so accessories only count around the head (glasses, earrings, hats).
- BiRefNet at 1024² needs more than 5 GB of VRAM. On an 8 GB card under WSL the second run onwards spilled
  into shared memory and took 10-20 s; exact-size allocation plus shrinking the arena after each run brings
  it to ~1 s. On the CPU it went past 7.4 GB of RAM and was killed, so Linux x86-64 installs
  `onnxruntime-gpu` with its CUDA/cuDNN wheels.
- MediaPipe's native library links `libGLESv2` even on the CPU: `doctor` now checks it (Ubuntu: `libgles2`).
- Frontalisation is not done: a turned head only produces a warning. Revisit if backends struggle with it.
- Examples are renders of synthetic MakeHuman characters (`scripts/make_examples.py`), so the repository
  never holds a real person's photo.

## Milestone 3: TripoSG, photo -> raw mesh

- `photo2avatar build` runs prep, TripoSG and a clay turnaround render (`blender/render_views.py`).
  Output: `out/<name>/triposg/raw.glb`, `condition.png`, `generate.json`, `views.png`.
- Licensing: TripoSG's weights are MIT, but its inference code is partly derived from HunyuanDiT and
  FlashVDM (Tencent community licenses, not valid in the EU, UK or South Korea). The code is therefore not
  vendored: it is downloaded on first run from a pinned commit, checksum-verified, and only `triposg/`,
  `LICENSE`, `NOTICE` are unpacked. README states this in the license table. A clean-room rewrite
  (diffusers' Apache-2.0 components, no FlashVDM) is planned for milestone 7.
- 8 GB VRAM: the stock pipeline peaked at 11.9 GB (spilling to shared memory under WSL). Moving the
  transformer and DINOv2 to the CPU after the last denoising step and using the hierarchical extractor at
  depth 9 instead of the flash one gives 4.4 GB peak and the same surface (1.3-1.5 M faces), ~70 s.
  Depth 8 with the flash extractor was faster but visibly blocky.
- RAM (7.6 GB under WSL): loading the fp32 weights peaked around 7 GB. They are converted to fp16
  tensor by tensor after download and the fp32 copy is deleted; the process now peaks at ~5 GB, and the
  pipeline is unloaded before Blender runs.
- Environment: torch 2.9.1+cu128 pinned (diso is compiled against exactly that version), diffusers <0.34
  and transformers <4.53 (TripoSG dates from April 2025). uv-managed Python, because the system Python had
  no headers for building diso.
