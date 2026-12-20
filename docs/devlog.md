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
