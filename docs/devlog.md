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
