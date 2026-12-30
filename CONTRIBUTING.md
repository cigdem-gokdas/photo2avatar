# Contributing

Thanks for helping. Small, focused changes are easiest to review.

## Where help is wanted

- [Let long hair and skirts move on their own](https://github.com/cigdem-gokdas/photo2avatar/issues/1)
- [Tell us how the Colab notebook went](https://github.com/cigdem-gokdas/photo2avatar/issues/2) · a good first one

The current list: [help wanted](https://github.com/cigdem-gokdas/photo2avatar/issues?q=is%3Aopen+label%3A%22help+wanted%22). Something else is welcome too; for a big change open an issue first.

## Setup

```bash
uv sync --extra triposg --extra hf
uv run photo2avatar doctor
```

`doctor` checks the GPU, PyTorch, Blender with MPFB, Node.js, ffmpeg, disk and RAM, and the TripoSG weights, and says how to fix what is missing.
Blender (with MPFB) is needed for the rig and bake steps; it is always run headless.

## Checks

```bash
uv run ruff check .
uv run pytest -q
```

Some tests need more than the default install:

- `tests/test_tsg.py`: the surface-extraction tests need CUDA and are skipped without it.
- `tests/test_prep_e2e.py`: skipped until the prep models are downloaded (run `photo2avatar prep` once).
- `tests/test_triposg.py`, `tests/test_cli.py`, `tests/test_orient.py`: skipped if `torch` or `trimesh` is not installed.

Run the checks before you open a PR. Do not run GPU or Blender jobs in tests that are meant for CI.

## Where things live

- `photo2avatar/prep/`: face detection, matting, geometry, crop of the input photo.
- `photo2avatar/backends/`: shape generation. `triposg.py` is the default; `hf_space.py` runs remote Spaces
  (`--where hf`); `tsg/` is photo2avatar's own implementation of the TripoSG networks, sampler and surface extraction.
- `photo2avatar/post/`: mesh clean-up, alignment and texture.
- `photo2avatar/rig/`: face rig and skeleton fitting.
- `photo2avatar/blender/`: scripts that run inside Blender (headless), not imported by the CLI process.
- `photo2avatar/player/`: our web player (`player.js`) and its lip sync (`lips.js`, tested in Node by `tests/test_player.py`).
- `photo2avatar/viewer/`: the page around it (`photo2avatar view`).
- `plugin/`: the Claude Code plugin (skill and MCP server).
- `tests/`, `examples/` (synthetic inputs only), `docs/`, `scripts/`.

## Guidelines

- **No personal photos.** Keep photos of real people and their outputs out of the repo. `examples/inputs` are
  synthetic characters. `out/` and `inputs/` are git-ignored; keep it that way.
- **No model weights.** Weights and checkpoints are never committed; they are downloaded on first run.
- **Licenses.** A new dependency, model or asset must have a license compatible with MIT and must be added to
  the license table in the README.
- **TripoSG.** The original TripoSG inference code is under Tencent licenses that do not apply everywhere.
  Do not copy it, and do not use it as a source for `backends/tsg`. Comparing inputs and outputs of the
  original as a black box is fine; reading or porting its source is not.
- **Commits.** Short, English, imperative ("Fix mask holes near hair").
- **Pull requests.** Keep them small. If the output changes, include a before/after image (synthetic input).

## Reporting bugs

Open an issue with the bug report form and attach:

- the output of `uv run photo2avatar doctor --json`,
- the build log (the full command output),
- the command you ran.

Never attach a photo of a person without their consent. If you cannot share the photo, describe it
(pose, crop, lighting) or reproduce with one of the synthetic examples.
