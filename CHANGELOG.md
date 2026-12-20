# Changelog

## 0.1.0 (unreleased)

First usable version.

- `photo2avatar build photo.jpg`: photo preparation (cut-out, objects masked, eye-levelled crop, face
  landmarks), shape generation with TripoSG (own MIT implementation of the networks, sampler and surface
  extraction; MIT weights), Blender clean-up with metric scale, UVs and the photo as texture, face template
  fitted to the shape (52 ARKit + 15 Oculus visemes, eyes, teeth, tongue, lashes), Mixamo skeleton with eye
  bones, GLB compressed to ~3 MB. Loads in TalkingHead, lip-syncs and blinks.
- `--where hf`: shape from the TripoSG, TRELLIS or Hunyuan3D-2.1 Hugging Face Space, oriented automatically
  (experimental).
- `photo2avatar view`: local page with the photo, the statue and the avatar talking in English or Turkish.
- `photo2avatar doctor`: checks GPU, CUDA, Blender + MPFB, Node.js, disk and RAM and says how to fix gaps.
- Colab notebook and setup script for a free T4.
- Claude Code plugin: skill plus MCP server (`check_setup`, `install`, `build_avatar`, `preview_avatar`).
