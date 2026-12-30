<picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="art/hero-mobile-dark.svg">
    <source media="(max-width: 600px)" srcset="art/hero-mobile-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="art/hero-dark.svg">
    <img src="art/hero-light.svg" width="860" alt="photo2avatar. One photo in, a 3D avatar that talks, blinks and moves out. Runs on your own computer. A face made of dots leans out of its photo and speaks.">
</picture>

# photo2avatar

[Türkçe](README.tr.md)

Open image-to-3D models turn a photo into a good-looking statue: no bones, no expressions, no voice. photo2avatar brings that statue to life on your own computer and gives you one ordinary `.glb` file.

![Three synthetic avatars blinking and talking](examples/talking.gif)

<img src="examples/pipeline.jpg" width="860" alt="Four steps for the same person: the photo, the person cut out, the grey 3D statue, and the finished avatar with its mouth open">

| You get | |
|---|---|
| **A face that speaks** | 52 ARKit shapes, 15 mouth shapes, lip sync in English and Turkish |
| **A body that moves** | our own skeleton with fingers and eyes; ten motions for full bodies, three for busts |
| **Real parts** | hair, glasses, eyes, teeth and tongue are objects of their own |
| **A file for anywhere** | three.js, Blender, game engines, or the small web player that comes with it |

<img src="examples/full_body_wide.jpg" width="860" alt="Two full-body photos and their avatars standing, waving, shrugging and greeting">

<img src="examples/viewer.jpg" width="860" alt="The viewer page: photo, statue and the waving avatar side by side, with a text box, language, mood and motion">

*Everyone on this page is synthetic. No real person's photo is in this repository.*

## Try it

| | You need | Your photo | Start |
|---|---|---|---|
| **Colab** | a browser | goes to your Colab runtime | [open the notebook](https://colab.research.google.com/github/cigdem-gokdas/photo2avatar/blob/main/notebooks/colab.ipynb) |
| **Your computer** | Linux or WSL2, NVIDIA card with 8 GB, [uv](https://docs.astral.sh/uv/) | stays with you | the commands below |
| **Claude Code** | the same computer | stays with you | "make a talking avatar from me.jpg" |
| **Hugging Face** (experimental) | no big GPU | the cut-out goes to a public Space | [`--where hf`](docs/guide.md#no-big-gpu) |

```bash
git clone https://github.com/cigdem-gokdas/photo2avatar && cd photo2avatar
uv sync --extra triposg
uv run photo2avatar doctor           # says what is missing and how to fix it
uv run photo2avatar build me.jpg     # -> out/me/avatar.glb
uv run photo2avatar view out/me      # type a sentence and watch it talk
```

The first build downloads a few GB of model weights. In Claude Code:

```text
/plugin marketplace add cigdem-gokdas/photo2avatar
/plugin install photo2avatar@photo2avatar
```

**The photo decides most of it:** one person, sharp, facing the camera, in even light, without dark glasses. [More on photos and options](docs/guide.md)

## Does it look like the person?

<img src="examples/before_after.jpg" width="860" alt="Three photos, each next to its avatar">

<picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="art/likeness-mobile-dark.svg">
    <source media="(max-width: 600px)" srcset="art/likeness-mobile-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="art/likeness-dark.svg">
    <img src="art/likeness-light.svg" width="860" alt="Difference between photo and avatar: Ayla 1.1 %, Deniz 1.8 %, Kerem 3.2 %. Two different people: 5.9 %. A build warns from 5 %.">
</picture>

Every build measures this and warns you when the face is too far off.

| Measured on an RTX 4060 (8 GB) | |
|---|---|
| Build time | about 3 minutes, 6 with the [optional head model](docs/guide.md#a-better-likeness-from-the-side) |
| Peak GPU memory | 3.4 GB |
| Avatar file | about 2 MB |

## How it works

<picture>
    <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="art/flow-mobile-dark.svg">
    <source media="(max-width: 600px)" srcset="art/flow-mobile-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="art/flow-dark.svg">
    <img src="art/flow-light.svg" width="860" alt="From the photo to the file: photo, cut-out with BiRefNet, statue with TripoSG, texture and face shapes in Blender, skeleton with motions, avatar.glb of about 2 MB">
</picture>

[Every step from the photo to the rig](docs/how-it-works.md)

## Tech stack

| Part | Technology | What it does here |
|---|---|---|
| Cut-out | BiRefNet, ONNX Runtime | separates the person from the background |
| Shape | TripoSG weights, PyTorch, our own MIT network code | the statue, unseen side included |
| Face | MediaPipe, optional GNM | landmarks, likeness check, relief of the head |
| Rig and texture | Blender with MPFB | skeleton, face shapes, photo as texture |
| File | glTF-Transform | a small GLB |
| Player | three.js | speech, blinks, gaze and motions in the browser |
| Claude | skill and MCP server | checks the machine, builds, previews |

## What it cannot do yet

- One photo shows one side: the profile and the back are a likely guess.
- Strong side light and shade partly stay in the colours.
- Skirts and long hair move with the body, not on their own.
- Behind dark sunglasses the eyes are invented.

## Read on

[Guide](docs/guide.md) for photos and options, [Player](docs/player.md) for your own web page, [Contributing](CONTRIBUTING.md) for setup and tests, [Changelog](CHANGELOG.md).

**Want to help?** [CONTRIBUTING.md](CONTRIBUTING.md) lists what nobody has tried yet, and what is missing.

## License

photo2avatar is [MIT](LICENSE). The models are downloaded on first use and keep their own licenses:

| Shape model | Runs | Weights |
|---|---|---|
| **TripoSG** (default) | on your card, 8 GB | MIT |
| TRELLIS, TRELLIS.2 (untested) | `--where hf` | MIT |
| Hunyuan3D-2.1 | `--where hf` | Tencent Community: **not licensed in the EU, the UK or South Korea** |

Also used: GNM and MediaPipe (Apache-2.0), BiRefNet, glTF-Transform and three.js (MIT), MakeHuman / MPFB assets (CC0). [Details](docs/how-it-works.md#models-and-assets)
