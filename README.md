# photo2avatar

**One photo in. A 3D avatar that talks, blinks and moves out.**

[![CI](https://github.com/cigdem-gokdas/photo2avatar/actions/workflows/ci.yml/badge.svg)](https://github.com/cigdem-gokdas/photo2avatar/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cigdem-gokdas/photo2avatar/blob/main/notebooks/colab.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[Türkçe](README.tr.md)

![Three avatars talking](examples/talking.gif)

## Why

Open image-to-3D models turn a photo into a good-looking *statue*. It has no bones, no expressions and no voice.
photo2avatar gives that statue a life, on your own computer, and hands you one ordinary `.glb` file.

![From the photo to the cut-out, the shape and the talking avatar](examples/pipeline.jpg)

| You get | |
|---|---|
| **A face that speaks** | 52 ARKit shapes, 15 mouth shapes, lip sync in English and Turkish |
| **A body that moves** | our own skeleton with fingers and eyes; ten motions for full bodies, three for busts |
| **Real parts** | hair, glasses, eyes, teeth and tongue are objects of their own |
| **A file for anywhere** | three.js, Blender, game engines, or the small web player that comes with it |

## Try it

| | You need | Your photo | Start |
|---|---|---|---|
| **Colab** | a browser | goes to your Colab runtime | [open the notebook](https://colab.research.google.com/github/cigdem-gokdas/photo2avatar/blob/main/notebooks/colab.ipynb) |
| **Your computer** | Linux or WSL2, NVIDIA card with 8 GB | stays with you | the commands below |
| **Claude Code** | the same computer | stays with you | "make a talking avatar from me.jpg" |
| **Hugging Face** (experimental) | no big GPU | the cut-out goes to a public Space | [`--where hf`](docs/guide.md#no-big-gpu) |

```bash
git clone https://github.com/cigdem-gokdas/photo2avatar && cd photo2avatar
uv sync --extra triposg
uv run photo2avatar doctor           # says what is missing and how to fix it
uv run photo2avatar build me.jpg     # -> out/me/avatar.glb
uv run photo2avatar view out/me      # type a sentence and watch it talk
```

In Claude Code: `/plugin marketplace add cigdem-gokdas/photo2avatar`, then `/plugin install photo2avatar@photo2avatar`.

**The photo decides most of it:** one person, sharp, facing the camera, in even light, without dark glasses.
[More on photos and options](docs/guide.md)

## Does it look like the person?

![Photo and avatar side by side](examples/before_after.jpg)

Every build measures it: face landmarks of the photo against those of the finished avatar. If they are too far
apart, it warns you.

![Difference between photo and avatar: Ayla 1.1 %, Deniz 1.8 %, Kerem 3.2 %; two different people 5.9 %; warning from 5 %](examples/likeness.svg)

| Measured on an RTX 4060 (8 GB) | |
|---|---|
| Build time | about 3 minutes, 6 with the [optional head model](docs/guide.md#a-better-likeness-from-the-side) |
| Peak GPU memory | 3.4 GB |
| Avatar file | about 2 MB |

## Whole bodies too

![Full-body photos and their avatars: standing, hand up, shrug, namaste](examples/full_body.jpg)

Arms folded or a hand on the hip? The avatar keeps the pose of the photo, and only the face, head and trunk move.

*Everyone on this page is synthetic. No real person's photo is in this repository.*

## What it cannot do yet

- One photo shows one side: the profile and the back are a likely guess.
- Strong side light and shade partly stay in the colours.
- Skirts and long hair move with the body, not on their own.
- Behind dark sunglasses the eyes are invented.

## Read on

| | |
|---|---|
| [Guide](docs/guide.md) | photos, options, full bodies, no big GPU, Claude Code |
| [Player](docs/player.md) | the avatar on your own web page, lip sync, motions |
| [How it works](docs/how-it-works.md) | every step from the photo to the rig |
| [Contributing](CONTRIBUTING.md) | setup, tests, ideas |

## License

photo2avatar is [MIT](LICENSE). The models are downloaded on first use and keep their own licenses:

| Shape model | Runs | Weights |
|---|---|---|
| **TripoSG** (default) | on your card, 8 GB, with [our own MIT code](docs/how-it-works.md#triposg-without-its-restricted-code) | MIT |
| TRELLIS | `--where hf` | MIT |
| TRELLIS.2 | `--where hf`, untested | MIT |
| Hunyuan3D-2.1 | `--where hf` | Tencent Community: **not licensed in the EU, the UK or South Korea** |

Also used: GNM and MediaPipe (Apache-2.0), BiRefNet, glTF-Transform and three.js (MIT), MakeHuman / MPFB assets (CC0).
[Details](docs/how-it-works.md#models-and-assets)
