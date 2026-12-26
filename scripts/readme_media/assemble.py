"""Builds the README images from the frames written by make_media.mjs (see the usage note there).

    ../../.venv/bin/python -I assemble.py /tmp/readme_frames
Writes examples/talking.gif, examples/avatar/NAME.jpg, examples/avatar/NAME_talking.jpg and
examples/before_after.jpg and examples/pipeline.jpg (inputs come from examples/inputs, the cut-out and bust views from
out/NAME).
"""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
NAMES = ["ayla", "deniz", "kerem"]
# Head-and-shoulders square (x, y, size) in each 768x1024 input photo.
PHOTO_CROP = {"ayla": (100, 60, 560), "deniz": (130, 40, 560), "kerem": (80, 60, 560)}
GIF_SIZE, PANEL, GAP = 220, 260, 6


def best_frame(openness: list[list[float]], used: set[int]) -> int:
    """Frame with the mouth open widest, eyes open, away from the start and end of the clip."""
    ok = [i for i in range(10, len(openness) - 10) if openness[i][1] < 0.25 and i not in used]
    return max(ok, key=lambda i: openness[i][0])


def pipeline(talking: Image.Image) -> None:
    """Photo, cut-out, shape and talking avatar in one row."""
    shape = Image.open(ROOT / "examples/triposg/ayla.jpg").convert("RGB").crop((256, 0, 512, 256))
    cut = Image.open(ROOT / "out/ayla/prep/person.png").convert("RGBA")
    white = Image.new("RGBA", cut.size, "white")
    steps = [Image.open(ROOT / "examples/inputs/ayla.jpg").convert("RGB").crop((0, 128, 768, 896)),
             Image.alpha_composite(white, cut).convert("RGB"), shape, talking]
    row = Image.new("RGB", (4 * PANEL + 3 * 40, PANEL), "white")
    draw = ImageDraw.Draw(row)
    for k, im in enumerate(steps):
        x = k * (PANEL + 40)
        row.paste(im.resize((PANEL, PANEL), Image.LANCZOS), (x, 0))
        if k:
            y = PANEL // 2
            draw.line([(x - 24, y - 9), (x - 15, y), (x - 24, y + 9)], fill="#898781", width=3, joint="curve")
    row.save(ROOT / "examples/pipeline.jpg", quality=90)


def main(frames: Path) -> None:
    openness = json.loads((frames / "openness.json").read_text())
    n_frames = len(openness[NAMES[0]])
    used: set[int] = set()
    for name in NAMES:
        views = Image.open(ROOT / "out" / name / "avatar" / "views.png").convert("RGB")
        views.resize((1024, 256), Image.LANCZOS).save(ROOT / "examples/avatar" / f"{name}.jpg", quality=88)
        f = best_frame(openness[name], used)
        used.add(f)
        print(f"{name}: talking screenshot from frame {f} (jaw {openness[name][f][0]})")
        shot = Image.open(frames / f"{name}_{f:03d}.png").convert("RGB")
        shot.save(ROOT / "examples/avatar" / f"{name}_talking.jpg", quality=90)
        if name == "ayla":
            pipeline(shot)

    # GIF: three avatars side by side, one shared palette (white background stays clean).
    strips = []
    for i in range(n_frames):
        strip = Image.new("RGB", (GIF_SIZE * 3, GIF_SIZE), "white")
        for k, name in enumerate(NAMES):
            im = Image.open(frames / f"{name}_{i:03d}.png").convert("RGB")
            strip.paste(im.resize((GIF_SIZE, GIF_SIZE), Image.LANCZOS), (k * GIF_SIZE, 0))
        strips.append(strip)
    sheet = Image.new("RGB", (GIF_SIZE * 3, GIF_SIZE * 8))
    for j, s in enumerate(strips[:: max(1, n_frames // 8)][:8]):
        sheet.paste(s, (0, j * GIF_SIZE))
    pal = sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    gif = [s.quantize(palette=pal, dither=Image.Dither.FLOYDSTEINBERG) for s in strips]
    out = ROOT / "examples/talking.gif"
    gif[0].save(out, save_all=True, append_images=gif[1:], duration=80, loop=0, optimize=True, disposal=1)
    print(f"{out.name}: {len(gif)} frames, {out.stat().st_size / 1e6:.2f} MB")

    # before/after: input photo (head and shoulders) next to the avatar in the player, before it speaks.
    width = 6 * PANEL + 11 * GAP
    ba = Image.new("RGB", (width, PANEL), "white")
    x = 0
    for name in NAMES:
        px, py, s = PHOTO_CROP[name]
        photo = Image.open(ROOT / "examples/inputs" / f"{name}.jpg").convert("RGB").crop((px, py, px + s, py + s))
        front = Image.open(frames / f"{name}_000.png").convert("RGB")
        for im in (photo, front):
            ba.paste(im.resize((PANEL, PANEL), Image.LANCZOS), (x, 0))
            x += PANEL + GAP
    ba.save(ROOT / "examples/before_after.jpg", quality=90)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/readme_frames"))
