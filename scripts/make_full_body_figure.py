"""Build examples/full_body.jpg: each input photo, then its avatar in TalkingHead's rest pose and three gestures.

Run the full-body check first for each name (it writes NAME_rest.png, NAME_handup.png, ... next to the shot):
    cd scripts/talkinghead_check
    node run.mjs ../../out/NAME/avatar.glb SHOTS/NAME.png --full --hips <hips_y> --body F|M
then:
    uv run python scripts/make_full_body_figure.py SHOTS examples/full_body.jpg elif mert deren selin
(set PREFIX=fc_ if the shots were named fc_NAME.png)
"""

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

POSES = ("rest", "handup", "shrug", "namaste")
CELL_H = 240


def person_box(img: Image.Image, pad: int = 8) -> tuple[int, int, int, int]:
    """Bounding box of everything that is not the (near-white) page background."""
    a = np.asarray(img.convert("RGB"), np.int16)
    fg = np.abs(a - a[2, 2]).sum(-1) > 24
    ys, xs = np.nonzero(fg)
    return (max(xs.min() - pad, 0), max(ys.min() - pad, 0),
            min(xs.max() + pad, img.width), min(ys.max() + pad, img.height))


def main(shots: str, out: str, *names: str) -> None:
    shots = Path(shots)
    rows = []
    for n in names:
        frames = [Image.open(shots / f"{os.environ.get('PREFIX', '')}{n}_{p}.png").convert("RGB") for p in POSES]
        boxes = np.array([person_box(f) for f in frames])
        x0, y0 = boxes[:, 0].min(), boxes[:, 1].min()          # one box for all poses: same scale per row
        x1, y1 = boxes[:, 2].max(), boxes[:, 3].max()
        cells = [f.crop((x0, y0, x1, y1)) for f in frames]
        photo = Image.open(Path("examples/inputs") / f"{n}.jpg").convert("RGB")
        cells.insert(0, photo)
        cells = [c.resize((round(c.width * CELL_H / c.height), CELL_H), Image.LANCZOS) for c in cells]
        row = Image.new("RGB", (sum(c.width for c in cells) + 12 * (len(cells) - 1), CELL_H), "white")
        x = 0
        for c in cells:
            row.paste(c, (x, 0))
            x += c.width + 12
        rows.append(row)
    W = max(r.width for r in rows)
    fig = Image.new("RGB", (W, sum(r.height for r in rows) + 8 * (len(rows) - 1)), "white")
    y = 0
    for r in rows:
        fig.paste(r, (0, y))
        y += r.height + 8
    fig.save(out, quality=88)
    print("WROTE", out, fig.size)


if __name__ == "__main__":
    main(*sys.argv[1:])
