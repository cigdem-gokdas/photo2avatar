"""Rebuild the steps after the image-to-3D shape for existing build folders (clean-up, texture, rig,
compression, previews), e.g. after changing the post or rig code:

    uv run python scripts/rebuild.py out/elif out/selin [--from rig] [--no-views]

--from rig keeps the statue and redoes only the rig, compression and previews.
"""

import argparse
import sys
from pathlib import Path

from photo2avatar import blender
from photo2avatar.export import compress
from photo2avatar.post import postprocess
from photo2avatar.rig import build_rig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--from", dest="start", choices=["post", "rig"], default="post")
    ap.add_argument("--pose", choices=["auto", "keep", "free"], default="auto")
    ap.add_argument("--no-views", action="store_true")
    a = ap.parse_args(argv)
    for out in a.folders:
        if a.start == "post":
            raw = sorted((out / "triposg").glob("*.glb")) or sorted(out.glob("*/raw.glb"))
            if not raw:
                print(f"{out}: no raw mesh", file=sys.stderr)
                return 1
            postprocess(raw[0], out / "prep", out / "statue", render=False, pose=a.pose)
        build_rig(out / "statue", out / "prep", out / "avatar")
        compress(out / "avatar" / "avatar.glb", out / "avatar.glb")
        if not a.no_views:
            blender.render_views(out / "avatar" / "avatar.glb", out / "avatar" / "views.png", textured=True)
        print("rebuilt", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
