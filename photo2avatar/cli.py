"""Command line: `photo2avatar build | view | doctor`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .backends import BACKENDS, DEFAULT_BACKEND


def _not_yet(what: str) -> int:
    print(f"photo2avatar {what}: not implemented yet in {__version__}. "
          "Run `photo2avatar doctor` to prepare your machine meanwhile.", file=sys.stderr)
    return 2


def default_out(image: str) -> Path:
    return Path("out") / Path(image).stem


def cmd_prep(args: argparse.Namespace) -> int:
    from .prep import PrepError, prepare

    out = Path(args.out) if args.out else default_out(args.image) / "prep"
    try:
        r = prepare(args.image, out, out_size=args.size)
    except (PrepError, FileNotFoundError) as e:
        print(f"photo2avatar prep: {e}", file=sys.stderr)
        return 1
    print(f"{out}/person.png  (roll {r.roll_deg:+.1f}°, yaw {r.yaw_deg:+.0f}°, pitch {r.pitch_deg:+.0f}°, "
          f"face {r.face_px:.0f} px, objects removed {100 * r.removed_fraction:.0f}%)")
    for w in r.warnings:
        print(f"  warning: {w}", file=sys.stderr)
    print(f"preview: {out}/preview.jpg")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    return _not_yet("build")


def cmd_view(args: argparse.Namespace) -> int:
    return _not_yet("view")


def cmd_doctor(args: argparse.Namespace) -> int:
    from .doctor import FAIL, render, run_checks

    checks = run_checks()
    if args.json:
        print(json.dumps([asdict(c) for c in checks], indent=2))
    else:
        color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
        print(render(checks, color=color))
    return 1 if any(c.status == FAIL for c in checks) else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="photo2avatar", description="One photo in, a rigged, talking 3D avatar out.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", metavar="COMMAND", required=True)

    b = sub.add_parser("build", help="photo -> avatar.glb")
    b.add_argument("image", help="input photo (one person, face visible)")
    b.add_argument("-o", "--out", help="output folder (default: out/<image name>)")
    b.add_argument("--backend", choices=sorted(BACKENDS), default=DEFAULT_BACKEND,
                   help=f"3D generation backend (default: {DEFAULT_BACKEND})")
    b.add_argument("--where", choices=["local", "hf", "colab"], default="local",
                   help="where the backend runs (default: local)")
    b.set_defaults(func=cmd_build)

    pr = sub.add_parser("prep", help="photo -> cut-out, eye-levelled square crop + face landmarks")
    pr.add_argument("image", help="input photo")
    pr.add_argument("-o", "--out", help="output folder (default: out/<image name>/prep)")
    pr.add_argument("--size", type=int, default=1024, help="output size in pixels (default: 1024)")
    pr.set_defaults(func=cmd_prep)

    v = sub.add_parser("view", help="open the local web viewer for a built avatar")
    v.add_argument("folder", help="a build output folder, e.g. out/selfie")
    v.add_argument("--port", type=int, default=8765)
    v.set_defaults(func=cmd_view)

    d = sub.add_parser("doctor", help="check GPU, CUDA, Blender, disk and other requirements")
    d.add_argument("--json", action="store_true", help="machine-readable output")
    d.set_defaults(func=cmd_doctor)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
