"""Command line: `photo2avatar build | view | doctor`."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .backends import BACKENDS, DEFAULT_BACKEND


def _not_yet(what: str) -> int:
    print(f"photo2avatar {what}: not implemented yet in {__version__}. "
          "Run `photo2avatar doctor` to prepare your machine meanwhile.", file=sys.stderr)
    return 2


CAUGHT = (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired)


def default_out(image: str) -> Path:
    return Path("out") / Path(image).stem


def cmd_prep(args: argparse.Namespace) -> int:
    from PIL import UnidentifiedImageError

    from .prep import PrepError, prepare

    out = Path(args.out) if args.out else default_out(args.image) / "prep"
    try:
        r = prepare(args.image, out, out_size=args.size)
    except UnidentifiedImageError:
        print(f"photo2avatar prep: {args.image} is not an image file", file=sys.stderr)
        return 1
    except (PrepError, OSError) as e:
        print(f"photo2avatar prep: {e}", file=sys.stderr)
        return 1
    print(f"{out}/person.png  (roll {r.roll_deg:+.1f}°, yaw {r.yaw_deg:+.0f}°, pitch {r.pitch_deg:+.0f}°, "
          f"face {r.face_px:.0f} px, objects removed {100 * r.removed_fraction:.0f}%)")
    for w in r.warnings:
        print(f"  warning: {w}", file=sys.stderr)
    print(f"preview: {out}/preview.jpg")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    import importlib.util

    from PIL import UnidentifiedImageError

    from .backends import BACKENDS
    from .prep import PrepError, prepare

    local = args.where == "local"
    if local and args.backend != "triposg":
        print(f"photo2avatar build: {args.backend} runs only on Hugging Face here: add `--where hf`",
              file=sys.stderr)
        return 1
    if local and importlib.util.find_spec("torch") is None:
        print("photo2avatar build: the TripoSG backend needs extra packages: "
              "uv sync --extra triposg", file=sys.stderr)
        return 1
    if not local and importlib.util.find_spec("gradio_client") is None:
        print("photo2avatar build: `--where hf` needs gradio_client: uv sync --extra hf",
              file=sys.stderr)
        return 1
    out = Path(args.out) if args.out else default_out(args.image)
    print(f"[1/6] preparing {args.image}")
    try:
        r = prepare(args.image, out / "prep", light=args.light, face_photo=args.face)
    except UnidentifiedImageError:
        print(f"photo2avatar build: {args.image} is not an image file", file=sys.stderr)
        return 1
    except (PrepError, OSError) as e:
        print(f"photo2avatar build: {e}", file=sys.stderr)
        return 1
    for w in r.warnings:
        print(f"  warning: {w}", file=sys.stderr)
    from .prep import head

    (out / "prep" / "head.npz").unlink(missing_ok=True)       # of an earlier build
    if args.head == "gnm" or (args.head == "auto" and head.installed()):
        print("  fitting a head to the face with GNM (~2 min on the CPU)")
        try:
            print(f"  head within {100 * head.fit_head(out / 'prep'):.1f}% of the face's width of the photo")
        except (head.HeadError, *CAUGHT) as e:
            if args.head == "gnm":
                print(f"photo2avatar build: {e}", file=sys.stderr)
                return 1
            print(f"  warning: {e}; the face gets the template's relief instead", file=sys.stderr)
    elif args.head == "auto":
        print("  tip: `photo2avatar setup-head` once, and faces get their own relief instead of a typical one")
    from .backends import triposg

    spec = BACKENDS[args.backend]
    print(f"[2/6] generating the shape with {spec.title} ({'this GPU' if local else 'Hugging Face Space'}, "
          f"seed {args.seed})\n  note: {spec.license_note or spec.license}")
    if local:
        try:
            g = triposg.generate(out / "prep" / "person.png", out / "triposg", seed=args.seed, steps=args.steps)
            triposg.unload()
        except CAUGHT as e:
            print(f"photo2avatar build: {e}", file=sys.stderr)
            return 1
        print(f"  {g.faces:,} faces in {g.seconds:.0f} s ({g.field_queries / 1e6:.1f} M field queries, "
              f"peak VRAM {g.peak_vram_gb:.1f} GB)")
    else:
        from .backends import hf_space

        print("  the prepared photo is uploaded to the model's public demo Space")
        cond = out / args.backend / "condition.png"
        cond.parent.mkdir(parents=True, exist_ok=True)
        try:
            triposg.condition_image(out / "prep" / "person.png").save(cond)
            g = hf_space.generate(cond, out / args.backend, args.backend, seed=args.seed)
        except Exception as e:  # noqa: BLE001 - quota, queue and Space errors all end the build the same way
            print(f"photo2avatar build: {hf_space.SPACES[args.backend]}: {e}", file=sys.stderr)
            return 1
        print(f"  {g.faces:,} faces in {g.seconds:.0f} s (orientation found, face score {g.orientation_score})")
    print("[3/6] clean-up, metric scale, UVs and texture from the photo")
    from .blender import BlenderError, render_views
    from .post import postprocess

    try:
        info = postprocess(g.mesh, out / "prep", out / "statue", faces=args.faces, tex=args.texture, render=False,
                           pose=args.pose)
    except (BlenderError, *CAUGHT) as e:
        print(f"photo2avatar build: {e}", file=sys.stderr)
        return 1
    for w in info["warnings"]:
        print(f"  warning: {w}", file=sys.stderr)
    print(f"  {info['faces']:,} faces, {info['height_m']:.2f} m tall, texture {info['texture']}², "
          f"face features moved {info['face_shift_px']['median'] if info['face_shift_px'] else 0} px onto the photo")
    print("[4/6] face rig and skeleton (template fitted to the face, hair and clothes from the statue)")
    from .export import compress
    from .rig import build_rig

    try:
        rig = build_rig(out / "statue", out / "prep", out / "avatar", tex=args.texture)
    except (BlenderError, *CAUGHT) as e:
        print(f"photo2avatar build: {e}", file=sys.stderr)
        return 1
    fit = rig["fit"]
    print(f"  landmarks {fit['landmark_mm']} mm from the statue's, face surface within "
          f"{fit['face_surface_mm']['p95']} mm (95%), eyes: {rig['eye_texture']}")
    if rig.get("body") == "standing":
        print("  full body in the photo's pose: face, head and trunk move (--pose free also moves arms and legs)")
    if rig.get("body") == "full":
        print(f"  full body: {len(rig.get('joints', {}))} joints from the photo, arms and legs re-posed to the A-pose")
    print("[5/6] compressing (meshopt + WebP)")
    final = out / "avatar.glb"
    try:
        if not compress(out / "avatar" / "avatar.glb", final):
            print("  Node.js not found: wrote the uncompressed GLB", file=sys.stderr)
    except (RuntimeError, OSError) as e:
        print(f"  compression failed, wrote the uncompressed GLB: {e}", file=sys.stderr)
        import shutil

        shutil.copy(out / "avatar" / "avatar.glb", final)
    print(f"  {final.stat().st_size / 1e6:.1f} MB")
    print("[6/6] rendering previews")
    for mesh, png, tex in ((g.mesh, Path(g.mesh).parent / "views.png", False),
                           (out / "statue" / "statue.glb", out / "statue" / "views.png", True),
                           (out / "avatar" / "avatar.glb", out / "avatar" / "views.png", True)):
        try:
            render_views(mesh, png, textured=tex)
        except BlenderError as e:
            print(f"  preview skipped: {e}", file=sys.stderr)
    from .likeness import FAR, check

    try:
        off = check(out)
    except (BlenderError, *CAUGHT) as e:
        print(f"  likeness not checked: {e}", file=sys.stderr)
    else:
        if off is None:
            print("  warning: no face was found on the finished avatar; look at the preview", file=sys.stderr)
        elif off > FAR:
            print(f"  warning: another face than the photo's ({off:.1%} of the eye distance, not below {FAR:.0%}); "
                  "try another --seed or a sharper photo from the front", file=sys.stderr)
        else:
            print(f"  likeness: features within {off:.1%} of the eye distance of the photo's")
    print(f"avatar:  {final}\npreview: {out / 'avatar' / 'views.png'}")
    return 0


def cmd_setup_head(args: argparse.Namespace) -> int:
    from .prep import head

    if head.installed():
        print(f"already set up: {head.env_dir()}")
        return 0
    try:
        head.install()
    except (head.HeadError, OSError) as e:
        print(f"photo2avatar setup-head: {e}", file=sys.stderr)
        return 1
    print(f"set up in {head.env_dir()}; the models (2 GB) come with the first build")
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    import time

    from .view import serve, url_of

    try:
        httpd = serve(args.folder, args.port, args.listen, open_browser=not args.no_browser)
    except (FileNotFoundError, OSError) as e:
        print(f"photo2avatar view: {e}", file=sys.stderr)
        return 1
    print(f"viewer: {url_of(httpd)}   (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        httpd.shutdown()
    return 0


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
    b.add_argument("--where", choices=["local", "hf"], default="local",
                   help="where the shape is generated: this GPU or the model's Hugging Face Space (default: local;"
                        " for Colab see notebooks/colab.ipynb)")
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--steps", type=int, default=50, help="diffusion steps (default: 50)")
    b.add_argument("--faces", type=int, default=60000, help="triangles in the final mesh (default: 60000)")
    b.add_argument("--texture", type=int, default=2048, help="texture size in pixels (default: 2048)")
    b.add_argument("--face", metavar="PHOTO",
                   help="a closer or better lit photo of the same person: the face is taken from it")
    b.add_argument("--light", type=float, default=1.0,
                   help="make the colours this much brighter, for a photo taken in the shade (e.g. 2; default: 1)")
    b.add_argument("--pose", choices=["auto", "keep", "free"], default="auto",
                   help="full bodies: keep the photo's pose (head and face move), or free the arms and legs for "
                        "motions such as a wave; auto (default) keeps the pose when an arm or a leg touches something")
    b.add_argument("--head", choices=["auto", "gnm", "template"], default="auto",
                   help="where the face's depth comes from: a head fitted to the photo with GNM (see setup-head) or "
                        "the template; auto (default) uses GNM when it is set up")
    b.set_defaults(func=cmd_build)

    sh = sub.add_parser("setup-head", help="set up GNM, which fits a head to the photo (optional, ~5 GB of disk)")
    sh.set_defaults(func=cmd_setup_head)

    pr = sub.add_parser("prep", help="photo -> cut-out, eye-levelled square crop + face landmarks")
    pr.add_argument("image", help="input photo")
    pr.add_argument("-o", "--out", help="output folder (default: out/<image name>/prep)")
    pr.add_argument("--size", type=int, default=1024, help="output size in pixels (default: 1024)")
    pr.set_defaults(func=cmd_prep)

    v = sub.add_parser("view", help="open the local web viewer for a built avatar")
    v.add_argument("folder", help="a build output folder, e.g. out/selfie")
    v.add_argument("--port", type=int, default=8765)
    v.add_argument("--listen", default="127.0.0.1", metavar="ADDRESS", help="0.0.0.0 inside a container")
    v.add_argument("--no-browser", action="store_true", help="only print the address")
    v.set_defaults(func=cmd_view)

    d = sub.add_parser("doctor", help="check GPU, CUDA, Blender, disk and other requirements")
    d.add_argument("--json", action="store_true", help="machine-readable output")
    d.set_defaults(func=cmd_doctor)
    return p


def main(argv: list[str] | None = None) -> int:
    if argv is None:                      # the real command line, not a test
        from ._quiet import filter_stderr

        filter_stderr()
        if hasattr(sys.stdout, "reconfigure"):       # a log keeps every step, whatever ends the run
            sys.stdout.reconfigure(line_buffering=True)
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
