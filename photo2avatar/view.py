"""`photo2avatar view out/<name>`: a local page with the photo, the statue and the talking avatar."""

from __future__ import annotations

import json
import mimetypes
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VIEWER = Path(__file__).resolve().parent / "viewer"
PLAYER = Path(__file__).resolve().parent / "player"
PAGE_FILES = {"/viewer.js": VIEWER / "viewer.js", "/viewer.css": VIEWER / "viewer.css",
              "/player/player.js": PLAYER / "player.js", "/player/lips.js": PLAYER / "lips.js"}
# the only files of an output folder the page may ask for
FILES = {
    "photo.png": "prep/person.png",
    "statue.glb": "statue/statue.glb",
    "avatar.glb": "avatar.glb",
}
mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("text/javascript", ".js")


def page_info(out: Path) -> dict:
    """What the page shows: file URLs that exist, and a few facts from the build."""
    facts = []
    for f, fmt in (("statue/post.json", "{height_m:.2f} m tall statue, {faces:,} faces"),
                   ("avatar/rig.json", "face fit {fit[face_surface_mm][p95]} mm (95%), eyes {eye_texture}")):
        p = out / f
        if p.exists():
            try:
                facts.append(fmt.format(**json.loads(p.read_text())))
            except (KeyError, ValueError, TypeError):
                pass
    avatar = out / FILES["avatar.glb"]
    if avatar.exists():
        facts.append(f"avatar.glb {avatar.stat().st_size / 1e6:.1f} MB")
    return {
        "name": out.name, "folder": str(out.resolve()), "facts": facts,
        "photo": "files/photo.png" if (out / FILES["photo.png"]).exists() else None,
        "statue": "files/statue.glb" if (out / FILES["statue.glb"]).exists() else None,
        "avatar": "files/avatar.glb" if avatar.exists() else None,
    }


def make_handler(out: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):          # quiet
            pass

        def send(self, data: bytes, ctype: str):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            # only our own address: a page elsewhere that rebinds its name to 127.0.0.1 gets nothing
            port = self.server.server_address[1]
            if self.headers.get("Host", "") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return self.send_error(HTTPStatus.FORBIDDEN)
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                return self.send((VIEWER / "index.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/info.json":
                return self.send(json.dumps(page_info(out)).encode(), "application/json")
            if path.startswith("/files/") and path[7:] in FILES:
                f = out / FILES[path[7:]]
            elif path in PAGE_FILES:
                f = PAGE_FILES[path]
            else:
                return self.send_error(HTTPStatus.NOT_FOUND)
            if not f.is_file():
                return self.send_error(HTTPStatus.NOT_FOUND)
            self.send(f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")

    return Handler


def serve(out: str | Path, port: int = 8000, host: str = "127.0.0.1",
          open_browser: bool = True) -> ThreadingHTTPServer:
    """Start the viewer server in a background thread; the caller keeps it alive."""
    out = Path(out)
    if not (out / FILES["avatar.glb"]).exists():
        raise FileNotFoundError(f"{out / FILES['avatar.glb']} not found: run `photo2avatar build` first")
    httpd = ThreadingHTTPServer((host, port), make_handler(out))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    if open_browser:
        open_url(url_of(httpd))
    return httpd


def open_url(url: str) -> None:
    """Default browser; inside WSL the Windows one (WSL forwards localhost)."""
    import shutil
    import subprocess

    from .doctor import is_wsl

    if is_wsl():
        for cmd in (["wslview", url], ["explorer.exe", url]):
            if shutil.which(cmd[0]):
                subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
    webbrowser.open(url)


def url_of(httpd: ThreadingHTTPServer) -> str:
    host, port = httpd.server_address[:2]
    return f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}/"
