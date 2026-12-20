import json
import urllib.error
import urllib.request

import pytest

from photo2avatar.view import page_info, serve, url_of


@pytest.fixture
def out(tmp_path):
    d = tmp_path / "selfie"
    (d / "prep").mkdir(parents=True)
    (d / "statue").mkdir()
    (d / "avatar").mkdir()
    (d / "avatar.glb").write_bytes(b"glTF-avatar")
    (d / "prep" / "person.png").write_bytes(b"png")
    (d / "statue" / "post.json").write_text(json.dumps({"height_m": 0.71, "faces": 60000}))
    (d / "avatar" / "rig.json").write_text(json.dumps({"fit": {"face_surface_mm": {"p95": 0.5}},
                                                        "eye_texture": "brown"}))
    (d / "secret.txt").write_text("not served")
    return d


def test_page_info(out):
    info = page_info(out)
    assert info["folder"] == str(out.resolve())
    assert info["name"] == "selfie" and info["avatar"] == "files/avatar.glb" and info["statue"] is None
    assert "0.71 m tall statue, 60,000 faces" in info["facts"]
    assert any("eyes brown" in f for f in info["facts"])


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.headers["Content-Type"], r.read()


def test_server_serves_only_known_files(out):
    httpd = serve(out, port=0, open_browser=False)
    try:
        base = url_of(httpd)
        status, ctype, body = get(base)
        assert status == 200 and ctype.startswith("text/html") and b"photo2avatar" in body
        assert get(base + "viewer.js")[1] == "text/javascript"
        assert json.loads(get(base + "info.json")[2])["name"] == "selfie"
        assert get(base + "files/avatar.glb")[2] == b"glTF-avatar"
        for bad in ("files/secret.txt", "../secret.txt", "files/../secret.txt", "%2e%2e/secret.txt", "nope.js"):
            with pytest.raises(urllib.error.HTTPError) as e:
                get(base + bad)
            assert e.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_serve_needs_an_avatar(tmp_path):
    with pytest.raises(FileNotFoundError):
        serve(tmp_path, port=0, open_browser=False)


def raw_get(base, target, host=None):
    import socket
    from urllib.parse import urlparse

    u = urlparse(base)
    with socket.create_connection((u.hostname, u.port), timeout=5) as s:
        s.sendall(f"GET {target} HTTP/1.0\r\nHost: {host or u.netloc}\r\n\r\n".encode())
        return s.recv(64).split(b" ")[1]


def test_server_rejects_odd_requests(out):
    httpd = serve(out, port=0, open_browser=False)
    try:
        base = url_of(httpd)
        assert raw_get(base, "/viewer.js") == b"200"
        assert raw_get(base, "x/etc") == b"404"              # no leading slash: must not escape VIEWER
        assert raw_get(base, "x/init") == b"404"
        assert raw_get(base, "/viewer.js", host="evil.example:80") == b"403"
    finally:
        httpd.shutdown()
        httpd.server_close()
