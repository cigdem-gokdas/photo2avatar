from pathlib import Path

from photo2avatar import doctor
from photo2avatar.doctor import FAIL, OK, WARN


def fake_runner(outputs):
    """Runner that answers by the first argument's basename (None = command missing)."""
    def run(cmd):
        return outputs.get(Path(cmd[0]).name)
    return run


def test_parse_nvidia_smi():
    out = "NVIDIA GeForce RTX 4060, 8188, 620.85.01\nbad line\nTesla T4, 15360, 535.1\n"
    assert doctor.parse_nvidia_smi(out) == [
        ("NVIDIA GeForce RTX 4060", 8188, "620.85.01"),
        ("Tesla T4", 15360, "535.1"),
    ]


def test_parse_version():
    assert doctor.parse_version("Blender 4.5.18 LTS (hash x)", "Blender ") == (4, 5, 18)
    assert doctor.parse_version("v26.15.1\n") == (26, 15, 1)
    assert doctor.parse_version("Cuda compilation tools, release 12.8, V12.8.93", "release ") == (12, 8)
    assert doctor.parse_version("nothing here") is None


def test_gpu_found_and_missing():
    c, mib = doctor.check_gpu(fake_runner({"nvidia-smi": "NVIDIA GeForce RTX 4060, 8188, 620.85.01\n"}))
    assert c.status == OK and mib == 8188 and "8 GB" in c.detail
    c, mib = doctor.check_gpu(fake_runner({}))
    assert c.status == WARN and mib is None


def test_backends_by_vram():
    c = doctor.check_backends(8188)                 # an "8 GB" card
    assert c.status == OK
    assert "triposg yes" in c.detail and "hunyuan, trellis, trellis2 via `--where hf`" in c.detail
    assert doctor.check_backends(6 * 1024).status == WARN
    assert doctor.check_backends(None).status == WARN


def test_blender(monkeypatch):
    monkeypatch.setattr(doctor, "find_blender", lambda: "/x/blender")
    c, v = doctor.check_blender(fake_runner({"blender": "Blender 4.5.18 LTS\n"}))
    assert c.status == OK and v == (4, 5, 18)
    c, v = doctor.check_blender(fake_runner({"blender": "Blender 3.6.2\n"}))
    assert c.status == FAIL
    c, v = doctor.check_blender(fake_runner({}))      # e.g. missing shared libraries
    assert c.status == FAIL and v is None and "ldd" in c.hint
    monkeypatch.setattr(doctor, "find_blender", lambda: None)
    assert doctor.check_blender(fake_runner({}))[0].status == FAIL


def test_mpfb(tmp_path, monkeypatch):
    monkeypatch.setenv("BLENDER_USER_RESOURCES", str(tmp_path))
    assert doctor.check_mpfb((4, 5, 18)).status == FAIL
    addon = tmp_path / "extensions" / "blender_org" / "mpfb"
    addon.mkdir(parents=True)
    (addon / "__init__.py").write_text("")
    c = doctor.check_mpfb((4, 5, 18))
    assert c.status == FAIL and "faceunits01" in c.detail
    packs = tmp_path / "extensions" / ".user" / "blender_org" / "mpfb" / "data" / "packs"
    packs.mkdir(parents=True)
    for p in doctor.MPFB_PACKS:
        (packs / f"{p}.json").write_text("{}")
    assert doctor.check_mpfb((4, 5, 18)).status == OK
    assert doctor.check_mpfb(None).status == FAIL


def test_node_windows_binary_on_wsl(monkeypatch):
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/mnt/c/Program Files/nodejs/node")
    monkeypatch.setattr(doctor, "is_wsl", lambda: True)
    c = doctor.check_node(fake_runner({"node": "v22.0.0"}))
    assert c.status == WARN and "Windows" in c.detail


def test_disk_thresholds(tmp_path, monkeypatch):
    for gb, status in [(5, FAIL), (30, WARN), (200, OK)]:
        monkeypatch.setattr(doctor, "free_gb", lambda p, gb=gb: gb)
        assert doctor.check_disk(tmp_path / "not-yet-created", wsl=False).status == status


def test_ram():
    assert doctor.check_ram(16.0, wsl=False).status == OK
    c = doctor.check_ram(7.6, wsl=True)
    assert c.status == WARN and ".wslconfig" in c.hint


def test_render_has_summary():
    text = doctor.render([doctor.Check("A", OK, "fine"), doctor.Check("B", FAIL, "broken", "fix it")])
    assert "-> fix it" in text and "1 ok, 0 warning(s), 1 problem(s)" in text


def test_find_blender_sorts_by_version(tmp_path, monkeypatch):
    for v in ("4.9.0", "4.10.1"):
        exe = tmp_path / "opt" / f"blender-{v}" / "blender"
        exe.parent.mkdir(parents=True)
        exe.touch()
    monkeypatch.delenv("PHOTO2AVATAR_BLENDER", raising=False)
    monkeypatch.setattr(doctor.shutil, "which", lambda _: None)
    monkeypatch.setattr(doctor.os.path, "expanduser", lambda p: p.replace("~", str(tmp_path)))
    assert "4.10.1" in doctor.find_blender()
