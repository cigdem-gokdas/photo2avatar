"""The optional GNM head: the photo's landmarks on a fitted head, and what happens without it."""

import json

import numpy as np
import pytest
import trimesh

from photo2avatar import cli
from photo2avatar.doctor import OK, WARN, check_head
from photo2avatar.prep import head

FOCAL, CENTRE = 900.0, 256.0


def ball(z):
    """A head-sized ball in front of a camera that looks along +z (y down) or -z (y up)."""
    m = trimesh.creation.icosphere(subdivisions=5, radius=0.1)
    return np.asarray(m.vertices) + [0, 0, z], np.asarray(m.faces)


@pytest.mark.parametrize("z", [0.8, -0.8])
def test_landmarks_land_on_the_side_facing_the_camera(z):
    V, F = ball(z)
    rng = np.random.default_rng(0)
    a, r = rng.uniform(0, 2 * np.pi, 478), 0.08 * np.sqrt(rng.uniform(0, 1, 478))
    x, y = r * np.cos(a), r * np.sin(a)                                   # x right, y up as the viewer sees it
    depth = np.sqrt(0.01 - r**2)
    P = np.c_[x, -y if z > 0 else y, z - np.sign(z) * depth]
    px = np.c_[FOCAL * x / np.abs(P[:, 2]) + CENTRE, -FOCAL * y / np.abs(P[:, 2]) + CENTRE]
    no = np.zeros(len(V), bool)
    at, misfit = head.landmarks_on_head(V, F, ~no, no, px, P, np.c_[px, np.zeros(478)])
    assert misfit < 0.03
    got = at - np.median(at, 0)
    want = np.c_[x, y, depth]
    assert np.abs(got - (want - np.median(want, 0)))[:468].max() < 0.006


def test_a_head_elsewhere_has_a_large_misfit():
    V, F = ball(0.8)
    P = V[V[:, 2] < 0.75]
    px = FOCAL * P[:, :2] / P[:, 2:] + CENTRE
    photo = np.c_[np.resize(px, (478, 2)) + [150, 0], np.zeros(478)]
    no = np.zeros(len(V), bool)
    assert head.landmarks_on_head(V, F, ~no, no, px, P, photo)[1] > head.MAX_MISFIT


def test_without_gnm(tmp_path, monkeypatch):
    monkeypatch.setenv("PHOTO2AVATAR_HOME", str(tmp_path))
    (tmp_path / "head.npz").write_bytes(b"old")
    assert not head.installed()
    with pytest.raises(head.HeadError, match="setup-head"):
        head.fit_head(tmp_path)
    assert not (tmp_path / "head.npz").exists()                           # never another photo's head
    assert check_head().status == OK


def fake_env(tmp_path, monkeypatch, script):
    monkeypatch.setenv("PHOTO2AVATAR_HOME", str(tmp_path))
    py = head.env_python()
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\n" + script)
    py.chmod(0o755)
    (head.env_dir() / ".complete").write_text(head.GNM_COMMIT)


def test_failures_are_explained(tmp_path, monkeypatch):
    fake_env(tmp_path, monkeypatch, "echo broken >&2; exit 1\n")
    monkeypatch.setattr(head, "free_memory_gb", lambda: 2.0)
    with pytest.raises(head.HeadError, match="memory"):
        head.fit_head(tmp_path)
    monkeypatch.setattr(head, "free_memory_gb", lambda: None)
    with pytest.raises(head.HeadError, match="broken"):
        head.fit_head(tmp_path)
    assert check_head(free=4.0).status == WARN


def test_a_fitted_head_is_kept(tmp_path, monkeypatch):
    V, F = ball(0.8)
    front = V[V[:, 2] < 0.75]
    lm2 = FOCAL * front[:, :2] / front[:, 2:] + CENTRE
    no = np.zeros(len(V), bool)
    np.savez(tmp_path / "made.npz", V=V, F=F, skin=~no, ears=no, lm2=lm2, lm3=front)
    (tmp_path / "face.json").write_text(json.dumps({"landmarks": np.c_[np.resize(lm2, (478, 2)),
                                                                       np.zeros(478)].tolist()}))
    fake_env(tmp_path, monkeypatch, f'cp "{tmp_path}/made.npz" "$3"\n')
    monkeypatch.setattr(head, "free_memory_gb", lambda: None)
    assert head.fit_head(tmp_path) < 0.01
    assert np.load(tmp_path / "head.npz")["landmarks"].shape == (478, 3)
    assert not (tmp_path / "gnm.npz").exists()


def test_command_line():
    p = cli.build_parser()
    assert p.parse_args(["build", "a.jpg"]).head == "auto"
    assert p.parse_args(["setup-head"]).func is cli.cmd_setup_head
