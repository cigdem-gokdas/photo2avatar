"""The glasses from the photo as an object: the rims and the bridge traced by prep/glasses.py, given depth, set in front
of the face, with temples back to the ears."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

CLEAR = 0.003                # m between the frame and the skin (lashes)
DEPTH = 0.0035               # m front to back
WRAP = 1.6                   # 1/m: how the front bends back towards the temples
TEMPLE = (0.0045, 0.0022)    # m, height and thickness
EAR_L, EAR_R, FOREHEAD, CHIN = 234, 454, 10, 152
ROUND = 10                   # points round a bar


def bar(line: np.ndarray, side: np.ndarray, up: np.ndarray, wide, deep, closed: bool) -> tuple[np.ndarray, np.ndarray]:
    """A rounded bar along `line` (n, 3): wide along `side`, deep along `up` (both (n, 3) unit)."""
    a = (np.arange(ROUND) + 0.5) * 2 * np.pi / ROUND
    c, s = (np.sign(f(a)) * np.abs(f(a)) ** 0.6 for f in (np.cos, np.sin))          # between a circle and a box
    wide, deep = (np.broadcast_to(np.asarray(v, float), len(line)) for v in (wide, deep))
    V = line[:, None] + side[:, None] * (0.5 * wide[:, None] * c)[..., None] + up[:, None] * (
        0.5 * deep[:, None] * s)[..., None]
    n, m = len(line), ROUND
    i = np.arange(n if closed else n - 1)
    F = []
    for k in range(m):
        p, q = i * m + k, i * m + (k + 1) % m
        r, t = (i + 1) % n * m + k, (i + 1) % n * m + (k + 1) % m
        F += [np.c_[p, r, q], np.c_[q, r, t]]
    V, F = V.reshape(-1, 3), np.concatenate(F)
    if not closed:
        for end, flip in ((0, False), (n - 1, True)):
            ring = end * m + np.arange(m)
            V = np.r_[V, line[end][None]]
            f = np.c_[np.full(m, len(V) - 1), ring, np.roll(ring, -1)]
            F = np.r_[F, f[:, ::-1] if flip else f]
    mesh = trimesh.Trimesh(V, F, process=False)
    if mesh.volume < 0:
        F = F[:, ::-1]
    return V, F


def build_glasses(prep_dir: Path, head: trimesh.Trimesh, landmarks: np.ndarray, unproject, path: Path) -> bool:
    """head: the fitted head; landmarks: its (478, 3); unproject: person.png pixels -> x, y in metres."""
    file = Path(prep_dir) / "glasses.json"
    if not file.exists() or not np.isfinite(landmarks[[EAR_L, EAR_R, FOREHEAD, CHIN]]).all():
        return False
    g = json.loads(file.read_text())
    L = landmarks
    across = L[EAR_R] - L[EAR_L]
    across /= np.linalg.norm(across)
    down = L[CHIN] - L[FOREHEAD]
    down -= (down @ across) * across
    down /= np.linalg.norm(down)
    out = np.cross(across, -down)
    out *= np.sign(out[2])
    rims = [unproject(np.array(r)) for r in g["rims"]]
    per_px = float(np.linalg.norm(unproject(np.array([[1.0, 0.0]])) - unproject(np.array([[0.0, 0.0]]))))
    bridge = unproject(np.array(g["bridge"]))
    mid = (rims[0].mean(0) + rims[1].mean(0)) / 2
    origin = np.array([*mid, 0.0])

    def lift(xy, extra=0.0):
        """On the frame's plane, which stands as the head does and bends back at the sides."""
        P = np.c_[xy, np.zeros(len(xy))]
        P[:, 2] = -((P - origin) @ out) / out[2]
        P[:, 2] += extra - WRAP * ((P - origin) @ across) ** 2
        return P

    def surface(xy):
        o = np.c_[xy, np.full(len(xy), head.bounds[1, 2] + 0.1)]
        loc, ray, _ = head.ray.intersects_location(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)))
        z = np.full(len(xy), -np.inf)
        np.maximum.at(z, ray, loc[:, 2])
        return z

    need = max(float((surface(r) - lift(r)[:, 2]).max()) for r in rims) + CLEAR + DEPTH / 2
    if not np.isfinite(need):
        return False
    parts = []
    deep = np.tile(out, (len(rims[0]), 1))
    lines = [lift(r, need) for r in rims]
    for line, w in zip(lines, g["widths"], strict=True):
        along = np.roll(line, -1, 0) - np.roll(line, 1, 0)
        side = np.cross(along, deep)
        side /= np.linalg.norm(side, axis=1, keepdims=True)
        parts.append(bar(line, side, deep, np.array(w) * per_px, DEPTH, True))
    over = lift(bridge, need)
    over[:, 2] = np.maximum(over[:, 2], surface(bridge) + CLEAR + DEPTH / 2)
    # its ends sit in the rims
    for end, line in ((0, lines[0]), (-1, lines[1])):
        over[end] = line[np.linalg.norm(line[:, :2] - over[end, :2], axis=1).argmin()]
    t = np.linspace(0, 1, len(over))[:, None]
    over = np.c_[over[:, :2], np.maximum(over[:, 2:], over[:1, 2:] * (1 - t) + over[-1:, 2:] * t)]
    parts.append(bar(over, np.tile(-down, (len(over), 1)), np.tile(out, (len(over), 1)),
                     g["bridge_width"] * per_px, DEPTH, False))
    for line, ear, sign in ((lines[0], L[EAR_L], -1), (lines[1], L[EAR_R], 1)):
        reach = (line - origin) @ across * sign
        high = (line - origin) @ -down
        upper = high > np.percentile(high, 55)
        start = line[np.nonzero(upper)[0][reach[upper].argmax()]]
        # past the ear's front, outside the head all the way, then down behind the ear
        behind = ear - out * 0.03
        behind = behind + down * (((start - behind) @ down) * 0.8) + across * sign * 0.004
        s = np.linspace(0, 1, 24)[:, None]
        way = start * (1 - s) + behind * s
        way = way + across * sign * (0.006 * np.sin(np.pi * np.minimum(s * 1.4, 1)))
        inside = np.abs((way - origin) @ across)
        o = way + across * sign * 0.15
        loc, ray, _ = head.ray.intersects_location(o, np.tile(-across * sign, (len(o), 1)), multiple_hits=False)
        wall = np.zeros(len(way))
        wall[ray] = np.abs((loc - origin) @ across)
        push = np.maximum(wall + 0.002 - inside, 0) * np.minimum(np.linspace(0, 6, 24), 1)
        way = way + across * sign * push[:, None]
        bend = way[-1] + np.linspace(0, 1, 8)[1:, None] * (down * 0.028 - out * 0.018)
        way = np.r_[way, bend]
        along = np.gradient(way, axis=0)
        flat = np.cross(along, np.tile(across, (len(way), 1)))
        flat /= np.linalg.norm(flat, axis=1, keepdims=True)
        thick = np.cross(along, flat)
        thick /= np.linalg.norm(thick, axis=1, keepdims=True)
        parts.append(bar(way, flat, thick, TEMPLE[0], TEMPLE[1], False))
    V, F, n = [], [], 0
    for v, f in parts:
        V.append(v)
        F.append(f + n)
        n += len(v)
    np.savez(path, verts=np.concatenate(V), faces=np.concatenate(F), rgb=np.array(g["colour"], float))
    return True
