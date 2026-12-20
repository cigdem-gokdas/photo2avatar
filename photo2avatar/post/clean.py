"""Mesh clean-up before Blender: drop floaters, cut the ragged bottom, metric scale, a sensible origin."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

IPD_M = 0.063            # adult mean interpupillary distance (m)
RIGHT_IRIS, LEFT_IRIS = 468, 473


@dataclass
class CleanResult:
    mesh: trimesh.Trimesh
    k: float                 # scale applied
    t: np.ndarray            # translation applied after scaling: P' = k P + t
    removed_components: int
    cut_y: float             # in the new frame (always 0: the cut is the floor)


def largest_component(m: trimesh.Trimesh) -> tuple[trimesh.Trimesh, int]:
    parts = m.split(only_watertight=False)
    if len(parts) <= 1:
        return m, 0
    big = max(parts, key=lambda p: len(p.faces))
    return big, len(parts) - 1


def clean(raw: trimesh.Trimesh, landmarks: np.ndarray, cut_frac: float = 0.015) -> CleanResult:
    """landmarks: (478, 3) on the raw mesh, NaN where unknown.

    Output frame (glTF, metres): y up, face towards +z, the cut bottom at y = 0, x = 0 midway between the
    eyes, z = 0 at the middle of the body's depth.
    """
    m, removed = largest_component(raw)
    lo, hi = m.bounds
    y_cut = lo[1] + cut_frac * (hi[1] - lo[1])
    if cut_frac > 0:                         # busts end in a ragged edge; full bodies keep their feet
        m = m.slice_plane([0, y_cut, 0], [0, 1, 0], cap=True)
    eyes = landmarks[[RIGHT_IRIS, LEFT_IRIS]]
    if np.isnan(eyes).any():
        raise ValueError("eye landmarks did not land on the mesh")
    k = IPD_M / float(np.linalg.norm(eyes[0] - eyes[1]))
    mid = eyes.mean(0)
    zc = (m.bounds[0, 2] + m.bounds[1, 2]) / 2
    t = -k * np.array([mid[0], y_cut, zc])
    m.apply_transform(np.diag([k, k, k, 1.0]))
    m.apply_translation(t)
    return CleanResult(m, k, t, removed, 0.0)
