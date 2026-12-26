"""A hand resting on a skirt is one surface with it; one beside the skirt is not."""

import numpy as np
import pytest
import trimesh

from photo2avatar.post.split import covered_arms, hand_grown_on

J = {"left_elbow": np.array([0.2, 1.1, 0.0]), "left_wrist": np.array([0.2, 0.85, 0.0]),
     "left_index": np.array([0.2, 0.76, 0.0])}


def person(gap):
    """A trunk with a shoulder and one straight arm, `gap` metres between the hand and the hips."""
    trunk = trimesh.creation.box([0.24, 0.9, 0.2]).apply_translation([0, 1.0, 0])
    shoulder = trimesh.creation.box([0.24, 0.08, 0.08]).apply_translation([0.12, 1.38, 0])
    arm = trimesh.creation.cylinder(0.03, 0.72, sections=24).apply_transform(
        trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])).apply_translation([0.2, 1.04, 0])
    hips = trimesh.creation.box([0.34 - 2 * gap, 0.4, 0.3]).apply_translation([0, 0.62, 0])
    m = trimesh.boolean.union([trunk, shoulder, arm, hips], engine="manifold")
    v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, 0.012)
    return trimesh.Trimesh(v, f)


@pytest.mark.parametrize("gap, grown", [(-0.02, True), (0.03, False)])
def test_hand_on_a_skirt(gap, grown):
    assert hand_grown_on(person(gap), J, "left") == grown


def test_a_sleeve_covers_the_arm_and_a_bare_arm_does_not():
    parts = np.zeros((100, 100), np.uint8)
    parts[:, :50], parts[:, 50:] = 4, 2                      # clothes on one side, skin on the other
    pose = {f"{s}_{j}": [x, y, 1.0] for s, x in (("right", 20), ("left", 80))
            for j, y in (("shoulder", 10), ("elbow", 40), ("wrist", 70))}
    assert covered_arms(parts, pose) == {"right"}
