"""Our skeleton: which bones an avatar has, where they sit in the template human, which way they face, and how
the template's skin follows them. Everything is worked out here from the MakeHuman base mesh (CC0), which marks
the joints of the body with small cubes ("joint-l-elbow", ...).

Bone names follow the common Mixamo naming, so ready-made animations find their bones. Facing (the bone's Z
axis, Blender frame: z up, the human faces -y) is one rule: trunk, head and legs face the front, feet face up,
arms and fingers face the palm's side.
"""

import numpy as np

# name -> (parent, joint at the head, joint at the tail). "a+b" is the point between two joints; "%" is l or r.
TRUNK = {
    "Hips": ("", "back-0", "back-1"),
    "Spine": ("Hips", "back-1", "back-2"),
    "Spine1": ("Spine", "back-2", "back-3"),
    "Spine2": ("Spine1", "back-3", "neck"),
    "Neck": ("Spine2", "neck", "head"),
    "Head": ("Neck", "head", "head-2"),
    "HeadTop_End": ("Head", "head-2", None),
}
BACK = (0.05, 0.22, 0.42, 0.64)      # where the trunk's bones start, as shares of the way from hip joints to neck
SIDE = {
    "Eye": ("=Head", "%-eye", "%-eye-target"),
    "Shoulder": ("=Spine2", "%-clavicle", "%-shoulder"),
    "Arm": ("Shoulder", "%-shoulder", "%-elbow"),
    "ForeArm": ("Arm", "%-elbow", "%-hand"),
    "Hand": ("ForeArm", "%-hand", "%-finger-3-1"),
    "UpLeg": ("=Hips", "%-upper-leg", "%-knee"),
    "Leg": ("UpLeg", "%-knee", "%-ankle"),
    "Foot": ("Leg", "%-ankle", "%-foot-1"),
    "ToeBase": ("Foot", "%-foot-1", "%-foot-2"),
    "Toe_End": ("ToeBase", "%-foot-2", None),
}
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
END = 0.35                 # an end bone's length, as a share of its parent's
EYE = 0.03                 # m
STILL = ("Eye", "_End", "4")      # bones that move no skin (face shapes are morphs, not bones)


def table() -> dict:
    """bone -> (parent, head joint, tail joint or None), parents first."""
    out = dict(TRUNK)
    for side, s in (("Left", "l"), ("Right", "r")):
        for name, (parent, head, tail) in SIDE.items():
            out[side + name] = (parent[1:] if parent[0] == "=" else side + parent,
                                head.replace("%", s), tail.replace("%", s) if tail else None)
        for k, finger in enumerate(FINGERS, 1):
            for j in (1, 2, 3, 4):
                parent = f"{side}Hand{finger}{j - 1}" if j > 1 else f"{side}Hand"
                out[f"{side}Hand{finger}{j}"] = (parent, f"{s}-finger-{k}-{j}",
                                                 f"{s}-finger-{k}-{j + 1}" if j < 4 else None)
    return out


def facing(name: str) -> tuple[float, float, float]:
    """The direction a bone's Z axis is turned to, as far as the bone's own direction allows."""
    if "Foot" in name or "Toe" in name:
        return (0.0, 0.0, 1.0)
    if any(k in name for k in ("Shoulder", "Arm", "Hand")):
        return (-1.0 if name.startswith("Left") else 1.0, 0.0, -1.0)       # inwards and down: the palm's side
    return (0.0, -1.0, 0.0)


def place(joints: dict) -> dict:
    """bone -> (head, tail), from joint positions by name (without "joint-")."""
    joints = dict(joints)
    # the back: the curve through the markers of the spine, divided our way (the markers crowd the waist)
    line = np.array([(joints["l-upper-leg"] + joints["r-upper-leg"]) / 2,
                     *(joints[f"spine-{k}"] for k in (4, 3, 2, 1)), joints["neck"]])
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    for k, share in enumerate(BACK):
        joints[f"back-{k}"] = np.array([np.interp(share * way[-1], way, line[:, c]) for c in range(3)])

    def at(key):
        return np.mean([joints[k] for k in key.split("+")], 0)

    out = {}
    for name, (parent, head, tail) in table().items():
        h = at(head)
        if tail is not None:
            t = at(tail)
            if name.endswith("Eye"):
                t = h + (t - h) / np.linalg.norm(t - h) * EYE
        else:                                                              # end bones carry on straight
            ph, pt = out[parent]
            t = h + END * (pt - ph)
        out[name] = (h, t)
    return out


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


WRIST = 0.02          # m to either side of the wrist over which skin passes from forearm to hand
def past_wrist(P, elbow, wrist):
    """0 on the forearm, 1 on the hand, by how far each point lies past the wrist along the forearm."""
    return _smooth(((P - wrist) @ (wrist - elbow) / np.linalg.norm(wrist - elbow) + WRIST) / (2 * WRIST))


CHIN = (0.012, 0.045)   # m below the jaw line over which skin passes from head to neck


def settle_weights(W: dict, P: np.ndarray, bones: dict, chin: np.ndarray) -> dict:
    """Correct automatic (bone heat) weights where we know better. W: bone -> weight per vertex.

    - The whole face and skull are the Head's alone, down to a plane from under the chin to the nape: heat gave
      the chin to the neck, which then stayed behind in a nod.
    - The hand starts at the wrist, not halfway up the forearm.
    - A finger is moved by its own bones only."""
    n = len(P)
    W = {k: v.copy() for k, v in W.items()}
    for v in W.values():
        v[~np.isfinite(v)] = 0
    # head: distance under a plane through the chin's underside and the skull's base
    base = bones["Head"][0]
    back = np.array([base[0], base[1] + 0.06, base[2] + 0.02])
    slope = (back - chin) / np.linalg.norm(back - chin)
    up = np.array([0.0, -slope[2], slope[1]])
    up *= np.sign(up[2])
    below = -(P - chin) @ up
    neck_z = bones["Neck"][0][2]
    head = np.where(P[:, 2] > neck_z, 1 - _smooth((below - CHIN[0]) / (CHIN[1] - CHIN[0])), 0.0)
    others = 1 - head
    for k in W:
        W[k] = W[k] * others
    W.setdefault("Head", np.zeros(n))
    total = sum(v for k, v in W.items() if k != "Head")
    kept = np.where(total > 1e-6, others / np.maximum(total + W["Head"], 1e-6), 0.0)
    W = {k: v * kept for k, v in W.items()}
    W["Head"] = W["Head"] + head
    for side in ("Left", "Right"):
        hand = [k for k in W if k.startswith(side + "Hand")]
        fore = side + "ForeArm"
        if not hand or fore not in W:
            continue
        mine = sum(W[k] for k in [*hand, fore])
        share = past_wrist(P, *bones[fore])
        old = sum(W[k] for k in hand)
        for k in hand:
            W[k] = np.where(old > 1e-6, W[k] / np.maximum(old, 1e-6), 1.0 if k == side + "Hand" else 0.0) * mine * share
        W[fore] = mine * (1 - share)
        # fingers: beyond its first joint a point belongs to the finger it is nearest to
        dist = {}
        for f in FINGERS:
            chain = [f"{side}Hand{f}{j}" for j in (1, 2, 3)]
            d = np.full(n, np.inf)
            for c in chain:
                a, b = bones[c]
                t = np.clip(((P - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
                d = np.minimum(d, np.linalg.norm(P - a - t[:, None] * (b - a), axis=1))
            dist[f] = d
        best = np.min(list(dist.values()), 0)
        for f in FINGERS:
            loss = np.zeros(n)
            keep = 1 - _smooth((dist[f] - best) / 0.004)
            for k in [f"{side}Hand{f}{j}" for j in (1, 2, 3)]:
                if k in W:
                    loss += W[k] * (1 - keep)
                    W[k] = W[k] * keep
            W[side + "Hand"] = W[side + "Hand"] + loss
    total = np.maximum(sum(W.values()), 1e-6)
    return {k: v / total for k, v in W.items()}


# --- in Blender -------------------------------------------------------------------------------------------
def joints_of(o) -> dict:
    """World positions of the base mesh's joint markers, by name without "joint-"."""
    names = {g.index: g.name[6:] for g in o.vertex_groups if g.name.startswith("joint-")}
    pts = {}
    for v in o.data.vertices:
        for g in v.groups:
            if g.group in names and g.weight > 0.5:
                pts.setdefault(names[g.group], []).append(o.matrix_world @ v.co)
    return {k: np.mean([p[:] for p in v], 0) for k, v in pts.items()}


def roll(eb):
    """Turn edit bones to face as the rule says."""
    from mathutils import Vector

    for b in eb:
        b.align_roll(Vector(facing(b.name)))


def build(joints: dict, name="Armature"):
    """The armature object, in the scene, with every bone placed and facing its way; and bone -> (head, tail)."""
    import bpy

    rig = bpy.data.objects.new(name, bpy.data.armatures.new(name))
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    for o in bpy.context.scene.objects:
        o.select_set(o is rig)
    bones = place(joints)
    bpy.ops.object.mode_set(mode="EDIT")
    for bone, (parent, _, _) in table().items():
        b = rig.data.edit_bones.new(bone)
        b.head, b.tail = bones[bone]
        b.parent = rig.data.edit_bones[parent] if parent else None
    roll(rig.data.edit_bones)
    bpy.ops.object.mode_set(mode="OBJECT")
    for b in rig.data.bones:
        b.use_deform = not any(k in b.name for k in STILL)
    return rig, bones


def attach(o, rig, weights: dict):
    """Skin a mesh to the rig with bone -> weight per vertex."""
    o.vertex_groups.clear()
    for bone, w in weights.items():
        i = np.nonzero(w > 1e-4)[0]
        if len(i):
            g = o.vertex_groups.new(name=bone)
            for k in i:
                g.add([int(k)], float(w[k]), "REPLACE")
    for m in [m for m in o.modifiers if m.type == "ARMATURE"]:
        o.modifiers.remove(m)
    M = o.matrix_world.copy()
    o.parent = rig
    o.matrix_world = M
    o.modifiers.new("Armature", "ARMATURE").object = rig


def heat(o, rig) -> dict:
    """Blender's bone heat weights of a mesh: bone -> weight per vertex; the mesh is left without groups."""
    import bpy

    o.vertex_groups.clear()
    for x in bpy.context.scene.objects:
        x.select_set(x in (o, rig))
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    names = {g.index: g.name for g in o.vertex_groups}
    W = {}
    for v in o.data.vertices:
        for g in v.groups:
            W.setdefault(names[g.group], np.zeros(len(o.data.vertices)))[v.index] = g.weight
    if len(W) < 20:
        raise RuntimeError(f"bone heat failed on the template ({len(W)} bones)")
    return W
