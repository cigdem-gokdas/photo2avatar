"""Our own motions, written into the avatar's GLB as glTF animations (runs inside Blender, after assemble.py
has made the A-pose the rest pose).

Poses are given as world directions (Blender frame: z up, the avatar faces -y, its right side is -x) and
solved into local bone rotations here, so they fit every avatar's proportions. Only the bones a motion
needs get tracks: players such as TalkingHead keep driving the rest (breathing, eyes, the other arm).

    idle  (4 s loop)  breathing and a slight sway, for players without their own idle; full bodies
                      also lower their arms from the A-pose to hang beside the body
    wave  (3.5 s)     full body: the right hand up, palm forward, waving
    turn  (4 s)       full body: a full turn in place on eight steps, pivoting on the planted foot
    nod   (1.5 s)     yes: two nods
    shake (1.5 s)     no: the head turns side to side
    ok    (3 s)       full body: the right hand up, thumb and index finger in a ring
"""

import math

import bpy
from mathutils import Matrix, Quaternion, Vector

FPS = 24


def _basis(d, a):
    d = d.normalized()
    a = (a - d * a.dot(d)).normalized()
    return Matrix((d, a, d.cross(a))).transposed()


def _rest(rig):
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)
    bpy.context.view_layer.update()


def _across(rig, side):
    """Rest-pose vector across the palm, from the little finger to the index finger (thumb side)."""
    b = rig.data.bones
    return b[side + "HandIndex1"].head_local - b[side + "HandPinky1"].head_local


def solve(rig, targets: dict) -> dict:
    """targets: bone -> ("rot", 3x3 world rotation applied to the bone's rest orientation),
    ("aim", direction, across-or-None) or ("curl", other bone, angle, rest axis): the other bone's rotation
    followed by a turn about the rest axis as that bone carries it (finger joints). Bones are solved parent
    first; returns bone -> local quaternion."""
    _rest(rig)
    out, Rs = {}, {}
    order = [b.name for b in rig.data.bones if b.name in targets]     # bones are listed parent first
    for name in order:
        b, pb = rig.data.bones[name], rig.pose.bones[name]
        rest = b.matrix_local.to_3x3()
        kind, *args = targets[name]
        if kind == "rot":
            R = args[0]
        elif kind == "curl":
            other, angle, axis = args
            Rp = Rs.get(other, Matrix.Identity(3))
            R = Matrix.Rotation(angle, 3, (Rp @ axis).normalized()) @ Rp
        else:
            d1, a1 = args
            d0 = b.tail_local - b.head_local
            if a1 is None:
                R = d0.rotation_difference(d1).to_matrix()
            else:
                side = "Left" if name.startswith("Left") else "Right"
                R = _basis(d1, a1) @ _basis(d0, _across(rig, side)).inverted()
        Rs[name] = R
        pb.matrix = Matrix.Translation(pb.head.copy()) @ (R @ rest).to_4x4()
        bpy.context.view_layer.update()
        pb.location = (0, 0, 0)
        out[name] = pb.rotation_quaternion.copy()
        bpy.context.view_layer.update()
    _rest(rig)
    return out


def _rx(a):
    return Matrix.Rotation(a, 3, "X")


def _rz(a):
    return Matrix.Rotation(a, 3, "Z")


def _ry(a):
    return Matrix.Rotation(a, 3, "Y")


def _fcurves(act):
    """An action's F-curves: the legacy list, or those of its layered channel bags (Blender 4.4+, 5.x)."""
    if getattr(act, "fcurves", None) is not None and len(act.fcurves):
        return list(act.fcurves)
    out = []
    for layer in getattr(act, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                out += list(bag.fcurves)
    return out


def _key(rig, action_name, frames: dict, loop=False):
    """frames: frame -> {bone: local quaternion}. Writes one action and parks it on an NLA track so the
    glTF exporter writes it as its own animation."""
    ad = rig.animation_data or rig.animation_data_create()
    act = bpy.data.actions.new(action_name)
    ad.action = act
    prev = {}
    for f in sorted(frames):
        for name, q in frames[f].items():
            if name.startswith("loc:"):                  # a root bone's position (bone rest space)
                pb = rig.pose.bones[name[4:]]
                pb.location = q
                pb.keyframe_insert("location", frame=f, group=name[4:])
                continue
            q = q.copy()
            if name in prev and prev[name].dot(q) < 0:      # same rotation, nearer sign: no spin on the way
                q.negate()
            prev[name] = q
            pb = rig.pose.bones[name]
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=f, group=name)
    for fc in _fcurves(act):
        for kp in fc.keyframe_points:
            kp.interpolation = "BEZIER"
    act.use_fake_user = True
    track = ad.nla_tracks.new()
    track.name = action_name
    track.strips.new(action_name, int(min(frames)), act)
    track.mute = True
    ad.action = None
    _rest(rig)
    return act


def _blend(a: dict, b: dict, t: float) -> dict:
    """Slerp each bone from pose a to pose b (missing bones are at rest)."""
    out = {}
    for name in set(a) | set(b):
        qa, qb = a.get(name, Quaternion()), b.get(name, Quaternion())
        out[name] = qa.slerp(qb, t)
    return out


ARM_BREATH = 0.04         # share of the way back to the A-pose the hanging arms drift on each breath


def _hang(down: dict, t: float) -> dict:
    """The hanging arms, drifting out a little with t in [0, 1] (a held pose would also be dropped by the
    glTF exporter, which leaves out channels that never change)."""
    return {k: q.slerp(Quaternion(), ARM_BREATH * t) for k, q in (down or {}).items()}


def idle(rig, down=None):
    bones = rig.data.bones
    up = {n: ("rot", _rx(a)) for n, a in (("Spine1", -0.018), ("Spine2", -0.03), ("Neck", -0.012)) if n in bones}
    sway_l = {n: ("rot", _ry(0.012) @ _rx(-0.01)) for n in ("Spine",) if n in bones}
    inhale, lean = solve(rig, up), solve(rig, sway_l)
    frames = {}
    n = 4 * FPS
    for f in range(0, n + 1, 4):
        breath = 0.5 - 0.5 * math.cos(2 * math.pi * f / (n / 2))      # two breaths per loop
        sway = math.sin(2 * math.pi * f / n)
        pose = _blend({}, inhale, breath)
        for k, q in lean.items():
            pose[k] = (Quaternion().slerp(q, abs(sway)) if sway >= 0 else Quaternion().slerp(q.inverted(), -sway))
        frames[f] = pose | _hang(down, breath)
    return _key(rig, "idle", frames, loop=True)


def wave(rig, down=None):
    """Right hand up beside the head, palm to the front, three waves from the elbow. The upper arm stays a
    little below the shoulder: raised higher, a shirt that is one surface with the arm stretched like a sail."""
    arm_up = Vector((-0.8, -0.3, -0.22))
    fore = Vector((0.12, -0.12, 1.0))
    medial = Vector((1.0, 0.0, 0.0))                 # thumb side of the right hand points to the body's middle

    def pose(swing):
        R = Matrix.Rotation(swing, 3, "Y")         # swing the forearm in the body's plane
        t = {"RightShoulder": ("rot", _ry(-0.12)),
             "RightArm": ("aim", arm_up, None),
             "RightForeArm": ("aim", R @ fore, R @ medial),
             "RightHand": ("aim", R @ fore, R @ medial)}
        if "Spine2" in rig.data.bones:
            t = {"Spine2": ("rot", _ry(0.04))} | t
        if "Head" in rig.data.bones:
            t["Head"] = ("rot", _ry(0.06))
        return solve(rig, t)

    down = down or {}
    left = {k: q for k, q in down.items() if k.startswith("Left")}
    raised, out_, in_ = (pose(0.0) | _hang(left, 1)), (pose(-0.32) | _hang(left, 0.5)), (pose(0.28) | left)
    names = set(raised) | set(out_) | set(in_)
    rest = {n: down.get(n, Quaternion()) for n in names}
    half = rest | half_raised(rig) | _hang(left, 0.5)
    frames = {0: rest, 8: half, 17: raised}
    f = 17
    for _ in range(3):
        frames[f + 7] = out_
        frames[f + 14] = in_
        f += 14
    frames[f + 6] = raised
    frames[f + 15] = half
    frames[f + 25] = rest
    return _key(rig, "wave", frames)


def turn(rig, down=None):
    """A full turn in place on eight steps. Each step pivots the body about the planted foot (the hips move
    on a small arc) while the other foot lifts and swings round: no foot slides, and after the full turn the
    body is back where it started."""
    b = rig.data.bones
    steps, step_f = 8, FPS // 2
    lift = {}
    for side in ("Left", "Right"):
        t = {side + "UpLeg": ("rot", _rx(-0.42)), side + "Leg": ("rot", _rx(0.32)), side + "Foot": ("rot", _rx(0.12))}
        lift[side] = solve(rig, {k: v for k, v in t.items() if k in b})
    h0 = b["Hips"].head_local.xy
    to_local = b["Hips"].matrix_local.to_3x3().inverted()
    feet = {"Left": b["LeftFoot"].head_local.xy, "Right": b["RightFoot"].head_local.xy}
    hips, theta, d = h0.copy(), 0.0, 2 * math.pi / steps
    frames = {}
    for k in range(steps):
        planted = "Left" if k % 2 == 0 else "Right"
        swing = "Right" if planted == "Left" else "Left"
        P, hk = feet[planted].copy(), hips.copy()
        for j in range(0, step_f + (1 if k == steps - 1 else 0), 2):
            u = j / step_f
            a = d * u * u * (3 - 2 * u)
            hxy = P + Matrix.Rotation(a, 2) @ (hk - P)
            pose = solve_hips(rig, theta + a)
            pose["loc:Hips"] = to_local @ Vector((hxy.x - h0.x, hxy.y - h0.y, 0.0))
            for name, q in lift[swing].items():
                pose[name] = Quaternion().slerp(q, math.sin(math.pi * u))
            for name in lift[planted]:
                pose[name] = Quaternion()
            frames[k * step_f + j] = pose | _hang(down, math.sin(math.pi * u))
        R = Matrix.Rotation(d, 2)
        hips, feet[swing], theta = P + R @ (hk - P), P + R @ (feet[swing] - P), theta + d
    return _key(rig, "turn", frames)


def _head_frames(rig, axis: str, amounts: list, step: int, down=None) -> dict:
    """Head and neck turned about a world axis through the given angles (radians, head share; the neck takes
    40 % of it), one every `step` frames, from rest and back to rest."""
    b = rig.data.bones
    rot = {"x": _rx, "z": _rz}[axis]
    frames = {}
    for i, a in enumerate([0.0, *amounts, 0.0]):
        t = {n: ("rot", rot(a * k)) for n, k in (("Neck", 0.4), ("Head", 1.0)) if n in b}
        frames[i * step] = solve(rig, t) | _hang(down, 0.5 + 0.5 * math.sin(i))
    return frames


def nod(rig, down=None):
    """Yes: two nods."""
    return _key(rig, "nod", _head_frames(rig, "x", [0.25, -0.05, 0.2, -0.03], 7, down))


def shake(rig, down=None):
    """No: the head turns side to side."""
    return _key(rig, "shake", _head_frames(rig, "z", [0.28, -0.28, 0.24, -0.2], 7, down))


def _posed_heads(rig, quats: dict, names) -> dict:
    """World head positions of `names` with the local rotations `quats` applied (then back to rest)."""
    for n, q in quats.items():
        rig.pose.bones[n].rotation_quaternion = q
    bpy.context.view_layer.update()
    out = {n: (rig.matrix_world @ rig.pose.bones[n].head).copy() for n in names}
    _rest(rig)
    return out


def half_raised(rig) -> dict:
    """The right arm on its way up or down: elbow by the side, forearm to the front, palm inwards. Straight
    from hanging to raised, the arm swung out sideways with the palm turning up."""
    up = Vector((0.0, 0.0, 1.0))
    fore = Vector((-0.12, -1.0, 0.1))
    return solve(rig, {"RightArm": ("aim", Vector((-0.3, -0.12, -0.95)), None),
                       "RightForeArm": ("aim", fore, up), "RightHand": ("aim", fore, up)})


def ok_sign(rig, down=None):
    """Full body: the right hand up in front of the shoulder, palm forward, thumb and index finger in a ring,
    the other fingers up. Finger bend directions and the thumb's reach are solved on this rig: the curl that
    moves a fingertip forward (to the palm side), and the thumb angles that bring its tip to the index tip."""
    b = rig.data.bones
    medial = Vector((1.0, 0.0, 0.0))                  # thumb side of the right hand, palm to the front
    arm = {"RightArm": ("aim", Vector((-0.4, -0.3, -0.87)), None),
           "RightForeArm": ("aim", Vector((0.15, -0.45, 1.0)), medial),
           "RightHand": ("aim", Vector((0.05, -0.1, 1.0)), medial)}
    needed = ["RightHandIndex1", "RightHandIndex4", "RightHandThumb1", "RightHandThumb4"]
    if not all(n in b for n in [*arm, *needed]):
        return None
    across = _across(rig, "Right").normalized()       # knuckle line: the fingers bend about it
    up = (b["RightHandMiddle1"].head_local - b["RightHand"].head_local).normalized()
    palm = up.cross(across).normalized()

    def fingers(sign, index):
        t = {}
        for name, angles in (("Index", index), ("Middle", (0.06, 0.05, 0.03)),
                             ("Ring", (0.1, 0.08, 0.05)), ("Pinky", (0.16, 0.12, 0.08))):
            parent = "RightHand"
            for j, a in zip((1, 2, 3), angles, strict=True):
                bone = f"RightHand{name}{j}"
                if bone in b:
                    t[bone] = ("curl", parent, sign * a, across)
                    parent = bone
        return t

    def thumb(a1, a2):
        t, parent = {}, "RightHand"
        for j, (ax, a) in enumerate(((palm, a1), (across, a2), (across, 0.6 * a2)), 1):
            bone = f"RightHandThumb{j}"
            if bone in b:
                t[bone] = ("curl", parent, a, ax)
                parent = bone
        return t

    # the sign that bends the index finger forward, to the palm side
    probe = {s_: _posed_heads(rig, solve(rig, arm | fingers(s_, (0.8, 0.8, 0.5))), ["RightHandIndex4"])
             for s_ in (1.0, -1.0)}
    sign = min(probe, key=lambda s_: probe[s_]["RightHandIndex4"].y)
    best = None
    for k in (0.8, 1.0, 1.2, 1.4):                    # how far the index finger bends, with the thumb's reach
        base = arm | fingers(sign, (0.7 * k, 0.85 * k, 0.65 * k))
        for a1 in (-0.8, -0.4, 0.0, 0.4, 0.8):
            for a2 in (-0.8, -0.4, 0.0, 0.4, 0.8):
                h = _posed_heads(rig, solve(rig, base | thumb(a1, a2)), ["RightHandThumb4", "RightHandIndex4"])
                d = (h["RightHandThumb4"] - h["RightHandIndex4"]).length
                if best is None or d < best[0]:
                    best = (d, a1, a2, k)
    k = best[3]
    sign_pose = solve(rig, arm | fingers(sign, (0.7 * k, 0.85 * k, 0.65 * k)) | thumb(best[1], best[2]))
    left = {k: q for k, q in (down or {}).items() if k.startswith("Left")}
    rest = {n: (down or {}).get(n, Quaternion()) for n in sign_pose}
    half = rest | half_raised(rig) | _hang(left, 0.5)
    frames = {0: rest | _hang(left, 0), 8: half, 18: sign_pose | _hang(left, 1), 54: sign_pose | _hang(left, 0.3),
              64: half, 73: rest | _hang(left, 0)}
    act = _key(rig, "ok", frames)
    print("OK_SIGN finger sign", sign, "thumb", best[1:], "tip gap mm", round(best[0] * 1000, 1))
    return act


_HIPS_REST = {}


def solve_hips(rig, ang):
    """Local rotation of the root bone for a turn by `ang` about the vertical (no solve needed: root)."""
    rest = _HIPS_REST.setdefault(rig.name, rig.data.bones["Hips"].matrix_local.to_3x3())
    q = (rest.inverted() @ _rz(ang) @ rest).to_quaternion()
    return {"Hips": q}


ARM_CLEAR = 0.05          # metres between the hanging wrist and the body beside it


def _body_points(rig):
    """World positions of the skinned body's vertices that do not move with the arms (torso, hips, skirt)."""
    pts = []
    for ob in rig.children:
        if ob.type != "MESH" or not len(ob.data.vertices):
            continue
        arm_groups = {g.index for g in ob.vertex_groups
                      if any(k in g.name for k in ("Arm", "Hand", "Shoulder"))}
        M = ob.matrix_world
        for v in ob.data.vertices:
            if sum(g.weight for g in v.groups if g.group in arm_groups) < 0.2:
                pts.append(M @ v.co)
    return pts


def arms_down(rig) -> dict:
    """Targets that let both arms hang beside the body, just clear of the hips (or a skirt), elbows a little
    bent and palms facing the thighs. Empty for a rig without arms."""
    b = rig.data.bones
    if not all(s + n in b for s in ("Left", "Right") for n in ("Arm", "ForeArm", "Hand")):
        return {}
    pts = _body_points(rig)
    t = {}
    for side, sx in (("Left", 1.0), ("Right", -1.0)):
        sh = b[side + "Arm"].head_local
        up_len = (b[side + "ForeArm"].head_local - sh).length
        fore_len = (b[side + "Hand"].head_local - b[side + "ForeArm"].head_local).length
        for deg in range(6, 41, 2):
            a = math.radians(deg)
            d_up = Vector((sx * math.sin(a), 0.0, -math.cos(a)))
            d_fore = Vector((sx * math.sin(a) * 0.7, -0.15, -1.0)).normalized()
            elbow = sh + d_up * up_len
            wrist = elbow + d_fore * fore_len
            z0, z1 = wrist.z - 0.04, elbow.z
            near = [p for p in pts if z0 < p.z < z1 and abs(p.y - wrist.y) < 0.15 and p.x * sx > 0]
            if not near or wrist.x * sx > max(p.x * sx for p in near) + ARM_CLEAR:
                break
        forward = Vector((0.0, -1.0, 0.0))            # thumbs to the front, palms to the thighs
        t[side + "Arm"] = ("aim", d_up, None)
        t[side + "ForeArm"] = ("aim", d_fore, forward)
        t[side + "Hand"] = ("aim", d_fore, forward)
    return t


def add_motions(rig, full: bool) -> list[str]:
    """Write the motions that suit the avatar; returns their names."""
    down = solve(rig, arms_down(rig)) if full else {}
    made = [idle(rig, down).name, nod(rig, down).name, shake(rig, down).name]
    if full:
        made += [wave(rig, down).name, turn(rig, down).name]
        ok = ok_sign(rig, down)
        made += [ok.name] if ok else []
    _rest(rig)
    return made
