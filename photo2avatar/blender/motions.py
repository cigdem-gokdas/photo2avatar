"""Our own motions, written into the avatar's GLB as glTF animations (runs inside Blender, after assemble.py
has made the A-pose the rest pose).

Poses are given as world directions (Blender frame: z up, the avatar faces -y, its right side is -x) and
solved into local bone rotations here, so they fit every avatar's proportions. Only the bones a motion
needs get tracks: the player keeps the rest going underneath (idle, eyes, the other arm).

    idle  (4 s loop)  breathing and a slight sway, for players without their own idle; full bodies
                      also lower their arms from the A-pose to hang beside the body
    wave  (3.5 s)     full body: the right hand up, palm forward, waving
    turn  (4 s)       full body: a full turn in place on eight steps, pivoting on the planted foot
    nod   (1.5 s)     yes: two nods
    shake (1.5 s)     no: the head turns side to side
    ok    (3 s)       full body: the right hand up, thumb and index finger in a ring
    handup, thumbsup, shrug, namaste  (3 s)   full body: held gestures
    walk  (1 s loop)  full body: one stride on the spot; the planted foot goes back evenly, so a player that moves the
                      avatar at the foot's speed sees no sliding
    tap   (1.7 s)     full body: the right index finger touches something in front of the shoulder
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


def _palm(side, direction, across):
    """Where the palm faces for a hand along `direction` with its thumb side towards `across`."""
    n = across.cross(direction) if side == "Right" else direction.cross(across)
    return n.normalized()


def _curl_sign(rig, side) -> float:
    """The sign of a turn about the knuckle line that bends this hand's fingers to its palm."""
    b = rig.data.bones
    tip, across = side + "HandMiddle4", _across(rig, side)
    d = b[side + "HandMiddle1"].head_local - b[side + "Hand"].head_local
    rest = b[tip].head_local.copy()
    bent = solve(rig, {f"{side}HandMiddle1": ("curl", side + "Hand", 0.8, across.normalized())})
    moved = _posed_heads(rig, bent, [tip])[tip] - rig.matrix_world @ rest
    return 1.0 if moved.dot(_palm(side, d, across)) > 0 else -1.0


def _fingers(rig, side, sign, angles: dict) -> dict:
    """Targets that bend fingers by the given angles (radians per joint), each square to its own direction."""
    b, t = rig.data.bones, {}
    across = _across(rig, side)
    palm = _palm(side, b[side + "HandMiddle1"].head_local - b[side + "Hand"].head_local, across)
    for finger, joints in angles.items():
        parent = side + "Hand"
        first = b.get(f"{side}Hand{finger}1")
        if first is None:
            continue
        axis = palm.cross(first.tail_local - first.head_local).normalized()
        axis *= 1.0 if axis.dot(across) > 0 else -1.0
        for j, a in enumerate(joints, 1):
            bone = f"{side}Hand{finger}{j}"
            if bone in rig.data.bones:
                t[bone] = ("curl", parent, sign * a, axis)
                parent = bone
    return t


FINGERS = ("Index", "Middle", "Ring", "Pinky")
FIST_DEPTH = 0.26        # of the palm's length: how far before the knuckles' own depth the tips of a fist rest


def _fist(rig, side) -> dict:
    """Finger angles of a closed fist on this hand: the tips lie on the palm, neither in the air nor through it."""
    b, out = rig.data.bones, {}
    across, wrist = _across(rig, side), b[side + "Hand"].head_local
    along = b[side + "HandMiddle1"].head_local - wrist
    palm = _palm(side, along, across)
    for finger in FINGERS:
        p = [b[f"{side}Hand{finger}{j}"].head_local for j in (1, 2, 3, 4)]
        axis = palm.cross(p[1] - p[0]).normalized()
        if (Matrix.Rotation(0.5, 3, axis) @ (p[1] - p[0])).dot(palm) < 0:
            axis = -axis
        best = None
        for a1 in (1.1, 1.2, 1.3, 1.4, 1.5):
            for a2 in (1.2, 1.35, 1.5, 1.65, 1.8):
                for a3 in (0.3, 0.5, 0.7, 0.9, 1.1):
                    at, turn, depth = p[0].copy(), 0.0, []
                    for j, a in enumerate((a1, a2, a3)):
                        turn += a
                        at += Matrix.Rotation(turn, 3, axis) @ (p[j + 1] - p[j])
                        depth.append((at - p[0]).dot(palm) / along.length)
                    off = abs(depth[2] - FIST_DEPTH) + max(0.0, FIST_DEPTH - depth[1])
                    off += 0.04 * (abs(a1 - 1.45) + abs(a2 - 1.65) + abs(a3 - 0.8))
                    if best is None or off < best[0]:
                        best = (off, (a1, a2, a3))
        out[finger] = best[1]
    return out


def _reach(rig, side, wrist, elbow_to) -> tuple:
    """Directions of upper arm and forearm that bring the wrist to a point, the elbow towards `elbow_to`."""
    b = rig.data.bones
    sh = b[side + "Arm"].head_local
    l1 = (b[side + "ForeArm"].head_local - sh).length
    l2 = (b[side + "Hand"].head_local - b[side + "ForeArm"].head_local).length
    v = wrist - sh
    d = min(v.length, 0.98 * (l1 + l2))
    v.normalize()
    along = (d * d + l1 * l1 - l2 * l2) / (2 * d)
    out = (elbow_to - v * elbow_to.dot(v)).normalized()
    elbow = sh + v * along + out * math.sqrt(max(l1 * l1 - along * along, 0.0))
    return elbow - sh, sh + v * d - elbow


def _held(rig, name, pose: dict, half: dict, down, hold=42):
    """One gesture: from the hanging arms over `half` to `pose`, held with a little life in it, and back."""
    down = down or {}
    names = set(pose) | set(half)
    still = {k: q for k, q in down.items() if k not in names}
    rest = {n: down.get(n, Quaternion()) for n in names}
    alive = _blend(pose, rest | half, 0.05)
    end = 18 + hold
    return _key(rig, name, {0: rest | _hang(still, 0), 9: rest | half | _hang(still, 0.5), 18: pose | _hang(still, 1),
                            18 + hold // 2: alive | _hang(still, 0.3), end: pose | _hang(still, 1),
                            end + 10: rest | half | _hang(still, 0.5), end + 20: rest | _hang(still, 0)})


def hand_up(rig, down=None):
    """The right hand up beside the shoulder, palm to the front: a question, or "stop"."""
    medial, fore = Vector((1.0, 0.0, 0.0)), Vector((-0.05, -0.2, 1.0))
    pose = solve(rig, {"RightArm": ("aim", Vector((-0.62, -0.3, -0.5)), None), "RightForeArm": ("aim", fore, medial),
                       "RightHand": ("aim", Vector((0.0, -0.05, 1.0)), medial)})
    return _held(rig, "handup", pose, half_raised(rig), down)


def thumbs_up(rig, down=None):
    """The right fist in front of the chest, thumb up."""
    b, up = rig.data.bones, Vector((0.0, 0.0, 1.0))
    if "RightHandThumb1" not in b or "RightHandMiddle4" not in b:
        return None
    fore = Vector((0.5, -1.0, 0.45))
    t = {"RightArm": ("aim", Vector((-0.35, -0.3, -0.9)), None), "RightForeArm": ("aim", fore, up),
         "RightHand": ("aim", Vector((0.75, -0.8, 0.15)), up)}
    t |= _fingers(rig, "Right", _curl_sign(rig, "Right"), _fist(rig, "Right"))
    for j, d in ((1, (0.1, -0.35, 1.0)), (2, (0.0, -0.05, 1.0)), (3, (-0.05, 0.12, 1.0))):
        t[f"RightHandThumb{j}"] = ("aim", Vector(d), None)
    return _held(rig, "thumbsup", solve(rig, t), half_raised(rig), down)


def shrug(rig, down=None):
    """ "I don't know": shoulders up, forearms out, palms up, the head to one side."""
    b, t, half = rig.data.bones, {}, {}
    back = Vector((0.0, 1.0, 0.0))
    for side, sx in (("Left", 1.0), ("Right", -1.0)):
        fore = Vector((sx * 0.75, -0.75, 0.12))
        t |= {side + "Shoulder": ("rot", _ry(-sx * 0.16)),
              side + "Arm": ("aim", Vector((sx * 0.26, -0.05, -1.0)), None),
              side + "ForeArm": ("aim", fore, back + Vector((sx, 0, 0))),
              side + "Hand": ("aim", Vector((sx * 0.9, -0.6, 0.0)), back + Vector((sx, 0, 0)))}
        ahead = Vector((sx * 0.35, -0.9, -0.5))
        half |= {side + "Arm": ("aim", Vector((sx * 0.22, 0.0, -1.0)), None),
                 side + "ForeArm": ("aim", ahead, Vector((0, 0, 1))), side + "Hand": ("aim", ahead, Vector((0, 0, 1)))}
    if "Head" in b:
        t["Head"] = ("rot", _ry(0.1) @ _rx(-0.03))
    return _held(rig, "shrug", solve(rig, t), solve(rig, half), down, hold=26)


def namaste(rig, down=None):
    """Palms together in front of the chest, a small bow of the head."""
    b, up, back = rig.data.bones, Vector((0.0, 0.0, 1.0)), Vector((0.0, 1.0, 0.0))
    if "LeftHandMiddle1" not in b or "Spine2" not in b:
        return None
    hand = (b["LeftHandMiddle1"].head_local - b["LeftHand"].head_local).length
    z = b["LeftArm"].head_local.z - 1.35 * hand - 0.06
    near = [p.y for p in _body_points(rig) if abs(p.x) < 0.1 and z - 0.05 < p.z < z + 2 * hand]
    y = min(near, default=b["Spine2"].head_local.y - 0.12) - 0.65 * hand
    t, half = {}, {}
    for side, sx in (("Left", 1.0), ("Right", -1.0)):
        arm, fore = _reach(rig, side, Vector((sx * 0.2 * hand, y, z)), Vector((sx, 0.1, -0.55)))
        t |= {side + "Arm": ("aim", arm, None), side + "ForeArm": ("aim", fore, back),
              side + "Hand": ("aim", up + Vector((-sx * 0.04, 0, 0)), back)}
        for finger, lean in zip(FINGERS, (-0.05, 0.0, 0.05, 0.12), strict=True):     # straight and side by side
            for j in (1, 2, 3):
                t[f"{side}Hand{finger}{j}"] = ("aim", up + back * lean, back)
        for j, lean in ((1, 0.75), (2, 0.4), (3, 0.25)):                             # thumbs along the hands
            t[f"{side}HandThumb{j}"] = ("aim", up + back * lean, None)
        ahead = Vector((sx * 1.3 * hand, y - 0.5 * hand, z - 0.8 * hand))
        arm, fore = _reach(rig, side, ahead, Vector((sx, 0.1, -0.7)))
        turned = fore.normalized() + up * 0.6
        half |= {side + "Arm": ("aim", arm, None), side + "ForeArm": ("aim", fore, back + up),
                 side + "Hand": ("aim", turned, back + up)}
    if "Head" in b:
        t |= {"Neck": ("rot", _rx(0.06)), "Head": ("rot", _rx(0.16))}
    return _held(rig, "namaste", solve(rig, t), solve(rig, half), down)


STANCE = 0.6              # share of the stride a foot is on the floor
STRIDE = 0.52             # of the leg's length: how far the foot goes back meanwhile


def _leg(hip, knee, ankle, to) -> tuple:
    """Turns of thigh and shin about the x axis that bring the ankle to a point, the knee bending to the front."""
    a, b, v = knee - hip, ankle - knee, to - hip
    la, lb = math.hypot(a.y, a.z), math.hypot(b.y, b.z)
    d = min(math.hypot(v.y, v.z), 0.999 * (la + lb))
    inner = math.acos(max(-1.0, min(1.0, (la * la + d * d - lb * lb) / (2 * la * d))))
    outer = math.acos(max(-1.0, min(1.0, (lb * lb + d * d - la * la) / (2 * lb * d))))

    def angle(p):                                  # of a direction, 0 straight down, growing to the back
        return math.atan2(p.y, -p.z)

    return angle(v) - inner - angle(a), angle(v) + outer - angle(b)


def walk(rig, down=None):
    """One stride on the spot, the left foot first on the floor. The arms swing against the legs."""
    b, n = rig.data.bones, FPS
    if not all(s + k in b for s in ("Left", "Right") for k in ("UpLeg", "Leg", "Foot", "ToeBase")):
        return None
    hang = arms_down(rig)
    to_local = b["Hips"].matrix_local.to_3x3().inverted()
    leg = b["LeftUpLeg"].head_local.z - b["LeftFoot"].head_local.z
    reach = STRIDE * leg / 2
    frames = {}
    for f in range(0, n + 1, 2):
        t, swing = {}, math.cos(2 * math.pi * f / n)                     # 1: the left foot is in front
        low = -0.03 * leg - 0.012 * leg * math.cos(4 * math.pi * f / n)  # lowest when both feet are down
        for side, shift in (("Left", 0.0), ("Right", 0.5)):
            u = (f / n + shift) % 1.0
            if u < STANCE:
                k = u / STANCE
                y, up = -reach + 2 * reach * k, 0.0
                toe = -0.22 * max(0.0, 1 - k / 0.18) + 0.5 * max(0.0, (k - 0.7) / 0.3) ** 2  # heel first, off the toes
            else:
                k = (u - STANCE) / (1 - STANCE)
                y, up = reach - 2 * reach * (k * k * (3 - 2 * k)), 0.07 * leg * math.sin(math.pi * k)
                toe = 0.5 * (1 - k) ** 2 - 0.22 * k ** 2
            hip, knee, foot = (b[side + p].head_local for p in ("UpLeg", "Leg", "Foot"))
            ball = (b[side + "ToeBase"].head_local - foot) if toe > 0 else Vector((0, 0.05, 0))    # what stays down
            lift = ball - _rx(toe) @ ball
            to = foot + Vector((0, y + lift.y, up + lift.z - low))
            thigh, shin = _leg(hip, knee, foot, to)
            t |= {side + k: ("rot", _rx(a)) for k, a in (("UpLeg", thigh), ("Leg", shin), ("Foot", toe))}
            back = (swing if side == "Left" else -swing) * 0.32          # an arm goes back when its leg is in front
            for k, extra in (("Arm", 0.0), ("ForeArm", -0.18), ("Hand", -0.18)):
                if side + k in hang:
                    _, d, across = hang[side + k]
                    R = _rx(back + extra)
                    t[side + k] = ("aim", R @ d, R @ across if across else None)
        for name, a in (("Spine1", 0.05), ("Spine2", 0.09), ("Neck", 0.03), ("Head", 0.0)):
            if name in b:                                                # the chest turns with the arms
                t[name] = ("rot", _rz(-a * swing))
        pose = solve(rig, t)
        pose["loc:Hips"] = to_local @ Vector((0.0, 0.0, low))
        frames[f] = pose
    return _key(rig, "walk", frames)


def tap(rig, down=None):
    """The right index finger touches something in front of the shoulder and comes back."""
    b, medial = rig.data.bones, Vector((1.0, 0.0, 0.0))
    if "RightHandIndex1" not in b or "RightHandMiddle4" not in b:
        return None
    sh = b["RightArm"].head_local
    arm = (b["RightForeArm"].head_local - sh).length + (b["RightHand"].head_local - b["RightForeArm"].head_local).length
    fist, sign, ahead = _fist(rig, "Right"), _curl_sign(rig, "Right"), Vector((0.08, -1.0, 0.05))

    def reach(share):
        to = sh + Vector((0.12, -1.0, -0.06)).normalized() * share * arm
        up, fore = _reach(rig, "Right", to, Vector((-0.5, 0.0, -1.0)))
        t = {"RightArm": ("aim", up, None), "RightForeArm": ("aim", fore, medial), "RightHand": ("aim", ahead, medial)}
        t |= _fingers(rig, "Right", sign, fist | {"Index": (0.05, 0.05, 0.03)})
        return solve(rig, t)

    near, far = reach(0.72), reach(0.92)
    down = down or {}
    rest = {k: down.get(k, Quaternion()) for k in near}
    still = {k: q for k, q in down.items() if k not in near}
    half = rest | half_raised(rig)
    return _key(rig, "tap", {0: rest | _hang(still, 0), 7: half | _hang(still, 0.4), 14: near | _hang(still, 1),
                             18: far | _hang(still, 1), 22: far | _hang(still, 0.9), 27: near | _hang(still, 0.6),
                             34: half | _hang(still, 0.3), 42: rest | _hang(still, 0)})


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
    palm = _palm("Right", up, across)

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

    def thumb(a1, lift, a2):
        """a1 swings the thumb in the palm's plane, lift brings it before the palm, a2 bends it."""
        t, parent = {}, "RightHand"
        out = Matrix.Rotation(a1, 3, palm) @ (b["RightHandThumb2"].head_local - b["RightHandThumb1"].head_local)
        swing = Matrix.Rotation(lift, 3, out.cross(palm).normalized()) @ Matrix.Rotation(a1, 3, palm)
        axis, angle = swing.to_quaternion().to_axis_angle()
        for j, (ax, a) in enumerate(((axis, angle), (across, a2), (across, 0.6 * a2)), 1):
            bone = f"RightHandThumb{j}"
            if bone in b:
                t[bone] = ("curl", parent, a, ax)
                parent = bone
        return t

    # the sign that bends the index finger forward, to the palm side
    probe = {s_: _posed_heads(rig, solve(rig, arm | fingers(s_, (0.8, 0.8, 0.5))), ["RightHandIndex4"])
             for s_ in (1.0, -1.0)}
    sign = min(probe, key=lambda s_: probe[s_]["RightHandIndex4"].y)
    touch = 0.09 * (b["RightHandMiddle1"].head_local - b["RightHand"].head_local).length    # the pads' thickness

    def gap(x):
        k, *turns = x
        h = _posed_heads(rig, solve(rig, arm | fingers(sign, (0.7 * k, 0.85 * k, 0.65 * k)) | thumb(*turns)),
                         ["RightHandThumb4", "RightHandIndex4"])
        return abs((h["RightHandThumb4"] - h["RightHandIndex4"]).length - touch) + 0.002 * sum(map(abs, turns))

    # how far the index finger bends and the thumb's three turns: a coarse look, then down the slope
    best = min((gap(x), x) for x in ((k, a1, 0.3, a2) for k in (0.9, 1.2) for a1 in (-0.6, 0.0, 0.6)
                                     for a2 in (-0.6, 0.0, 0.6)))
    for step in (0.3, 0.15, 0.08, 0.04):
        for _ in range(3):
            for i in range(4):
                for way in (-step, step):
                    x = tuple(v + way * (0.5 if i == 0 else 1.0) * (n == i) for n, v in enumerate(best[1]))
                    if 0.7 <= x[0] <= 1.6 and abs(x[1]) <= 0.8 and 0 <= x[2] <= 1.0 and abs(x[3]) <= 1.0:
                        best = min(best, (gap(x), x))
    k, *turns = best[1]
    sign_pose = solve(rig, arm | fingers(sign, (0.7 * k, 0.85 * k, 0.65 * k)) | thumb(*turns))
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
        made += [a.name for a in (f(rig, down) for f in (hand_up, thumbs_up, shrug, namaste, walk, tap)) if a]
    _rest(rig)
    return made
