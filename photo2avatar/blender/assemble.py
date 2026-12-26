"""Turn the fitted template + the statue's hair/clothes shell into a talking GLB.

    blender -b template.blend -P assemble.py -- params.json

params.json (paths and numbers written by photo2avatar.rig): fit (npz with fitted vertices, shape key
deltas and bone positions in glTF coordinates), keep (body vertices to keep), head_texture, eye_texture,
shell (glb), weights (bone heights for the shell), out (glb).
"""

import importlib.util
import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skeleton  # noqa: E402  (our own, next to this file)
from limbs import Limbs  # noqa: E402

LIMBS = Limbs({}, None)     # limbs cut free before painting (main reads them)

TO_BLENDER = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)     # glTF (x, y, z) -> Blender (x, -z, y)


def b(P):
    return np.asarray(P, float) @ TO_BLENDER.T


def set_shape(o, verts, keys):
    me = o.data
    co = b(verts)
    me.vertices.foreach_set("co", co.ravel())
    sk = me.shape_keys
    if sk:
        sk.key_blocks[0].data.foreach_set("co", co.ravel())
        for kb, d in zip(sk.key_blocks[1:], keys, strict=True):
            kb.data.foreach_set("co", (co + b(d)).ravel())
    me.update()


def image(path):
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = "sRGB"
    return img


def skin_material(tex_path):
    m = bpy.data.materials.new("skin")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = image(tex_path)
    nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
    gloss(bsdf, *SKIN_GLOSS)
    return m


def sstep(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def shell_weights(P, w):
    """Head / Neck / Spine2 weights for hair and clothes from height and distance to the neck axis (glTF)."""
    y = P[:, 1]
    r = np.hypot(P[:, 0] - w["neck"][0], P[:, 2] - w["neck"][2])
    near = 1 - sstep(w["r0"], w["r1"], r)
    head = np.where(y >= w["chin_y"], 1.0, sstep(w["neck"][1], w["chin_y"], y) * near)
    neck = (1 - head) * sstep(w["spine2_y"], w["neck"][1], y) * near
    rest = 1 - head - neck
    if not w.get("trunk"):
        return {"Head": head, "Neck": neck, "Spine2": rest}
    # a statue that keeps its pose: everything from the hips down stands still, the trunk above breathes
    names, ys = zip(*w["trunk"], strict=True)
    at = np.interp(y, ys, np.arange(len(ys)))
    return {"Head": head, "Neck": neck} | {n: rest * np.maximum(1 - np.abs(at - i), 0) for i, n in enumerate(names)}


# bones the automatic weights leave out: fingers (the generated hands are mittens: they move with Hand),
# face and helper bones, toe ends
NO_HEAT = ("Hand", "Eye", "HeadTop_End", "Toe_End")


SKIN_GLOSS = (0.75, 0.18)       # roughness, specular: near the cloth's and hair's, or the seam to them shows
EYE_GLOSS = (0.2, 0.2)          # a small clear highlight; a broad one laid grey over dark irises


def gloss(bsdf, roughness, specular):
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = specular


def matte(o):
    """Cloth and hair without gloss: the statue's texture already holds the photo's highlights, and a viewer's
    rim light laid a white sheen over dark hair and clothes."""
    for m in o.data.materials:
        bsdf = m.node_tree.nodes.get("Principled BSDF") if m and m.use_nodes else None
        if bsdf:
            gloss(bsdf, 1.0, 0.1)


def import_shell(path, name, weld):
    """One mesh object from a GLB."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    for o in new:
        if o.type != "MESH":
            bpy.data.objects.remove(o)
    shell = meshes[0]
    if len(meshes) > 1:
        bpy.context.view_layer.objects.active = shell
        for o in bpy.context.scene.objects:
            o.select_set(o in meshes)
        bpy.ops.object.join()
    shell.name = shell.data.name = name
    bpy.context.view_layer.objects.active = shell
    for o in bpy.context.scene.objects:
        o.select_set(o is shell)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if weld:
        # glTF splits vertices along UV seams; bone heat needs one connected surface (UVs live on the
        # face corners in Blender, so welding loses nothing)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.remove_doubles(threshold=1e-6)
        bpy.ops.object.mode_set(mode="OBJECT")
    return shell


def from_nearest(weights, of, to):
    """Per-vertex weights of one mesh for another that lies along it."""
    from mathutils.kdtree import KDTree

    kd = KDTree(len(of.data.vertices))
    for v in of.data.vertices:
        kd.insert(v.co, v.index)
    kd.balance()
    j = [kd.find(v.co)[1] for v in to.data.vertices]
    return {bone: w[j] for bone, w in weights.items()}


def heat_weights(shell, rig, sides=("Left", "Right")):
    """Blender's automatic (bone heat) weights for the whole statue, as {bone: per-vertex array}; vertices
    the heat solve leaves empty copy their nearest weighted neighbour."""
    keep = {}
    for bone in rig.data.bones:
        keep[bone.name] = bone.use_deform
        nm = bone.name
        bone.use_deform = keep[nm] and not (any(t in nm for t in NO_HEAT) and not nm.endswith("Hand"))
    for o in bpy.context.scene.objects:
        o.select_set(o in (shell, rig))
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    for bone in rig.data.bones:
        bone.use_deform = keep[bone.name]
    n = len(shell.data.vertices)
    names = {g.index: g.name for g in shell.vertex_groups}
    W = {}
    for v in shell.data.vertices:
        for g in v.groups:
            if g.weight > 1e-4:
                W.setdefault(names[g.group], np.zeros(n))[v.index] = g.weight
    for g in list(shell.vertex_groups):
        shell.vertex_groups.remove(g)
    for m in list(shell.modifiers):
        shell.modifiers.remove(m)
    if not W:
        raise RuntimeError("bone heat found no weights: the statue's surface is broken")
    total = sum(W.values())
    empty = total < 1e-3
    if empty.any() and (~empty).any():
        from mathutils.kdtree import KDTree

        co = [v.co.copy() for v in shell.data.vertices]
        good = np.where(~empty)[0]
        kd = KDTree(len(good))
        for k, i in enumerate(good):
            kd.insert(co[i], k)
        kd.balance()
        for i in np.where(empty)[0]:
            j = good[kd.find(co[i])[1]]
            for w in W.values():
                w[i] = w[j]
        total = sum(W.values())
    print("HEAT", len(W), "bones,", int(empty.sum()), "vertices filled from neighbours")
    W = {k: w / np.maximum(total, 1e-6) for k, w in W.items()}
    co = np.array([v.co[:] for v in shell.data.vertices])
    W = limit_arms(W, co, rig, [s for s in sides if s not in LIMBS.tubes and s not in LIMBS.draped])
    if LIMBS.draped:
        W = drape(W, shell, co, rig)
    if LIMBS.tubes or LIMBS.legs:
        heads = {x.name: np.array(x.head_local) @ TO_BLENDER for x in rig.data.bones}
        W = LIMBS.weights(W, co @ TO_BLENDER, heads)
    return W


ARM_BONES = ("Arm", "ForeArm", "Hand")
DRAPE = 0.09         # m over which a cape passes from the arm under it to the body


def drape(W, shell, co, rig):
    """A cape or a wide coat follows the arm under it and hangs from the body beside it: the weights around the
    arms run into each other over DRAPE instead of changing within a finger's width."""
    e = np.array([x.vertices[:] for x in shell.data.edges])
    n = len(co)
    count = np.maximum(np.bincount(e.ravel(), minlength=n), 1)

    def spread(w):
        return (np.bincount(e[:, 0], w[e[:, 1]], n) + np.bincount(e[:, 1], w[e[:, 0]], n)) / count

    step = float(np.median(np.linalg.norm(co[e[:, 0]] - co[e[:, 1]], axis=1)))
    rounds = int(min((DRAPE / max(step, 1e-3)) ** 2, 600))
    near = np.zeros(n)                                       # how much of this is the arms' business
    for side in LIMBS.draped:
        for part in ARM_BONES:
            near = np.maximum(near, (W.get(side + part, np.zeros(n)) > 0.02).astype(float))
    for _ in range(rounds // 4):
        near = np.maximum(near, spread(near))
    near *= sstep(0.0, 0.04, rig.data.bones["Neck"].head_local.z - co[:, 2])
    soft = {k: w.copy() for k, w in W.items()}
    for k in soft:
        for _ in range(rounds):
            soft[k] = soft[k] * (1 - 0.5 * near) + 0.5 * near * spread(soft[k])
    print("DRAPE", LIMBS.draped, rounds, "rounds")
    return soft


ARM_RADIUS = 0.32    # limb radius / bone length, generous for sleeves (upper arm ~9 cm on 28 cm)


def _segment_distance(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def limit_arms(W, co, rig, sides=("Left", "Right")):
    """Keep arm weights inside each arm bone's own capsule. Heat spreads through every connection, so where a
    hand rests on a skirt or a hip, the skirt took hand weights and was dragged along when the arms turned to
    the A-pose. Radius per bone from its length (the weights themselves are what went wrong, so they cannot
    say how thick the arm is); weight beyond 1-1.5 radii goes to the vertex's other (torso, leg) bones, or to
    Hips."""
    n = len(co)
    moved = np.zeros(n)
    for side in sides:                       # only arms placed on the photo's joints
        for part in ARM_BONES:
            name = side + part
            if name not in W:
                continue
            bone = rig.data.bones[name]
            a, b_ = np.array(bone.head_local), np.array(bone.tail_local)
            r = ARM_RADIUS * float(np.linalg.norm(b_ - a))
            if part == "Hand":                       # the bone ends at the knuckles: size it from the forearm
                fa = rig.data.bones[side + "ForeArm"]
                n_fa = float(np.linalg.norm(np.array(fa.tail_local) - np.array(fa.head_local)))
                b_ = a + (b_ - a) / max(float(np.linalg.norm(b_ - a)), 1e-6) * 0.75 * n_fa
                r = 0.22 * n_fa
            d = _segment_distance(co, a, b_)
            keep = 1 - sstep(r, 1.5 * r, d)
            cut = W[name] * (1 - keep)
            W[name] = W[name] * keep
            moved += cut
    if moved.max() <= 1e-6:
        return W
    other = [k for k in W if not any(k.endswith(p) for p in ARM_BONES) and "Shoulder" not in k]
    rest = sum(W[k] for k in other) if other else np.zeros(n)
    for k in other:
        W[k] = W[k] + moved * np.where(rest > 1e-6, W[k] / np.maximum(rest, 1e-6), 0.0)
    W.setdefault("Hips", np.zeros(n))
    W["Hips"] = W["Hips"] + np.where(rest > 1e-6, 0.0, moved)
    print("ARMS", round(float((moved > 0.05).mean()) * 100, 1), "% of vertices left the arms")
    return W


def aim(rig, bone, direction):
    """Rotate a pose bone about its head so it points along an armature-space direction."""
    from mathutils import Matrix, Vector

    pb = rig.pose.bones[bone]
    M = pb.matrix.copy()
    head = M.translation.copy()
    cur = (pb.tail - pb.head).normalized()
    R = cur.rotation_difference(Vector(direction).normalized()).to_matrix().to_4x4()
    pb.matrix = Matrix.Translation(head) @ R @ Matrix.Translation(-head) @ M
    bpy.context.view_layer.update()


SKIRT_LEGS = 0.03     # m above a skirt's hem that the legs inside it are kept; higher up they are never seen
SKIRT_LINING = 0.02   # m behind the cloth up to which a surface is its lining and not a leg
SKIRT_TAPER = 0.35    # how far the legs' tops are drawn in towards the bone there
SKIRT_MIN = 0.25      # share of the thigh a garment must reach below the crotch, closed between the legs


def soften_skirt(shell, rig):
    """A skirt hangs from both legs. Bone heat splits it down the middle, one half to each thigh, so it creased
    and tore open when the legs crossed, and the statue's legs inside it came out through the cloth. Its weights
    now pass smoothly from one thigh to the other, and the legs end a little above its hem."""
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    legs = [rig.data.bones[s + "UpLeg"] for s in ("Left", "Right")]
    top = np.array([x.head_local[:] for x in legs])
    knee = np.array([x.tail_local[:] for x in legs])
    thigh = float(np.linalg.norm(knee - top, axis=1).mean())
    shin = [np.array(rig.data.bones[s + "Leg"].tail_local[:]) for s in ("Left", "Right")]
    me = shell.data
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    P = co.reshape(-1, 3)
    me.calc_loop_triangles()
    tree = BVHTree.FromPolygons([Vector(q) for q in P], [tuple(t.vertices) for t in me.loop_triangles])

    def axes(z):
        """Both legs' (x, y) at height z."""
        out = []
        for t, k, s in zip(top, knee, shin, strict=True):
            a, b_ = (t, k) if z > k[2] else (k, s)
            f = np.clip((a[2] - z) / max(a[2] - b_[2], 1e-6), 0, 1)
            out.append((a + f * (b_ - a))[:2])
        return np.array(out)

    # down from the hips: is there cloth in front of and behind the gap between the legs?
    z0 = float(top[:, 2].mean())
    hem = None
    low = min(s[2] for s in shin)
    if LIMBS.legs is not None:               # legs cut from each other are not cloth, however close they stand
        low = max(low, LIMBS.legs.top)
    for z in np.arange(z0 - 0.2 * thigh, low, -0.005):
        m = axes(z).mean(0)
        hits = [tree.ray_cast(Vector((m[0], m[1] + s * 0.5, z)), Vector((0, -s, 0)), 1.0)[0] for s in (-1, 1)]
        if hits[0] is None or hits[1] is None or hits[1][1] - hits[0][1] < 0.05:
            break
        hem = float(z)
    if hem is None or z0 - hem < (0.2 + SKIRT_MIN) * thigh:
        return
    groups = {g.index: g.name for g in shell.vertex_groups}
    W = {}
    for v in me.vertices:
        for g in v.groups:
            W.setdefault(groups[g.group], np.zeros(n))[v.index] = g.weight
    arm = sum((w for k, w in W.items() if any(t in k for t in ("Arm", "Hand", "Shoulder"))), np.zeros(n))
    zone = np.nonzero((P[:, 2] > hem - 0.01) & (P[:, 2] < z0) & (arm < 0.3))[0]
    # inside: more cloth further out, seen from the middle between the legs (an arm beside the skirt is not it)
    # and its lining, close behind the cloth, moves with it: with its old weights it came out at the sides
    inner, lining = np.zeros(n, bool), np.zeros(n, bool)
    for i in zone:
        d = Vector((*(P[i, :2] - axes(P[i, 2]).mean(0)), 0.0)).normalized()
        o = Vector(P[i]) + 0.002 * d
        loc, _, t, dist = tree.ray_cast(o, d, 0.12)
        if t is not None and arm[list(me.loop_triangles[t].vertices)].max() < 0.3:
            inner[i] = True
            lining[i] = dist < SKIRT_LINING
    cloth = zone[~inner[zone] | lining[zone]]
    names = [(s + "UpLeg", s + "Leg") for s in ("Left", "Right")]
    get = lambda k: W.get(k, np.zeros(n))[cloth]  # noqa: E731
    total = sum(get(k) for pair in names for k in pair)
    A = np.array([axes(z) for z in P[cloth, 2]])                         # (cloth, 2 legs, xy)
    ab = A[:, 0] - A[:, 1]
    t = ((P[cloth, :2] - A[:, 1]) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-9)
    left = sstep(-0.1, 1.1, t)
    f = 1 - sstep(z0 - 0.35 * thigh, z0 - 0.1 * thigh, P[cloth, 2])      # full below the crotch
    for (up, low), share in zip(names, (left, 1 - left), strict=True):
        for k, goal in ((up, total * share), (low, 0.0 * total)):
            g = shell.vertex_groups.get(k) or shell.vertex_groups.new(name=k)
            new = get(k) * (1 - f) + goal * f
            for i, w in zip(cloth, new, strict=True):
                g.add([int(i)], float(w), "REPLACE")
    # the legs' tops taper off inside the skirt, or a leg stepping forward comes through its front
    leg = zone[inner[zone] & ~lining[zone]]
    A = np.array([axes(z) for z in P[leg, 2]]).reshape(-1, 2, 2)
    own = A[np.arange(len(leg)), (np.linalg.norm(P[leg, None, :2] - A, axis=2)).argmin(1)]
    P[leg, :2] += (own - P[leg, :2]) * (SKIRT_TAPER * sstep(hem - 0.01, hem + SKIRT_LEGS, P[leg, 2]))[:, None]
    me.vertices.foreach_set("co", P.ravel())
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    doomed = [x for x in bm.faces if all(inner[v.index] and v.co.z > hem + SKIRT_LEGS for v in x.verts)]
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    bm.to_mesh(me)
    bm.free()
    me.update()
    print("SKIRT hem", round(hem, 3), "cloth", len(cloth), "inner", int(inner.sum()), "faces removed", len(doomed))


TORN = 2.5          # edge stretch from the photo pose to the A-pose that marks a torn contact
RIM_ROUNDS = 12     # smoothing of the rim a tear leaves
TORN_FACES = 12     # fewer stretched faces than this are a wrinkle, not a web: a patch would show more


def _edge_lengths(o):
    me = o.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    ev = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get("vertices", ev)
    co, ev = co.reshape(-1, 3), ev.reshape(-1, 2)
    return np.linalg.norm(co[ev[:, 0]] - co[ev[:, 1]], axis=1)


SHADE = "Shade"        # vertex colours of the patches; 1 everywhere else


def texture_of(o):
    """The object's base colour texture as (H, W, 3) linear light, bottom row first; None without one."""
    for m in o.data.materials:
        for node in m.node_tree.nodes if m and m.use_nodes else ():
            if node.type == "TEX_IMAGE" and node.image and node.image.size[0]:
                w, h = node.image.size
                px = np.empty(w * h * 4, np.float32)
                node.image.pixels.foreach_get(px)
                c = px.reshape(h, w, 4)[..., :3]
                return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return None


def fill_holes(bm, rim, tex=None):
    """Close the boundary loops a cut left (edges between `rim` vertices; the shell's own openings, such as
    the one the template head covers, stay open). Patches face the way their neighbours do. They have no place
    in the texture: a patch takes the UV of its brightest rim corner, and vertex colours (which darken the
    texture) bring every other corner to the colour it has beside the patch. In one flat colour a patch on a hip
    showed as a darker piece with a hard edge."""
    import bmesh

    rim = {v for v in rim if v.is_valid}
    edges = [e for e in bm.edges if e.is_boundary and e.verts[0] in rim and e.verts[1] in rim]
    if not edges:
        return []
    shade = bm.loops.layers.float_color.get(SHADE)
    if tex is not None and shade is None:    # before any loop is held on to: a new layer moves them in memory
        shade = bm.loops.layers.float_color.new(SHADE)
        for face in bm.faces:
            for loop in face.loops:
                loop[shade] = (1, 1, 1, 1)
        edges = [e for e in bm.edges if e.is_boundary and e.verts[0] in rim and e.verts[1] in rim]
    new = bmesh.ops.holes_fill(bm, edges=edges, sides=0)["faces"]
    fresh = set(new)
    for f in new:
        for e in f.edges:
            old = next((g for g in e.link_faces if g not in fresh), None)
            if old is None:
                continue
            a, b_ = e.verts
            def forward(face, a=a, b_=b_):
                return any(lp.vert is a and lp.link_loop_next.vert is b_ for lp in face.loops)
            if forward(f) == forward(old):   # neighbours wind a shared edge in opposite directions
                f.normal_flip()
            break
    uv = bm.loops.layers.uv.active
    if uv is not None:                       # one rim UV per patch: rim loops lie on different UV islands
        for f in new:
            near = [next((lp for lp in loop.vert.link_loops if lp.face not in fresh), None) for loop in f.loops]
            known = [lp for lp in near if lp is not None]
            if not known:
                continue
            if tex is None:
                pick = known[len(known) // 2][uv].uv.copy()
            else:
                H, W = tex.shape[:2]
                rgb = np.array([tex[int(lp[uv].uv.y * H) % H, int(lp[uv].uv.x * W) % W] for lp in known])
                best = int(rgb.sum(1).argmax())
                pick = known[best][uv].uv.copy()
                worn = np.array([lp[shade][:3] for lp in known])           # the neighbour can be a patch itself
                share = dict(zip(known, (rgb * worn / np.maximum(rgb[best], 1e-4)).clip(0, 1), strict=True))
                for loop, lp in zip(f.loops, near, strict=True):
                    loop[shade] = (*(share[lp] if lp is not None else (1, 1, 1)), 1)
            for loop in f.loops:
                loop[uv].uv = pick
    return new


def _hand_capsule(rig, side):
    """(wrist, unit direction to the fingers, length, radius) of a hand, sized from the forearm (the hand bone
    itself ends at the knuckles)."""
    from mathutils import Vector

    h, fa = rig.data.bones[side + "Hand"], rig.data.bones[side + "ForeArm"]
    n_fa = (fa.tail_local - fa.head_local).length
    d = (h.tail_local - h.head_local).normalized()
    return np.array(h.head_local), np.array(d), 0.75 * n_fa, 0.22 * n_fa, Vector(h.head_local)


def plane_cut(bm, near, co, no):
    """Slice the faces whose vertices all satisfy `near` along a plane, so that what is removed beyond it
    leaves a straight edge and not the zigzag of the mesh's own triangles."""
    import bmesh
    from mathutils import Vector

    faces = [f for f in bm.faces if all(near[v.index] for v in f.verts)]
    edges = {e for f in faces for e in f.edges}
    verts = {v for f in faces for v in f.verts}
    bmesh.ops.bisect_plane(bm, geom=[*verts, *edges, *faces], dist=1e-5, plane_co=Vector(co), plane_no=Vector(no))
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()


HAND_CUT_START = 0.01    # m past the wrist: the statue's arm end overlaps the template hand's wrist stub
RIM_SLIDE = 0.012        # m, a little over the statue's edge length


def _near_hands(rig, P, scale, sides):
    """Per point: inside some hand's capsule grown by `scale`."""
    out = np.zeros(len(P), bool)
    for side in sides:
        a, d, L, r, _ = _hand_capsule(rig, side)
        if side in LIMBS.tubes:              # the hand's own shape is known: the cloth it lay on stays whole
            out |= LIMBS.in_hand(side, P @ TO_BLENDER, a @ TO_BLENDER, HAND_CUT_START, (scale - 1.15) * r)
            continue
        q = P - a
        t = q @ d
        out |= (t > HAND_CUT_START - (scale - 1.15) * r) & (t < L + 0.03 + (scale - 1.15) * r) & (
            np.linalg.norm(q - t[:, None] * d, axis=1) < scale * r)
    return out


def cut_hands(shell, rig, sides):
    """Remove the statue's hands (image-to-3D hands are mittens, often fused with a hip or skirt): the
    template's hands, with fingers, take their place after the re-pose. Loose bits left near a hand go too.
    (The post stage already kept the photo's hands out of the texture.)"""
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(shell.data)
    P = np.array([v.co[:] for v in bm.verts])
    gone = _near_hands(rig, P, 1.15, sides)
    doomed = [v for v, g in zip(bm.verts, gone, strict=True) if g]
    rim = {e.other_vert(v) for v in doomed for e in v.link_edges} - set(doomed)
    bmesh.ops.delete(bm, geom=doomed, context="VERTS")
    bm.verts.ensure_lookup_table()
    loose = []                                   # islands that lie wholly near a hand
    seen = set()
    for v in bm.verts:
        if v.index in seen:
            continue
        stack, comp = [v], []
        seen.add(v.index)
        while stack:
            x = stack.pop()
            comp.append(x)
            for e in x.link_edges:
                y = e.other_vert(x)
                if y.index not in seen:
                    seen.add(y.index)
                    stack.append(y)
        if len(comp) < 2000 and _near_hands(rig, np.array([c.co[:] for c in comp]), 3.0, sides).all():
            loose += comp
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    # a straight edge: the arm's rim slides along the arm onto the cut's plane. (Slicing the triangles there
    # instead leaves slivers, on which the bone heat solve fails for the whole body.)
    rim -= set(loose)
    for side in sides:
        a, d, _, r, _ = _hand_capsule(rig, side)
        for v in rim:
            q = np.array(v.co[:]) - a
            t = float(q @ d)
            if abs(t - HAND_CUT_START) < RIM_SLIDE and np.linalg.norm(q - t * d) < 1.15 * r:
                v.co = a + q + (HAND_CUT_START - t) * d
    fill_holes(bm, rim, texture_of(shell))
    bm.to_mesh(shell.data)
    bm.free()
    shell.data.update()
    print("HANDS cut", int(gone.sum()), "statue vertices,", len(loose), "loose")


def template_hands(body, rig, sides):
    """A copy of the template's hands (before the face fit moves the body), with their weights and the
    template's UVs, and each hand's joints, to place them later."""
    names = {g.index: g.name for g in body.vertex_groups}
    hand_w = np.zeros(len(body.data.vertices))
    for v in body.data.vertices:
        hand_w[v.index] = sum(g.weight for g in v.groups
                              if names[g.group].startswith(tuple(sd + "Hand" for sd in sides)))
    o = body.copy()
    o.data = body.data.copy()
    o.name = o.data.name = "hands"
    bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.objects.active = o
    for x in bpy.context.scene.objects:
        x.select_set(x is o)
    o.shape_key_clear()
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    for v in o.data.vertices:
        v.select = hand_w[v.index] < 0.15     # with a short stub of wrist, overlapping the statue's cut
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.delete(type="VERT")
    bpy.ops.object.mode_set(mode="OBJECT")
    for uv in [u for u in o.data.uv_layers if u.name != "UVMap"]:
        o.data.uv_layers.remove(uv)
    o.data.materials.clear()
    ref = {s: hand_joints(rig, s) for s in sides}
    return o, ref


WRIST_BLEND = 0.035   # m past the cut over which the hand goes from the arm's cross-section to its own


def match_wrist(o, shell, rig, side, sx):
    """Give the template hand's wrist the outline of the statue's arm where it was cut, so that the two meet
    without a step; the stub inside the arm stays a little under its surface."""
    a, d, _, r, _ = _hand_capsule(rig, side)
    P = np.array([v.co[:] for v in shell.data.vertices])
    t = (P - a) @ d
    ring = P[(np.abs(t - HAND_CUT_START) < 0.006) & (np.linalg.norm(P - a - t[:, None] * d, axis=1) < 1.3 * r)]
    if len(ring) < 8:
        return
    u = np.cross(d, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(d, u)
    c = np.array([(ring - a) @ u, (ring - a) @ w])
    c = (c.max(1) + c.min(1)) / 2
    x, y = (ring - a) @ u - c[0], (ring - a) @ w - c[1]
    ang = np.arctan2(y, x)
    grid = np.linspace(-np.pi, np.pi, 24, endpoint=False)
    # outline by angle: the outermost ring points near each direction (the cut's cap lies inside)
    gap = np.abs((ang[None] - grid[:, None] + np.pi) % (2 * np.pi) - np.pi)
    outline = np.array([np.hypot(x, y)[g < 0.2].max() if (g < 0.2).any() else np.nan for g in gap])
    if np.isnan(outline).mean() > 0.3:
        return
    ok = ~np.isnan(outline)
    outline = np.interp(grid, grid[ok], outline[ok], period=2 * np.pi)
    for v in o.data.vertices:
        if v.co.x * sx <= 0:
            continue
        q = np.array(v.co[:]) - a
        s = float(q @ d)
        f = 1 - float(sstep(HAND_CUT_START, HAND_CUT_START + WRIST_BLEND, s))
        if f <= 0:
            continue
        px, py = q @ u - c[0] * f, q @ w - c[1] * f
        rad = float(np.hypot(px, py))
        if rad < 1e-6:
            continue
        goal = float(np.interp(np.arctan2(py, px), grid, outline, period=2 * np.pi))
        goal *= 1 - 0.25 * float(sstep(HAND_CUT_START, HAND_CUT_START - 0.01, s)) if s < HAND_CUT_START else 1.0
        k = 1 + f * (goal / rad - 1)
        v.co = a + s * d + (px * k + c[0] * f) * u + (py * k + c[1] * f) * w


TAPER = (0.055, 0.004)    # m above the wrist: over this stretch a bare arm takes on the hand's own outline
UNDER = 0.012             # m the arm runs on inside the hand's stub


def _outline(q, grid, pct):
    """Centre of a ring of 2D points and its radius in each direction of `grid`."""
    c = (np.percentile(q, 97, axis=0) + np.percentile(q, 3, axis=0)) / 2
    ang, rad = np.arctan2(*(q - c).T[::-1]), np.linalg.norm(q - c, axis=1)
    gap = np.abs((ang[None] - grid[:, None] + np.pi) % (2 * np.pi) - np.pi)
    out = np.array([np.percentile(rad[g < 0.35], pct) if (g < 0.35).sum() > 1 else np.nan for g in gap])
    ok = np.isfinite(out)
    return (c, np.interp(grid, grid[ok], out[ok], period=2 * np.pi)) if ok.sum() > len(grid) * 0.6 else None


def join_wrist(o, shell, rig, side, sx):
    """A bare arm runs into the template hand without a step: the statue's arm flares where its own hand began or
    touched the hip, so its last centimetres are rebuilt, from the arm's outline above to the hand's at the wrist,
    and the end tucks in just under the hand. False if there is too little arm to measure."""
    fa, h = rig.data.bones[side + "ForeArm"], rig.data.bones[side + "Hand"]
    a = np.array(h.head_local)
    d = a - np.array(fa.head_local)
    d /= np.linalg.norm(d)
    u = np.cross(d, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(d, u)

    def frame(ob):
        X = np.array([v.co[:] for v in ob.data.vertices]) - a
        return X @ d, np.c_[X @ u, X @ w]

    grid = np.linspace(-np.pi, np.pi, 24, endpoint=False)
    t, q = frame(o)
    mine = np.array([v.co.x * sx > 0 for v in o.data.vertices])
    first = t[mine].min()
    ring = mine & (t < first + 0.014)
    ts, qs = frame(shell)
    near = np.linalg.norm(qs, axis=1) < 0.065
    arm = near & (ts > -TAPER[0] - 0.012) & (ts < -TAPER[0] + 0.004)
    if ring.sum() < 10 or arm.sum() < 12:
        return False
    to, at = _outline(q[ring], grid, 60), _outline(qs[arm], grid, 70)
    if to is None or at is None:
        return False
    edge = np.percentile(t[ring], 60)              # the stub's own edge is a little slanted
    move = (np.linalg.norm(qs, axis=1) < 0.12) & (ts > -TAPER[0]) & (ts < 0.08)      # torn scraps as well
    end = max(float(np.percentile(ts[move & near], 98)), -0.01)
    for i in np.nonzero(move)[0]:
        x = float(ts[i])
        if x > -0.03:                              # long or short, the arm ends just inside the hand
            x = -0.03 + (min(x, end) + 0.03) / (end + 0.03) * (edge + UNDER + 0.03)
        f = float(sstep(-TAPER[0], -TAPER[1], x))
        c = (1 - f) * at[0] + f * to[0]
        v = qs[i] - c
        rad, ang = float(np.linalg.norm(v)), float(np.arctan2(v[1], v[0]))
        goal = (1 - f) * np.interp(ang, grid, at[1], period=2 * np.pi)
        goal += f * np.interp(ang, grid, to[1], period=2 * np.pi)
        goal *= 1 - 0.02 * f - 0.15 * float(sstep(edge, edge + UNDER, x))
        k = goal / max(rad, 1e-6) if rad > 0.55 * goal else 0.7        # the cap over the end stays inside
        k = 1 + float(sstep(-TAPER[0], -TAPER[0] + 0.012, x)) * (k - 1)
        p = c + v * k
        shell.data.vertices[int(i)].co = a + x * d + p[0] * u + p[1] * w
    shell.data.update()
    return True


CRUMB = 0.05              # m: a loose piece on an arm smaller than this is left over from a cut


def drop_crumbs(shell, rig):
    """Remove small loose pieces beside the arms: scraps of a cut that floated in the air when an arm rose."""
    import bmesh

    arms = {g.index for g in shell.vertex_groups if any(k in g.name for k in ("Arm", "Hand"))}
    bm = bmesh.new()
    bm.from_mesh(shell.data)
    layer = bm.verts.layers.deform.verify()
    seen, drop = set(), []
    for v in bm.verts:
        if v in seen:
            continue
        piece, todo = [], [v]
        seen.add(v)
        while todo:
            x = todo.pop()
            piece.append(x)
            for e in x.link_edges:
                y = e.other_vert(x)
                if y not in seen:
                    seen.add(y)
                    todo.append(y)
        P = np.array([x.co[:] for x in piece])
        if np.linalg.norm(np.ptp(P, 0)) < CRUMB and np.mean(
                [sum(w for g, w in x[layer].items() if g in arms) for x in piece]) > 0.3:
            drop += piece
    if drop:
        print("CRUMBS", len(drop), "points removed")
        bmesh.ops.delete(bm, geom=drop, context="VERTS")
        bm.to_mesh(shell.data)
    bm.free()


def hand_joints(rig, side):
    """The wrist and every finger joint of one hand (rest pose)."""
    return {n.name: np.array(n.head_local) for n in rig.data.bones if n.name.startswith(side + "Hand")}


def onto(A, B):
    """Scale k, rotation R and shift t that bring the points A onto B (least squares): k * A @ R.T + t."""
    a, b_ = A.mean(0), B.mean(0)
    U, D, Vt = np.linalg.svd((B - b_).T @ (A - a))
    S = np.array([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = (U * S) @ Vt
    k = float((D * S).sum() / ((A - a) ** 2).sum())
    return k, R, b_ - k * R @ a


def place_hands(o, rig, ref, tex_path, shell, bare=False):
    """Move each template hand onto this rig's finger joints (rest pose), so that the fingers bend at their
    knuckles. (Going by the hand bone's own axes left the mesh turned about it, the bones beside the fingers.)"""

    for side, sx in (("Left", 1), ("Right", -1)):
        if side not in ref:
            continue
        now = hand_joints(rig, side)
        k, R, shift = onto(np.array([ref[side][n] for n in now]), np.array(list(now.values())))
        for v in o.data.vertices:
            if v.co.x * sx > 0:
                v.co = k * R @ np.array(v.co[:]) + shift
        if not (bare and join_wrist(o, shell, rig, side, sx)):
            match_wrist(o, shell, rig, side, sx)         # a cuff: the hand's stub fills it
    o.data.update()
    m = bpy.data.materials.new("hands")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = image(tex_path)
    nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.8     # as the statue's material, so hands match the arms
    o.data.materials.append(m)
    o.parent = rig
    for mod in list(o.modifiers):
        o.modifiers.remove(mod)
    o.modifiers.new("Armature", "ARMATURE").object = rig


SHOE_TUCK = 0.012     # m: the statue's leg ends this far below the lowest point of the shoe's opening
FOOT_REACH = 0.11     # m around the foot (heel to toes) where the statue's feet are cut
WIDE_LEG = 0.13       # m from front to back: a leg deeper than this above the shoe is a wide trouser leg
HEM_CLEAR = 0.004     # m between such a leg's hem and the shoe under it ...
HEM_BAND = 0.012      # ... looked at this far to either side of the hem's front


def template_feet(rig):
    """Each foot bone's rest matrix and length on the template, to move the shoes onto the fitted bones."""
    return {s: (rig.data.bones[s + "Foot"].matrix_local.copy(), rig.data.bones[s + "Foot"].length)
            for s in ("Left", "Right")}


def make_shoes(rig, ref, spec, floor):
    """The template shoe (photo2avatar.rig.shoes, template space) on this rig's foot bones (rest pose), scaled
    with the foot, soles on the floor. Returns the object and, per side, the height of its opening's lowest
    point."""
    import bmesh
    from mathutils import Matrix

    d = np.load(spec["mesh"])
    V, F, uv = b(d["verts"]), d["tris"], d["uv"]
    left = d["verts"][:, 0] > 0
    for side, m in (("Left", left), ("Right", ~left)):
        M0, n0 = ref[side]
        bone = rig.data.bones[side + "Foot"]
        M = np.array(bone.matrix_local @ Matrix.Scale(bone.length / max(n0, 1e-6), 4) @ M0.inverted())
        V[m] = V[m] @ M[:3, :3].T + M[:3, 3]
        V[m, 2] += floor - V[m, 2].min()
    me = bpy.data.meshes.new("shoes")
    me.from_pydata([tuple(v) for v in V], [], [tuple(int(i) for i in f) for f in F])
    layer = me.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", uv.reshape(-1).astype(np.float32))
    for poly in me.polygons:
        poly.use_smooth = True
    me.update()
    o = bpy.data.objects.new("shoes", me)
    bpy.context.scene.collection.objects.link(o)
    for name, w in zip(d["bones"], d["weights"], strict=True):
        g = o.vertex_groups.new(name=str(name))
        for i in np.nonzero(w > 1e-4)[0]:
            g.add([int(i)], float(w[i]), "REPLACE")
    m = bpy.data.materials.new("shoes")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = image(spec["texture"])
    nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.7
    me.materials.append(m)
    o.parent = rig
    o.modifiers.new("Armature", "ARMATURE").object = rig
    bm = bmesh.new()
    bm.from_mesh(me)
    rim = [v.co for e in bm.edges if e.is_boundary for v in e.verts]
    bm.free()
    opening = {}
    for side, sx in (("Left", 1), ("Right", -1)):
        zs = [c.z for c in rim if c.x * sx > 0]
        opening[side] = min(zs) if zs else float(V[(V[:, 0] * sx > 0), 2].max())
    print("SHOES", len(V), "vertices, opening at", {k: round(v - floor, 3) for k, v in opening.items()})
    return o, opening


def _along_foot(rig, side, P):
    """(share of the way from ankle to toe tip, horizontal distance to that line) of points P."""
    a = np.array(rig.data.bones[side + "Foot"].head_local)[:2]
    ab = np.array(rig.data.bones[side + "ToeBase"].tail_local)[:2] - a
    s = ((P[:, :2] - a) @ ab) / max(ab @ ab, 1e-9)
    return s, np.linalg.norm(P[:, :2] - (a + np.clip(s, -0.3, 1.0)[:, None] * ab), axis=1)


def _near_feet(rig, P, planes, lift=0.0):
    """Per point: within FOOT_REACH of a foot (heel to toe tip) and below its side's cut plane raised by `lift`."""
    out = np.zeros(len(P), bool)
    for side, (z0, slope) in planes.items():
        s, r = _along_foot(rig, side, P)
        h = P[:, 2] - z0 - slope * s - lift
        out |= ((r < FOOT_REACH) & (h < 0)) | ((r < 1.6 * FOOT_REACH) & (h < -0.02))      # flippers reach far
    return out


def foot_planes(rig, P, opening, shoes):
    """Per side the plane that ends the statue's leg, as (height at the ankle, rise from ankle to toe tip). A
    bare or tight leg ends level, inside the shoe. A trouser leg wider than that hangs over the shoe: its hem
    starts as low at the heel and rises just enough to clear the shoe's top at the front."""
    out = {}
    for side, rim in opening.items():
        low = rim - SHOE_TUCK
        out[side] = (low, 0.0)
        s, r = _along_foot(rig, side, P)
        ring = (r < FOOT_REACH) & (P[:, 2] > rim + 0.05) & (P[:, 2] < rim + 0.08)      # above the instep
        if ring.sum() < 10:
            continue
        back, front = np.percentile(s[ring], [2, 98])
        bone, toe = rig.data.bones[side + "Foot"].head_local, rig.data.bones[side + "ToeBase"].tail_local
        length = float(np.hypot(toe[0] - bone[0], toe[1] - bone[1]))
        higher = (r < FOOT_REACH) & (P[:, 2] > rim + 0.11) & (P[:, 2] < rim + 0.14)
        deep = [front - back] + ([float(np.ptp(np.percentile(s[higher], [2, 98])))] if higher.sum() >= 10 else [])
        if min(deep) * length < WIDE_LEG:                    # wide only lower down is the shaft of a boot
            continue
        ss, sr = _along_foot(rig, side, shoes)
        under = (sr < FOOT_REACH) & (np.abs(ss * length - front * length) < HEM_BAND)     # below the front hem
        if under.any():
            slope = float(((shoes[under, 2] + HEM_CLEAR - low) / (ss[under] - back)).max())
            slope = float(np.clip(slope, 0.0, 0.6 * length))
            out[side] = (low - slope * back, slope)
    return out


def tuck_instep(rig, side, P, rim):
    """P with the statue's foot drawn in to the outline of the leg above it: a boot is higher and wider there than
    the template shoe, and its top stayed standing in front of, beside and behind the shoe."""
    s, r = _along_foot(rig, side, P)
    ring = (r < FOOT_REACH) & (P[:, 2] > rim + 0.11) & (P[:, 2] < rim + 0.14)
    if ring.sum() < 10:
        return P
    a = np.array(rig.data.bones[side + "Foot"].head_local)[:2]
    ab = np.array(rig.data.bones[side + "ToeBase"].tail_local)[:2] - a
    length = float(np.linalg.norm(ab))
    u = ab / length
    along, side_ = (P[:, :2] - a) @ u, (P[:, :2] - a) @ np.array([-u[1], u[0]])
    f = 0.95 * sstep(rim + 0.115, rim + 0.075, P[:, 2]) * (r < 1.6 * FOOT_REACH)
    out = P.copy()
    for x, d in ((along, u), (side_, np.array([-u[1], u[0]]))):
        lo, hi = np.percentile(x[ring], [2, 98])
        out[:, :2] += ((np.clip(x, lo - 0.004, hi + 0.004) - x) * f)[:, None] * d
    return out


def cut_feet(shell, rig, opening, shoes):
    """Remove the statue's feet below the shoes' openings and, over the instep, under the shoes' tops
    (image-to-3D feet are flippers or stumps; trouser hems lie on them); the holes close inside the shoes.
    Loose bits left there go too."""
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(shell.data)

    P = np.array([v.co[:] for v in bm.verts])
    planes = foot_planes(rig, P, opening, np.array([v.co[:] for v in shoes.data.vertices]))
    for side, rim in opening.items():
        if planes[side][1] == 0:                             # not a trouser leg over the shoe
            for v, q in zip(bm.verts, tuck_instep(rig, side, P, rim), strict=True):
                v.co = q
    for side, (z0, slope) in planes.items():
        a = np.array(rig.data.bones[side + "Foot"].head_local)
        ab = np.array(rig.data.bones[side + "ToeBase"].tail_local)[:2] - a[:2]
        P = np.array([v.co[:] for v in bm.verts])
        s, r = _along_foot(rig, side, P)
        near = (r < FOOT_REACH) & (np.abs(P[:, 2] - z0 - slope * s) < 0.04)
        plane_cut(bm, near, (a[0], a[1], z0), (*(-slope * ab / max(ab @ ab, 1e-9)), 1.0))
    P = np.array([v.co[:] for v in bm.verts])
    gone = _near_feet(rig, P, planes, lift=-1e-4)
    doomed = [v for v, g in zip(bm.verts, gone, strict=True) if g]
    rim = {e.other_vert(v) for v in doomed for e in v.link_edges} - set(doomed)
    bmesh.ops.delete(bm, geom=doomed, context="VERTS")
    bm.verts.ensure_lookup_table()
    loose, seen = [], set()
    for v in bm.verts:
        if v.index in seen:
            continue
        stack, comp = [v], []
        seen.add(v.index)
        while stack:
            x = stack.pop()
            comp.append(x)
            for e in x.link_edges:
                y = e.other_vert(x)
                if y.index not in seen:
                    seen.add(y.index)
                    stack.append(y)
        if len(comp) < 2000 and _near_feet(rig, np.array([c.co[:] for c in comp]), planes, lift=0.05).all():
            loose += comp
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    fill_holes(bm, rim - set(loose), texture_of(shell))
    bm.to_mesh(shell.data)
    bm.free()
    shell.data.update()
    print("FEET cut", int(gone.sum()), "statue vertices,", len(loose), "loose")
    print("HEMS", {k: (round(z, 3), round(m, 3)) for k, (z, m) in planes.items()})
    ankle_weights(shell, rig, planes)


def wrist_weights(meshes, rig, sides):
    """The end of the statue's arm and the template hand's stub inside it bend by one rule, how far a point lies
    past the wrist; with weights of their own a gap opened between them in every bent wrist."""
    for side in sides:
        fa = rig.data.bones[side + "ForeArm"]
        a, b_ = np.array(fa.head_local), np.array(rig.data.bones[side + "Hand"].head_local)
        for o in meshes:
            index = {g.name: g.index for g in o.vertex_groups}
            fore = o.vertex_groups.get(side + "ForeArm") or o.vertex_groups.new(name=side + "ForeArm")
            hand = o.vertex_groups.get(side + "Hand") or o.vertex_groups.new(name=side + "Hand")
            fingers = {i for n, i in index.items() if n.startswith(side + "Hand") and n != side + "Hand"}
            share = skeleton.past_wrist(np.array([v.co[:] for v in o.data.vertices]), a, b_)
            for v in o.data.vertices:
                w = {g.group: g.weight for g in v.groups}
                both = w.get(fore.index, 0.0) + w.get(hand.index, 0.0)
                if both < 1e-4 or fingers & w.keys():
                    continue
                hand.add([v.index], both * float(share[v.index]), "REPLACE")
                fore.add([v.index], both * (1 - float(share[v.index])), "REPLACE")


ANKLE_BLEND = 0.035   # m above the cut over which the statue's leg passes from the foot bone to its own weights


def ankle_weights(shell, rig, planes):
    """The statue's leg end inside a shoe moves with the foot (all Foot at the cut, its own weights
    ANKLE_BLEND higher), so it stays inside the shoe when the foot turns."""
    co = np.empty(len(shell.data.vertices) * 3)
    shell.data.vertices.foreach_get("co", co)
    P = co.reshape(-1, 3)
    for side, (z0, slope) in planes.items():
        near = _near_feet(rig, P, {side: (z0, slope)}, lift=ANKLE_BLEND)
        f = 1 - sstep(0.0, ANKLE_BLEND, P[:, 2] - z0 - slope * _along_foot(rig, side, P)[0])
        g = shell.vertex_groups.get(side + "Foot") or shell.vertex_groups.new(name=side + "Foot")
        for i in np.nonzero(near & (f > 1e-3))[0]:
            v = shell.data.vertices[int(i)]
            for vg in v.groups:
                vg.weight *= 1 - f[i]
            g.add([int(i)], float(f[i]) + sum(vg.weight for vg in v.groups if vg.group == g.index), "REPLACE")


def cut_torn(o, before):
    """Where the photo had a hand on a hip or an arm against the body, the generated surface joins them; turning
    the arm to the A-pose then stretches a web between the two. Delete faces with a torn edge (stretched
    TORN times) and close the holes left on both sides."""
    import bmesh

    ratio = _edge_lengths(o) / np.maximum(before, 1e-6)
    torn = np.nonzero(ratio > TORN)[0]
    if not len(torn):
        return
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.edges.ensure_lookup_table()
    faces = {f for i in torn for f in bm.edges[int(i)].link_faces}
    if len(faces) < TORN_FACES:
        bm.free()
        return
    rim = {v for f in faces for v in f.verts}
    bmesh.ops.delete(bm, geom=list(faces), context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    # the rim is as ragged as the tear was: even it out, or a spike of it sticks out of the patch
    edge = {v: [e.other_vert(v) for e in v.link_edges if e.is_boundary] for v in rim if v.is_valid}
    edge = {v: q for v, q in edge.items() if len(q) == 2}
    for _ in range(RIM_ROUNDS):
        moved = {v: 0.5 * v.co + 0.25 * (q[0].co + q[1].co) for v, q in edge.items()}
        for v, at in moved.items():
            v.co = at
    fill_holes(bm, rim, texture_of(o))
    bm.to_mesh(o.data)
    bm.free()
    o.data.update()
    print("TORN", len(torn), "edges,", len(faces), "faces removed")


def repose(rig, meshes, targets):
    """Turn the limbs from the photo's pose to the template's A-pose, bake that into the skinned meshes and
    make it the rest pose; then every bone faces its way again."""
    bpy.context.view_layer.objects.active = rig
    for o in bpy.context.scene.objects:
        o.select_set(o is rig)
    bpy.ops.object.mode_set(mode="POSE")
    for bone, d in targets.items():
        aim(rig, bone, b([d])[0])
    bpy.ops.object.mode_set(mode="OBJECT")
    for o in meshes:                         # bake the pose into the vertices (no shape keys on these)
        bpy.context.view_layer.objects.active = o
        for x in bpy.context.scene.objects:
            x.select_set(x is o)
        before = _edge_lengths(o)
        bpy.ops.object.modifier_apply(modifier="Armature")
        if not LIMBS.draped:                 # soft weights stretch a cape, they do not tear it
            cut_torn(o, before)
        o.modifiers.new("Armature", "ARMATURE").object = rig
    bpy.context.view_layer.objects.active = rig
    for o in bpy.context.scene.objects:
        o.select_set(o is rig)
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="EDIT")
    skeleton.roll(rig.data.edit_bones)
    bpy.ops.object.mode_set(mode="OBJECT")


def main():
    p = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    f = np.load(p["fit"])
    global LIMBS
    if p.get("limbs"):
        LIMBS = Limbs.load(p["limbs"])
    rig = bpy.data.objects["Armature"]
    parts = ("body", "eyes", "lashes", "teeth", "tongue")
    for o in [o for o in bpy.data.objects if o.type == "MESH" and o.name not in parts]:
        bpy.data.objects.remove(o)    # e.g. MPFB's bone display shapes
    for o in [o for o in bpy.data.objects if o.type not in ("MESH", "ARMATURE")]:
        bpy.data.objects.remove(o)
    rig.data.bones.foreach_set("show_wire", [False] * len(rig.data.bones))
    for pb in rig.pose.bones:
        pb.custom_shape = None
    objs = {o.name: o for o in bpy.data.objects if o.type == "MESH"}

    # full bodies: hands are replaced only on the sides whose arm was placed on the photo's joints
    sides = [sd for sd in ("Left", "Right") if sd + "Hand" in (p.get("apose") or {})]
    hands = template_hands(objs["body"], rig, sides) if p.get("full") and p.get("hands") and sides else None
    feet = template_feet(rig) if p.get("full") and p.get("shoes") else None
    for role, o in objs.items():
        set_shape(o, f[f"{role}/verts"], f[f"{role}/keys"])

    # bones to the fitted positions, each facing its way (skeleton.py)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb = rig.data.edit_bones
    for e in eb:
        e.use_connect = False         # heads and tails are set independently below
    for name, h, t in zip(f["bones/names"], b(f["bones/head"]), b(f["bones/tail"]), strict=True):
        eb[str(name)].head = h
        eb[str(name)].tail = t
    skeleton.roll(eb)
    bpy.ops.object.mode_set(mode="OBJECT")

    # body: keep head and neck only, the head UV layer, the photo texture
    body = objs["body"]
    keep = np.load(p["keep"])
    bpy.context.view_layer.objects.active = body
    for o in bpy.context.scene.objects:
        o.select_set(o is body)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    for v in body.data.vertices:
        v.select = not keep[v.index]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.delete(type="VERT")
    bpy.ops.object.mode_set(mode="OBJECT")
    for uv in [u for u in body.data.uv_layers if u.name != "head"]:
        body.data.uv_layers.remove(uv)
    body.data.uv_layers["head"].active_render = True
    body.data.materials.clear()
    body.data.materials.append(skin_material(p["head_texture"]))

    # eye colour
    eyes = objs["eyes"]
    for node in eyes.active_material.node_tree.nodes:
        if node.type == "TEX_IMAGE":
            node.image = image(p["eye_texture"])
        elif node.type == "BSDF_PRINCIPLED":
            gloss(node, *EYE_GLOSS)
    for role, tex in (p.get("inner") or {}).items():
        for node in objs[role].active_material.node_tree.nodes:
            if node.type == "TEX_IMAGE":
                node.image = image(tex)
            elif node.type == "BSDF_PRINCIPLED":
                node.inputs["Specular IOR Level"].default_value = 0.1
                node.inputs["Roughness"].default_value = 0.8
                if role != "lashes":                         # solid: no alpha blending inside the mouth
                    for link in list(node.inputs["Alpha"].links):
                        objs[role].active_material.node_tree.links.remove(link)

    # hair and clothes from the statue, skinned to head / neck / upper spine
    shell = import_shell(p["shell"], "outfit", p.get("full"))
    matte(shell)
    shell.parent = rig
    n = len(shell.data.vertices)
    co = np.empty(n * 3)
    shell.data.vertices.foreach_get("co", co)
    gl = co.reshape(-1, 3) @ TO_BLENDER                      # Blender -> glTF (inverse of an orthogonal map)
    full = bool(p.get("full"))
    if full:
        whole = import_shell(p["whole"], "whole", True)
        if sides:
            cut_hands(shell, rig, sides)
            cut_hands(whole, rig, sides)
        n = len(shell.data.vertices)
        co = np.empty(n * 3)
        shell.data.vertices.foreach_get("co", co)
        gl = co.reshape(-1, 3) @ TO_BLENDER
        rule = from_nearest(heat_weights(whole, rig, sides), whole, shell)
        bpy.data.objects.remove(whole)
    else:
        rule = shell_weights(gl, p["weights"])
    # next to the template head the shell copies its weights, so both surfaces move together
    from mathutils.kdtree import KDTree

    bv = body.data.vertices
    kd = KDTree(len(bv))
    for v in bv:
        kd.insert(v.co, v.index)
    kd.balance()
    names = {g.index: g.name for g in body.vertex_groups}
    weights = {}
    for i in range(n):
        co_i, j, dist = kd.find(shell.data.vertices[i].co)
        a = 1 - float(sstep(0.008, 0.03, dist))
        w = {k: (1 - a) * float(v[i]) for k, v in rule.items()}
        if a > 0:
            groups = [(names[g.group], g.weight) for g in bv[j].groups if names[g.group] in rig.data.bones]
            total = sum(x for _, x in groups) or 1.0
            for name, x in groups:
                w[name] = w.get(name, 0.0) + a * x / total
        for name, x in w.items():
            if x > 1e-4:
                weights.setdefault(name, []).append((i, x))
    for name, items in weights.items():
        g = shell.vertex_groups.new(name=name)
        for i, x in items:
            g.add([i], x, "REPLACE")
    if full:
        soften_skirt(shell, rig)
    mod = shell.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    if full:
        repose(rig, [shell], p["apose"])
        if hands is not None:
            drop_crumbs(shell, rig)
            place_hands(hands[0], rig, hands[1], p["hands"]["texture"], shell, p["hands"].get("bare"))
            wrist_weights([shell, hands[0]], rig, sides)
        if feet is not None:                 # soles where the statue's feet stood: the floor stays put
            co = np.empty(len(shell.data.vertices) * 3)
            shell.data.vertices.foreach_get("co", co)
            shoes, opening = make_shoes(rig, feet, p["shoes"], float(co[2::3].min()))
            cut_feet(shell, rig, opening, shoes)

    # the avatar is a bust, but many players stand the lowest skinned point on the floor:
    # two sub-millimetre triangles on the toes keep that point at the feet (full bodies have real feet)
    verts, faces = [], []
    if full or p.get("standing"):
        return export(p)
    for k, bone in enumerate(("LeftToeBase", "RightToeBase")):
        h = rig.data.bones[bone].head_local
        verts += [tuple(h), (h.x + 3e-4, h.y, h.z), (h.x, h.y, h.z + 3e-4)]
        faces.append((3 * k, 3 * k + 1, 3 * k + 2))
    me = bpy.data.meshes.new("feet")
    me.from_pydata(verts, [], faces)
    feet = bpy.data.objects.new("feet", me)
    bpy.context.scene.collection.objects.link(feet)
    feet.parent = rig
    for k, bone in enumerate(("LeftToeBase", "RightToeBase")):
        feet.vertex_groups.new(name=bone).add([3 * k, 3 * k + 1, 3 * k + 2], 1.0, "REPLACE")
    feet.modifiers.new("Armature", "ARMATURE").object = rig

    export(p)


FOLLOW_M = (0.008, 0.03)     # statue skin this near the template head moves with the face, fading out
BLEND_NORMAL_M = (0.002, 0.012)   # ... and shades like it


HAIR_HOLE = 150       # points: a smaller patch of "skin" cut off from the face by hair is hair


def follow_face(shell, body, hair_npy):
    """Statue skin next to the template face (jaw, throat, temples) takes the face's shape keys, fading out
    with distance: without them the chin opened over a rim of still skin, a dark crack under the mouth in
    every "a". Those faces become their own small mesh, so the rest of the outfit carries no morph data.
    Its normals blend into the template's, so the border between the two does not show as an edge."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree

    bm_, sm = body.data, shell.data
    n, nb = len(sm.vertices), len(bm_.vertices)
    co = np.empty(n * 3, np.float32)
    sm.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    bco = np.empty(nb * 3, np.float32)
    bm_.vertices.foreach_get("co", bco)
    bco = bco.reshape(-1, 3)
    bn = np.array([v.normal for v in bm_.vertices])
    bm_.calc_loop_triangles()
    tris = np.array([t.vertices for t in bm_.loop_triangles])
    tree = BVHTree.FromPolygons([Vector(v) for v in bco], tris.tolist())
    hair = np.zeros(n, bool)
    pts = b(np.load(hair_npy)) if hair_npy and os.path.exists(hair_npy) else np.zeros((0, 3))
    if len(pts):
        kd = KDTree(len(pts))
        for i, q in enumerate(pts):
            kd.insert(q, i)
        kd.balance()
        hair = np.array([kd.find(q)[2] < 0.002 for q in co])
    near = np.nonzero(co[:, 2] > bco[:, 2].min() - FOLLOW_M[1])[0]
    w, bary, tri = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3), int)
    wn = np.zeros(n)
    for i in near:
        loc, _, t, dist = tree.find_nearest(Vector(co[i]), FOLLOW_M[1])
        if t is None:
            continue
        tri[i] = tris[t]
        A, B, C = bco[tris[t]]
        M = np.array([B - A, C - A]).T
        u, *_ = np.linalg.lstsq(M, np.array(loc) - A, rcond=None)
        bary[i] = [1 - u.sum(), u[0], u[1]]
        w[i] = 0.0 if hair[i] else 1 - float(sstep(*FOLLOW_M, dist))
        wn[i] = 0.0 if hair[i] else 1 - float(sstep(*BLEND_NORMAL_M, dist))

    # normals: the shell's own smooth ones, blended into the template's near it
    own = np.array([v.normal for v in sm.vertices])
    tn = (bn[tri] * bary[..., None]).sum(1)
    tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-9
    wn *= (own * tn).sum(1) > 0.2
    nn = own * (1 - wn[:, None]) + tn * wn[:, None]
    nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9

    deltas = {}
    for kb in bm_.shape_keys.key_blocks[1:]:
        k = np.empty(nb * 3, np.float32)
        kb.data.foreach_get("co", k)
        d = k.reshape(-1, 3) - bco
        ds = (d[tri] * bary[..., None]).sum(1) * w[:, None]
        if np.abs(ds).max() > 1e-4:
            deltas[kb.name] = ds
    moved = np.zeros(n, bool)
    for ds in deltas.values():
        moved |= np.abs(ds).max(1) > 5e-5
    # a pale sheen in the photo leaves holes in the hair's label: a patch of "skin" there moved with the
    # face and shone like it. Points at a texture seam are doubled, so patches are found by position.
    if hair.any() and moved.any():
        _, at = np.unique(co.round(5), axis=0, return_inverse=True)
        at = at.ravel()
        soft = np.zeros(at.max() + 1, bool)
        soft[at[moved]] = True
        E = at[np.array([e.vertices for e in sm.edges])]
        E = E[soft[E].all(1)]
        patch = np.arange(len(soft))
        while True:
            low = patch.copy()
            np.minimum.at(low, E[:, 0], patch[E[:, 1]])
            np.minimum.at(low, E[:, 1], patch[E[:, 0]])
            low = low[low]
            if (low == patch).all():
                break
            patch = low
        size = np.bincount(patch[soft], minlength=len(soft))
        bones = bpy.data.objects["Armature"].data.bones
        brow = max(bones[k].head_local.z for k in ("LeftEye", "RightEye"))
        for k in np.unique(patch[soft]):
            here = soft[at] & (patch[at] == k)
            if size[k] < HAIR_HOLE and co[here, 2].mean() > brow:       # nothing up there follows the mouth
                print("PATCH", int(size[k]), "points of hair kept still")
                moved[here] = False
                for ds in deltas.values():
                    ds[here] = 0.0
    sm.polygons.foreach_set("use_smooth", [True] * len(sm.polygons))
    if not moved.any():
        sm.normals_split_custom_set_from_vertices(nn.tolist())
        return None
    # a split of the outfit: the moving faces in a mesh of their own (vertex order and groups are kept)
    skin = shell.copy()
    skin.data = sm.copy()
    skin.name = skin.data.name = "outfit_face"
    bpy.context.scene.collection.objects.link(skin)
    # its skin as glossy as the template face it touches: matt, it showed as a jagged line across the forehead.
    # Its hair stays matt: with the skin's gloss dark hair turned grey along the hairline
    count = len(skin.data.materials)
    for i in range(count):
        m = skin.data.materials[i].copy()
        gloss(m.node_tree.nodes["Principled BSDF"], *SKIN_GLOSS)
        skin.data.materials.append(m)
    for q in skin.data.polygons:
        if not hair[list(q.vertices)].all():
            q.material_index += count
    fv = [list(q.vertices) for q in sm.polygons]
    part = np.array([moved[q].any() for q in fv])
    import bmesh
    for o, drop in ((shell, part), (skin, ~part)):
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bm.faces.ensure_lookup_table()
        idx = bm.verts.layers.int.new("src")
        for v in bm.verts:
            v[idx] = v.index
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.nonzero(drop)[0]], context="FACES")
        src = np.array([v[idx] for v in bm.verts])
        bm.to_mesh(o.data)
        bm.free()
        o.data.normals_split_custom_set_from_vertices(nn[src].tolist())
        if o is skin:
            o.shape_key_add(name="Basis")
            for name, ds in deltas.items():
                kb = o.shape_key_add(name=name)
                kb.data.foreach_set("co", (co[src] + ds[src]).astype(np.float32).ravel())
    print("FOLLOW", int(part.sum()), "faces,", len(deltas), "keys")
    return skin


def add_motions(p):
    """Our own animations (motions.py, next to this file) into the GLB; `motions: false` in params skips them."""
    if p.get("motions") is False:
        return []
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("p2a_motions", os.path.join(here, "motions.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    made = mod.add_motions(bpy.data.objects["Armature"], bool(p.get("full")))
    print("MOTIONS", made)
    return made


def make_glasses(path):
    """The frame (photo2avatar/rig/glasses.py) on the head bone."""
    d = np.load(path)
    me = bpy.data.meshes.new("glasses")
    me.from_pydata([tuple(v) for v in b(d["verts"])], [], [tuple(int(i) for i in f) for f in d["faces"]])
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    o = bpy.data.objects.new("glasses", me)
    bpy.context.scene.collection.objects.link(o)
    o.vertex_groups.new(name="Head").add(list(range(len(me.vertices))), 1.0, "REPLACE")
    m = bpy.data.materials.new("glasses")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*(np.clip(d["rgb"], 0, 1) ** 2.2), 1.0)
    bsdf.inputs["Roughness"].default_value = 0.35
    me.materials.append(m)
    rig = bpy.data.objects["Armature"]
    o.parent = rig
    o.modifiers.new("Armature", "ARMATURE").object = rig


def export(p):
    if p.get("glasses"):
        make_glasses(p["glasses"])
    follow_face(bpy.data.objects["outfit"], bpy.data.objects["body"], p.get("hair"))
    made = add_motions(p)
    for o in bpy.context.scene.objects:
        o.select_set(True)
    for o in bpy.data.objects:               # or the exporter leaves the patches' colours out
        colours = o.data.color_attributes if o.type == "MESH" else None
        if colours and SHADE in colours:
            colours.active_color = colours[SHADE]
            colours.render_color_index = colours.active_color_index
    bpy.ops.export_scene.gltf(
        filepath=p["out"], export_format="GLB", use_selection=False,
        export_skins=True, export_morph=True, export_morph_normal=True, export_morph_tangent=False,
        export_yup=True, export_texcoords=True, export_normals=True, export_tangents=False,
        export_animations=bool(made), export_animation_mode="NLA_TRACKS", export_force_sampling=True,
        export_frame_step=2, export_anim_single_armature=True, export_morph_animation=False,
        export_optimize_animation_size=True, export_optimize_animation_keep_anim_armature=False,
        export_image_format="AUTO", export_vertex_color="ACTIVE",
        export_extras=False, export_def_bones=False, export_apply=False)
    if p.get("blend"):
        bpy.ops.wm.save_as_mainfile(filepath=p["blend"])
    print("WROTE", p["out"])


main()
