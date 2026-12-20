"""Turn the fitted template + the statue's hair/clothes shell into a TalkingHead-ready GLB.

    blender -b template.blend -P assemble.py -- params.json

params.json (paths and numbers written by photo2avatar.rig): fit (npz with fitted vertices, shape key
deltas and bone positions in glTF coordinates), keep (body vertices to keep), head_texture, eye_texture,
shell (glb), axes (TalkingHead bone axes), weights (bone heights for the shell), out (glb).
"""

import json
import sys

import bpy
import numpy as np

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
    bsdf.inputs["Roughness"].default_value = 0.62
    bsdf.inputs["Specular IOR Level"].default_value = 0.35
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
    return {"Head": head, "Neck": neck, "Spine2": 1 - head - neck}


# bones the automatic weights leave out: fingers (the generated hands are mittens: they move with Hand),
# face and helper bones, toe ends
NO_HEAT = ("Hand", "Eye", "Orbicularis", "Jaw", "HeadTop_End", "Toe_End", "Breast", "Buttock")


def heat_weights(shell, rig):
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
    total = sum(W.values()) if W else np.zeros(n)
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
    return {k: w / np.maximum(total, 1e-6) for k, w in W.items()}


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


def repose(rig, meshes, targets, axes):
    """Turn the limbs from the photo's pose to the template's A-pose, bake that into the skinned meshes and
    make it the rest pose; then roll every bone back to TalkingHead's reference axes."""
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
        bpy.ops.object.modifier_apply(modifier="Armature")
        o.modifiers.new("Armature", "ARMATURE").object = rig
    bpy.context.view_layer.objects.active = rig
    for o in bpy.context.scene.objects:
        o.select_set(o is rig)
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="EDIT")
    for name, ref_z in axes.items():
        if name in rig.data.edit_bones:
            rig.data.edit_bones[name].align_roll(ref_z)
    bpy.ops.object.mode_set(mode="OBJECT")


def main():
    p = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    f = np.load(p["fit"])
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

    for role, o in objs.items():
        set_shape(o, f[f"{role}/verts"], f[f"{role}/keys"])

    # bones to the fitted positions, rolls back to TalkingHead's reference axes
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb = rig.data.edit_bones
    for e in eb:
        e.use_connect = False         # heads and tails are set independently below
    for name, h, t in zip(f["bones/names"], b(f["bones/head"]), b(f["bones/tail"]), strict=True):
        eb[str(name)].head = h
        eb[str(name)].tail = t
    for name, ref_z in json.load(open(p["axes"])).items():
        if name in eb:
            eb[name].align_roll(ref_z)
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

    # hair and clothes from the statue, skinned to head / neck / upper spine
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=p["shell"])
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
    shell.name = shell.data.name = "outfit"
    bpy.context.view_layer.objects.active = shell
    for o in bpy.context.scene.objects:
        o.select_set(o is shell)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if p.get("full"):
        # glTF splits vertices along UV seams; bone heat needs one connected surface (UVs live on the
        # face corners in Blender, so welding loses nothing)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.remove_doubles(threshold=1e-6)
        bpy.ops.object.mode_set(mode="OBJECT")
    shell.parent = rig
    n = len(shell.data.vertices)
    co = np.empty(n * 3)
    shell.data.vertices.foreach_get("co", co)
    gl = co.reshape(-1, 3) @ TO_BLENDER                      # Blender -> glTF (inverse of an orthogonal map)
    full = bool(p.get("full"))
    rule = heat_weights(shell, rig) if full else shell_weights(gl, p["weights"])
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
    mod = shell.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    if full:
        repose(rig, [shell], p["apose"], json.load(open(p["axes"])))

    # the avatar is a bust, but players such as TalkingHead stand the lowest skinned point on the floor:
    # two sub-millimetre triangles on the toes keep that point at the feet (full bodies have real feet)
    verts, faces = [], []
    if full:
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


def export(p):
    for o in bpy.context.scene.objects:
        o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=p["out"], export_format="GLB", use_selection=False, export_animations=False,
        export_skins=True, export_morph=True, export_morph_normal=False, export_morph_tangent=False,
        export_yup=True, export_texcoords=True, export_normals=True, export_tangents=False,
        export_image_format="AUTO", export_extras=False, export_def_bones=False, export_apply=False)
    if p.get("blend"):
        bpy.ops.wm.save_as_mainfile(filepath=p["blend"])
    print("WROTE", p["out"])


main()
