"""Decimate, UV-unwrap and bake per-texel position and normal maps.

    blender -b --factory-startup -P uv_bake.py -- clean.glb out_dir [--faces 60000] [--tex 2048]

Writes out_dir/uv.glb (decimated, with UVs), texpos.npy and texnrm.npy: (tex, tex, 3) float32 in glTF
coordinates (y up), top row first, NaN where no surface maps.
"""

import os
import sys
import time

import bpy
import numpy as np


def arg(a, name, default):
    return type(default)(a[a.index(name) + 1]) if name in a else default


def bake_vector(obj, img, socket):
    """Emit (vector + 4) so that zero alpha / empty texels stay distinguishable, bake EMIT into img."""
    m = bpy.data.materials.new("bake_" + socket)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    add = nt.nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    add.inputs[1].default_value = (4.0, 4.0, 4.0)
    em = nt.nodes.new("ShaderNodeEmission")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(geo.outputs[socket], add.inputs[0])
    nt.links.new(add.outputs[0], em.inputs["Color"])
    nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    nt.nodes.active = tex
    obj.data.materials.clear()
    obj.data.materials.append(m)
    bpy.ops.object.bake(type="EMIT", margin=8, margin_type="EXTEND")
    px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(img.size[1], img.size[0], 4)[::-1]          # Blender stores bottom row first
    v = px[..., :3] - 4.0
    v[px[..., :3].sum(-1) < 1.0] = np.nan                         # never baked
    return v


def main():
    a = sys.argv[sys.argv.index("--") + 1:]
    src, out = a[0], a[1]
    faces, tex = arg(a, "--faces", 60000), arg(a, "--tex", 2048)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=src)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for o in bpy.context.scene.objects:
        o.select_set(o in meshes)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    n0 = len(ob.data.polygons)
    if n0 > faces:
        md = ob.modifiers.new("dec", "DECIMATE")
        md.ratio = faces / n0
        md.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=md.name)
    ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
    print(f"DECIMATE {n0} -> {len(ob.data.polygons)} faces ({time.time() - t0:.0f}s)")

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.002, area_weight=0.0, scale_to_bounds=False)
    bpy.ops.uv.pack_islands(rotate=True, margin=0.002, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    print(f"UV {len(ob.data.uv_layers)} layer(s) ({time.time() - t0:.0f}s)")

    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 1
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "CUDA"
        sc.cycles.device = "GPU"
    except Exception:
        pass
    imgs = {}
    for name in ("Position", "Normal"):
        imgs[name] = bpy.data.images.new(name, tex, tex, float_buffer=True, alpha=True)
        imgs[name].colorspace_settings.name = "Non-Color"
    pos = bake_vector(ob, imgs["Position"], "Position")
    nrm = bake_vector(ob, imgs["Normal"], "Normal")
    # Blender Z-up -> glTF Y-up: (x, y, z) -> (x, z, -y)
    to_gltf = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], np.float32)
    np.save(os.path.join(out, "texpos.npy"), pos @ to_gltf.T)
    np.save(os.path.join(out, "texnrm.npy"), nrm @ to_gltf.T)
    print(f"BAKE {tex}x{tex}, covered {np.isfinite(pos[..., 0]).mean():.2f} ({time.time() - t0:.0f}s)")

    # a plain material keeps TEXCOORD_0 readable for loaders that drop UVs on untextured meshes
    ob.data.materials.clear()
    ob.data.materials.append(bpy.data.materials.new("Surface"))
    bpy.ops.export_scene.gltf(filepath=os.path.join(out, "uv.glb"), export_format="GLB", use_selection=False,
                              export_materials="EXPORT", export_normals=True, export_texcoords=True)
    print("OK")


main()
