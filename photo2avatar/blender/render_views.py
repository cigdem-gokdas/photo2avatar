"""Clay turnaround of a mesh: front, three-quarter, side, back in one PNG.

    blender -b --factory-startup -P render_views.py -- in.glb out.png [--size 512] [--textured]

The mesh is centred and scaled to unit height; the camera looks along +Y at its front (-Y side).
TripoSG and most glTF files are Y-up, which Blender's importer already converts to Z-up.
"""

import math
import sys

import bpy
from mathutils import Vector


def args():
    a = sys.argv[sys.argv.index("--") + 1:]
    size = int(a[a.index("--size") + 1]) if "--size" in a else 512
    return a[0], a[1], size, "--textured" in a


def main():
    src, dst, size, textured = args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=src)
    shapes = {pb.custom_shape for o in bpy.context.scene.objects if o.type == "ARMATURE" for pb in o.pose.bones}
    for o in [o for o in shapes if o is not None]:
        bpy.data.objects.remove(o)    # the importer's bone display shapes
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in [o for o in meshes if len(o.data.vertices) > 16]:   # not the avatar's tiny foot anchors
        # evaluated: skinned meshes are framed where they are drawn
        ev = o.evaluated_get(dg)
        pts += [ev.matrix_world @ v.co for v in ev.to_mesh().vertices]
        ev.to_mesh_clear()
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    c, k = (lo + hi) / 2, 1.0 / max(hi.z - lo.z, 1e-6)
    clay = bpy.data.materials.new("clay")
    clay.use_nodes = True
    bs = clay.node_tree.nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (0.55, 0.52, 0.49, 1)
    bs.inputs["Roughness"].default_value = 0.6
    pivot = bpy.data.objects.new("pivot", None)
    bpy.context.scene.collection.objects.link(pivot)
    for o in meshes:
        if not textured:
            o.data.materials.clear()
            o.data.materials.append(clay)
        for p in o.data.polygons:
            p.use_smooth = True
    for o in [o for o in bpy.context.scene.objects if o.parent is None and o is not pivot]:
        o.parent = pivot              # top-level only: skinned meshes stay under their armature
        o.matrix_parent_inverse.identity()
    pivot.scale = (k, k, k)
    pivot.location = -c * k

    sc = bpy.context.scene
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 1.15
    sc.collection.objects.link(cam)
    sc.camera = cam
    for nm, rot, e in [("key", (0.9, 0, -0.6), 2.2), ("fill", (1.2, 0, 0.9), 0.6), ("top", (0.1, 0, 0), 0.4)]:
        lo_ = bpy.data.objects.new(nm, bpy.data.lights.new(nm, "SUN"))
        lo_.data.energy = e
        lo_.rotation_euler = rot
        sc.collection.objects.link(lo_)
    sc.world = bpy.data.worlds.new("w")
    sc.world.color = (0.9, 0.9, 0.92)
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 24
    sc.cycles.use_denoising = True
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "CUDA"
        sc.cycles.device = "GPU"
    except Exception:
        pass
    sc.render.resolution_x = sc.render.resolution_y = size
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "Standard"

    tiles = []
    for i, yaw in enumerate((0, 35, 90, 180)):
        a = math.radians(yaw)
        cam.location = (3 * math.sin(a), -3 * math.cos(a), 0)
        cam.rotation_euler = (math.pi / 2, 0, a)
        path = f"{dst}.{i}.png"
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        tiles.append(bpy.data.images.load(path))
    # stitch side by side
    out = bpy.data.images.new("sheet", size * len(tiles), size)
    px = [0.0] * (size * len(tiles) * size * 4)
    for t, img in enumerate(tiles):
        src_px = list(img.pixels)
        for row in range(size):
            s0 = row * size * 4
            d0 = (row * size * len(tiles) + t * size) * 4
            px[d0:d0 + size * 4] = src_px[s0:s0 + size * 4]
    out.pixels = px
    out.filepath_raw = dst
    out.file_format = "PNG"
    out.save()
    import os
    for i in range(len(tiles)):
        os.remove(f"{dst}.{i}.png")
    print("WROTE", dst)


main()
