"""Clay render of a mesh through a given orthographic front projection (pixel = cx + s x, cy - s y in glTF).

    blender -b --factory-startup -P render_front.py -- in.glb out.png s cx cy size [--textured]

The image lines up pixel for pixel with the photo the projection was fitted to, so face landmarks found on
it are the geometry's own. --textured keeps the mesh's own colours.
"""

import math
import sys

import bpy


def main():
    a = sys.argv[sys.argv.index("--") + 1:]
    src, dst = a[0], a[1]
    s, cx, cy, size = float(a[2]), float(a[3]), float(a[4]), int(a[5])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=src)
    clay = bpy.data.materials.new("clay")
    clay.use_nodes = True
    bs = clay.node_tree.nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (0.62, 0.55, 0.5, 1)
    bs.inputs["Roughness"].default_value = 0.55
    shapes = {pb.custom_shape for o in bpy.context.scene.objects if o.type == "ARMATURE" for pb in o.pose.bones}
    for o in shapes - {None}:
        bpy.data.objects.remove(o)    # the importer's bone display shapes
    for o in [] if "--textured" in a else bpy.context.scene.objects:
        if o.type == "MESH":
            o.data.materials.clear()
            o.data.materials.append(clay)
            for p in o.data.polygons:
                p.use_smooth = True
    sc = bpy.context.scene
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = size / s
    # glTF (x, y, z) is Blender (x, -z, y); the camera looks along Blender +Y at the face (-Y side)
    cam.location = ((size / 2 - cx) / s, -10.0, (cy - size / 2) / s)
    cam.rotation_euler = (math.pi / 2, 0, 0)
    cam.data.clip_end = 100
    sc.collection.objects.link(cam)
    sc.camera = cam
    for nm, rot, e in [("key", (1.25, 0, -0.35), 2.5), ("fill", (1.4, 0, 0.6), 1.0)]:
        lo = bpy.data.objects.new(nm, bpy.data.lights.new(nm, "SUN"))
        lo.data.energy = e
        lo.rotation_euler = rot
        sc.collection.objects.link(lo)
    sc.world = bpy.data.worlds.new("w")
    sc.world.color = (0.35, 0.35, 0.37)
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 16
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
    sc.view_settings.view_transform = "Standard"
    sc.render.filepath = dst
    bpy.ops.render.render(write_still=True)
    print("WROTE", dst)


main()
