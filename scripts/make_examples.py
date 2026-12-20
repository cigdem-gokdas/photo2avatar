"""Render synthetic example "photos" of MakeHuman people (MPFB, CC0 assets): no real person anywhere.

They exercise photo preparation: a table and a cup in front of the person (object masking),
a tilted camera (roll alignment), a busy background (matting). FULL_BODY are head-to-toe shots for the
full-body pipeline.

    blender -b -P scripts/make_examples.py -- examples/inputs [names...]
"""

import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

PEOPLE = [
    # name, phenotype, skin, hair, eyebrows, clothes, camera roll (deg), props, wall colour
    ("ayla", {"gender": 0.0, "age": 0.45, "weight": 0.45, "race": {"caucasian": 0.7, "asian": 0.2, "african": 0.1}},
     "young_caucasian_female", "long01.mhclo", "eyebrow010.mhclo", ["female_casualsuit01.mhclo"], 0, True,
     (0.55, 0.62, 0.70)),
    ("deniz", {"gender": 1.0, "age": 0.55, "weight": 0.55, "race": {"caucasian": 0.3, "asian": 0.6, "african": 0.1}},
     "young_asian_male", "short02.mhclo", "eyebrow001.mhclo", ["male_casualsuit03.mhclo"], 8, False,
     (0.78, 0.72, 0.60)),
    ("kerem", {"gender": 1.0, "age": 0.5, "weight": 0.5, "race": {"caucasian": 0.1, "asian": 0.1, "african": 0.8}},
     "young_african_male", "short04.mhclo", "eyebrow004.mhclo", ["male_casualsuit01.mhclo"], -5, True,
     (0.42, 0.50, 0.42)),
]


# name, phenotype, skin, hair, eyebrows, clothes (with shoes), camera roll, arm spread (0 relaxed .. 1 wide), wall
FULL_BODY = [
    ("elif", {"gender": 0.0, "age": 0.4, "weight": 0.5, "race": {"caucasian": 0.6, "asian": 0.1, "african": 0.3}},
     "middleage_caucasian_female", "ponytail01.mhclo", "eyebrow010.mhclo",
     ["female_sportsuit01.mhclo", "shoes06.mhclo"], 0, 0.0, (0.62, 0.66, 0.70)),
    ("mert", {"gender": 1.0, "age": 0.5, "weight": 0.6, "race": {"caucasian": 0.8, "asian": 0.1, "african": 0.1}},
     "young_caucasian_male", "short02.mhclo", "eyebrow001.mhclo",
     ["male_worksuit01.mhclo", "shoes02.mhclo"], 4, 0.6, (0.74, 0.70, 0.62)),
    ("deren", {"gender": 0.0, "age": 0.5, "weight": 0.45, "race": {"caucasian": 0.1, "asian": 0.8, "african": 0.1}},
     "young_asian_female", "bob02.mhclo", "eyebrow010.mhclo",
     ["female_casualsuit02.mhclo", "shoes05.mhclo"], -3, 0.3, (0.50, 0.56, 0.50)),
    # the hard case: arms against the body, long hair, an elegant suit
    ("selin", {"gender": 0.0, "age": 0.5, "weight": 0.55, "race": {"caucasian": 0.5, "asian": 0.2, "african": 0.3}},
     "young_caucasian_female", "long01.mhclo", "eyebrow010.mhclo",
     ["female_elegantsuit01.mhclo", "shoes03.mhclo"], 2, -0.15, (0.70, 0.64, 0.66)),
]


def material(name, rgb, rough=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bs = m.node_tree.nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (*rgb, 1)
    bs.inputs["Roughness"].default_value = rough
    return m


def add(obj_op, name, mat, **kw):
    obj_op(**kw)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    return o


def aim(rig, bone, direction):
    """Rotate a pose bone about its head so it points along a world direction."""
    pb = rig.pose.bones[bone]
    M = pb.matrix.copy()                      # armature space
    head = M.translation.copy()
    cur = (pb.tail - pb.head).normalized()
    R = cur.rotation_difference(Vector(direction).normalized()).to_matrix().to_4x4()
    pb.matrix = Matrix.Translation(head) @ R @ Matrix.Translation(-head) @ M
    bpy.context.view_layer.update()


def person(phenotype, skin, hair, eyebrows, clothes, spread=0.0):
    from bl_ext.blender_org.mpfb.services import HumanService, TargetService

    base = HumanService.get_default_deserialization_settings()
    base["subdiv_levels"] = 1
    info = HumanService._create_default_human_info_dict()
    pheno = info["phenotype"]
    pheno.update({k: v for k, v in phenotype.items() if k != "race"})
    pheno["race"] = phenotype["race"]
    info.update({
        "eyes": "low-poly.mhclo", "eyebrows": eyebrows, "eyelashes": "eyelashes01.mhclo", "hair": hair,
        "teeth": "teeth_base.mhclo", "clothes": clothes, "skin_mhmat": skin + ".mhmat",
        "skin_material_type": "MAKESKIN", "eyes_material_type": "MAKESKIN", "rig": "mixamo",
    })
    bm = HumanService.deserialize_from_dict(info, base)
    TargetService.bake_targets(bm)
    # relaxed arms instead of the A-pose: aim each bone at a world direction
    rig = bm.parent
    for side, sx in (("Left", 1), ("Right", -1)):
        aim(rig, f"mixamorig:{side}Arm", (sx * (0.22 + 0.5 * spread), 0.05, -0.97))
        aim(rig, f"mixamorig:{side}ForeArm", (sx * (0.12 + 0.4 * spread), -0.3, -0.95))
    return bm


def top_of(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    return max((ev.matrix_world @ v.co).z for v in ev.to_mesh().vertices)


def render(spec, out_dir, full=False):
    if full:
        name, pheno, skin, hair, brows, clothes, roll, spread, wall = spec
        props = False
    else:
        name, pheno, skin, hair, brows, clothes, roll, props, wall = spec
        spread = 0.0
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    bm = person(pheno, skin, hair, brows, clothes, spread)
    top = top_of(bm)
    head_z = top - 0.13                      # roughly eye height
    # room
    add(bpy.ops.mesh.primitive_plane_add, "Wall", material("wall", wall, 0.9),
        size=8, location=(0, 1.6, top), rotation=(math.pi / 2, 0, 0))
    add(bpy.ops.mesh.primitive_plane_add, "Floor", material("floor", (0.35, 0.27, 0.2), 0.7), size=8)
    shelf = material("shelf", (0.85, 0.83, 0.78), 0.6)
    for i, (x, z) in enumerate([(-0.75, top - 0.05), (0.8, top - 0.35)]):
        add(bpy.ops.mesh.primitive_cube_add, f"Shelf{i}", shelf, size=1, location=(x, 1.45, z), scale=(0.5, 0.2, 0.03))
    if props:
        tz = top - 0.66
        add(bpy.ops.mesh.primitive_cube_add, "Table", material("table", (0.45, 0.3, 0.18), 0.4),
            size=1, location=(0, -0.38, tz), scale=(1.4, 0.55, 0.04))
        cup = add(bpy.ops.mesh.primitive_cylinder_add, "Cup", material("cup", (0.9, 0.9, 0.88), 0.2),
                  radius=0.04, depth=0.1, location=(0.2, -0.3, tz + 0.07))
        cup.data.polygons.foreach_set("use_smooth", [True] * len(cup.data.polygons))
    # lights: key, fill, rim
    for nm, loc, energy, size in [("Key", (-1.2, -1.6, top + 0.5), 120, 1.2),
                                  ("Fill", (1.4, -1.2, top), 40, 2.0),
                                  ("Rim", (0.6, 1.0, top + 0.6), 90, 0.6)]:
        ld = bpy.data.lights.new(nm, "AREA")
        ld.energy, ld.size = energy, size
        lo = bpy.data.objects.new(nm, ld)
        sc.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (Vector((0, 0, head_z)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    world = bpy.data.worlds.new("w")
    world.color = (0.2, 0.2, 0.22)
    sc.world = world
    # camera: chest-up portrait, slightly off-axis like a phone photo
    cd = bpy.data.cameras.new("cam")
    cd.lens = 50
    cam = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(cam)
    if full:                                 # head to toe, camera at chest height a few metres away
        cd.lens = 45
        cam.location = (0.1, -3.4, top * 0.6)
        look = Vector((0, 0, top * 0.5)) - cam.location
    else:
        cam.location = (0.08, -1.25, head_z - 0.02)
        look = Vector((0, 0, head_z - 0.2)) - cam.location
    cam.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
    cam.rotation_euler.rotate_axis("Z", math.radians(roll))
    sc.camera = cam
    sc.render.engine = "CYCLES"
    sc.cycles.samples = int(os.environ.get("SAMPLES", "96"))
    sc.cycles.use_denoising = True
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "CUDA"
        sc.cycles.device = "GPU"
    except Exception as e:  # CPU is fine, only slower
        print("cycles gpu:", e)
    sc.render.resolution_x, sc.render.resolution_y = (768, 1280) if full else (768, 1024)
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 90
    sc.view_settings.view_transform = "AgX"
    sc.render.filepath = os.path.join(out_dir, name + ".jpg")
    bpy.ops.render.render(write_still=True)
    print("WROTE", sc.render.filepath)


def main():
    out_dir = os.path.abspath(sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "examples/inputs")
    os.makedirs(out_dir, exist_ok=True)
    only = sys.argv[sys.argv.index("--") + 2:] if "--" in sys.argv else []
    for spec in PEOPLE:
        if not only or spec[0] in only:
            render(spec, out_dir)
    for spec in FULL_BODY:
        if not only or spec[0] in only:
            render(spec, out_dir, full=True)


main()
