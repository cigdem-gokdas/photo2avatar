"""Run inside Blender on the template: add the motions, print where the bones end up."""
import importlib.util
import json
import sys

import bpy

path = sys.argv[sys.argv.index("--") + 1]
spec = importlib.util.spec_from_file_location("p2a_motions", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
rig = bpy.data.objects["Armature"]
made = m.add_motions(rig, True)
sc, ad = bpy.context.scene, rig.animation_data
out = {"made": made}
ad.action = bpy.data.actions["wave"]
sc.frame_set(30)
pb = rig.pose.bones
out["hand_above_head"] = (pb["RightHand"].head.z - pb["Head"].head.z)
m._rest(rig)
ad.action = bpy.data.actions["turn"]
sc.frame_set(48)
y = (rig.matrix_world @ pb["Hips"].matrix).to_3x3() @ rig.data.bones["Hips"].matrix_local.to_3x3().inverted()
out["hips_forward_y"] = (y @ __import__("mathutils").Vector((0, -1, 0))).y
m._rest(rig)
ad.action = bpy.data.actions["idle"]
sc.frame_set(0)
out["hands_below_hips"] = min(pb["Hips"].head.z - pb[s + "Hand"].head.z for s in ("Left", "Right"))
out["hands_out"] = min(abs(pb[s + "Hand"].head.x) for s in ("Left", "Right"))
out["tracks"] = {a.name: sorted({fc.data_path.split('"')[1] for fc in m._fcurves(a)}) for a in bpy.data.actions
                 if a.name in made}
print("RESULT", json.dumps(out))
