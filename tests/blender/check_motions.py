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
m._rest(rig)
ad.action = bpy.data.actions["ok"]
sc.frame_set(30)
ok_palm = (pb["RightHandIndex1"].head - pb["RightHandPinky1"].head).cross(
    pb["RightHandMiddle1"].head - pb["RightHand"].head).normalized()
out["ok_thumb_front"] = (pb["RightHandThumb4"].head - pb["RightHandIndex1"].head).dot(ok_palm)
out["ok_tip_gap"] = (pb["RightHandThumb4"].head - pb["RightHandIndex4"].head).length
out["ok_hand_up"] = pb["RightHand"].head.z - pb["RightArm"].head.z
m._rest(rig)


def bone(name, end="head"):
    return getattr(pb[name], end).copy()


ad.action = bpy.data.actions["thumbsup"]
sc.frame_set(18)
palm = (bone("RightHand") + bone("RightHandMiddle1")) / 2
out["thumb_up"] = bone("RightHandThumb4").z - bone("RightHandThumb1").z
out["fist"] = max((bone(f"RightHand{f}4") - palm).length for f in ("Index", "Middle", "Ring", "Pinky"))
m._rest(rig)
ad.action = bpy.data.actions["namaste"]
sc.frame_set(18)
out["palms_apart"] = (bone("LeftHandMiddle1") - bone("RightHandMiddle1")).length
out["fingers_up"] = bone("LeftHandMiddle4").z - bone("LeftHand").z
m._rest(rig)
ad.action = bpy.data.actions["shrug"]
sc.frame_set(18)
out["shrug_wide"] = bone("LeftHand").x - bone("RightHand").x
out["shoulders_up"] = bone("LeftArm").z - rig.data.bones["LeftArm"].head_local.z
m._rest(rig)
ad.action = bpy.data.actions["handup"]
sc.frame_set(18)
out["handup"] = bone("RightHand").z - bone("RightArm").z
m._rest(rig)
ad.action = bpy.data.actions["nod"]
sc.frame_set(7)
turned = pb["Head"].matrix.to_3x3() @ rig.data.bones["Head"].matrix_local.to_3x3().inverted()
fwd = turned @ __import__("mathutils").Vector((0, -1, 0))
out["nod_down"] = -fwd.z
m._rest(rig)
ad.action = bpy.data.actions["walk"]
back, low = [], []
for f in range(0, 25):
    sc.frame_set(f)
    if 4 <= f <= 10:                                  # the left foot flat on the floor
        back.append(bone("LeftFoot").y)
        low.append(bone("LeftFoot").z - rig.data.bones["LeftFoot"].head_local.z)
steps = [b - a for a, b in zip(back, back[1:], strict=False)]
out["walk_step"], out["walk_uneven"] = sum(steps) / len(steps), max(steps) - min(steps)
out["walk_lift"] = max(map(abs, low))
m._rest(rig)
ad.action = bpy.data.actions["tap"]
sc.frame_set(20)
tip, arm = bone("RightHandIndex4"), bone("RightArm")
out["tap_out"], out["tap_height"] = arm.y - tip.y, tip.z - arm.z
out["tap_first"] = min(bone(f"RightHand{f}4").y for f in ("Middle", "Ring", "Pinky")) - tip.y
out["tracks"] = {a.name: sorted({fc.data_path.split('"')[1] for fc in m._fcurves(a)}) for a in bpy.data.actions
                 if a.name in made}
print("RESULT", json.dumps(out))
