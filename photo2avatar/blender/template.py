"""Build the template head: an MPFB (MakeHuman, CC0) human with the TalkingHead rig, eyes, teeth, tongue,
eyelashes, 52 ARKit face units and 15 Oculus visemes. Run once; the result is cached.

    blender -b -P template.py -- out_dir rig_dir bone_axes.json

rig_dir holds rig.talkinghead.json + weights.talkinghead.json (TalkingHead's CC0 MPFB rig). Writes
template.blend and template.npz (glTF coordinates: y up, face towards +z):
  <obj>/verts, <obj>/tris, <obj>/keys (K, n, 3 deltas), <obj>/key_names    for every mesh object
  bones/names, bones/head, bones/tail, bones/parent
"""

import importlib
import importlib.util
import json
import os
import sys

import addon_utils
import bpy
import numpy as np

PHENO = {"gender": 0.5, "age": 0.5, "muscle": 0.5, "weight": 0.5, "proportions": 0.5, "height": 0.5,
         "cupsize": 0.5, "firmness": 0.5, "race": {"caucasian": 0.34, "asian": 0.33, "african": 0.33}}
TO_GLTF = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)      # Blender (x, y, z) -> glTF (x, z, -y)


def mesh_arrays(o):
    me = o.data
    n = len(me.vertices)
    M = np.array(o.matrix_world)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    base = co.reshape(-1, 3).astype(float)
    world = (base @ M[:3, :3].T + M[:3, 3]) @ TO_GLTF.T
    me.calc_loop_triangles()
    tris = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tris)
    names, deltas = [], []
    if me.shape_keys:
        for kb in me.shape_keys.key_blocks[1:]:
            k = np.empty(n * 3, np.float32)
            kb.data.foreach_get("co", k)
            d = (k.reshape(-1, 3) - base) @ M[:3, :3].T @ TO_GLTF.T
            names.append(kb.name)
            deltas.append(d.astype(np.float32))
    keys = np.stack(deltas) if deltas else np.zeros((0, n, 3), np.float32)
    uv = np.zeros((len(me.loop_triangles), 3, 2), np.float32)
    if me.uv_layers.active:
        luv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", luv)
        loops = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("loops", loops)
        uv = luv.reshape(-1, 2)[loops].reshape(-1, 3, 2)
    return world.astype(np.float32), tris.reshape(-1, 3), keys, names, uv


def enable_mpfb():
    """Module name of the installed MPFB extension, whichever extension repository it came from."""
    names = [m.__name__ for m in addon_utils.modules() if m.__name__.startswith("bl_ext.")
             and m.__name__.endswith(".mpfb")]
    if not names:      # fall back to the registered extension repositories
        names = [f"bl_ext.{r.module}.mpfb" for r in bpy.context.preferences.extensions.repos
                 if importlib.util.find_spec(f"bl_ext.{r.module}.mpfb")]
    if not names:
        raise RuntimeError("MPFB extension not found (run `photo2avatar doctor`)")
    addon_utils.enable(names[0], default_set=True)
    return names[0]


def main():
    a = sys.argv[sys.argv.index("--") + 1:]
    out, rig_dir, axes_json = a[0], a[1], a[2]
    os.makedirs(out, exist_ok=True)
    mpfb = enable_mpfb()
    services = importlib.import_module(mpfb + ".services")
    AssetService, ExportService, FaceService, HumanService, LocationService, TargetService = (
        getattr(services, n) for n in ("AssetService", "ExportService", "FaceService", "HumanService",
                                       "LocationService", "TargetService"))
    assetservice = importlib.import_module(mpfb + ".services.assetservice")

    # MPFB looks for custom rigs in its user data folder; point it at ours instead of writing there
    assetservice._CUSTOM_RIGS_CACHE = [{"name": "talkinghead", "path": os.path.join(rig_dir, "rig.talkinghead.json"),
                                        "identifying_bones": ["LeftToe_End"]}]
    assert AssetService.get_custom_rigs()[0]["name"] == "talkinghead"
    data = LocationService.get_user_data()

    def find(sub, name):
        p = os.path.join(data, sub, name, name + ".mhclo")
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        return name + ".mhclo"

    bpy.ops.wm.read_factory_settings(use_empty=True)
    info = HumanService._create_default_human_info_dict()
    info.update(name="Armature", phenotype=PHENO, rig="custom.talkinghead",
                eyes=find("eyes", "low-poly"), teeth=find("teeth", "teeth_base"),
                tongue=find("tongue", "tongue01"), eyelashes=find("eyelashes", "eyelashes01"),
                skin_material_type="GAMEENGINE", eyes_material_type="GAMEENGINE")
    st = HumanService.get_default_deserialization_settings()
    st.update(subdiv_levels=0, material_instances="NEVER", load_clothes=False)
    bm = HumanService.deserialize_from_dict(info, st)
    TargetService.bake_targets(bm)
    FaceService.load_targets(bm, load_microsoft_visemes=False, load_meta_visemes=True, load_arkit_faceunits=True)
    FaceService.interpolate_targets(bm)
    ExportService.bake_modifiers_remove_helpers(bm, bake_masks=True, bake_subdiv=False, remove_helpers=True,
                                                also_proxy=True)
    rig = bm.parent
    assert rig is not None and rig.type == "ARMATURE", "no rig"

    # bone rolls as in TalkingHead's reference (Mixamo/Ready Player Me axes)
    axes = json.load(open(axes_json))
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, ref_z in axes.items():
        if name in rig.data.edit_bones:
            rig.data.edit_bones[name].align_roll(ref_z)
    bpy.ops.object.mode_set(mode="OBJECT")

    npz = {}
    for o in [o for o in bpy.data.objects if o.type == "MESH"]:
        for md in list(o.modifiers):
            if md.type == "MASK":
                o.modifiers.remove(md)
        sk = o.data.shape_keys
        if sk:
            for kb in list(sk.key_blocks[1:]):
                nm = TargetService.decode_shapekey_name(kb.name) if kb.name.startswith("$") else kb.name
                kb.name = os.path.basename(nm).replace(".target", "")
                kb.value = 0.0
        low = o.name.lower()
        role = ("body" if o is bm else "eyes" if "poly" in low else "lashes" if "lash" in low
                else "teeth" if "teeth" in low else "tongue" if "tongue" in low else None)
        if role is None:
            continue
        o.name = role
        v, t, k, names, uv = mesh_arrays(o)
        npz[f"{role}/verts"], npz[f"{role}/tris"], npz[f"{role}/keys"], npz[f"{role}/uv"] = v, t, k, uv
        npz[f"{role}/key_names"] = np.array(names)
        print("MESH", role, len(v), "keys", len(names))
    M = np.array(rig.matrix_world)
    bones = rig.data.bones
    npz["bones/names"] = np.array([b.name for b in bones])
    npz["bones/head"] = ((np.array([b.head_local for b in bones]) @ M[:3, :3].T + M[:3, 3]) @ TO_GLTF.T)
    npz["bones/tail"] = ((np.array([b.tail_local for b in bones]) @ M[:3, :3].T + M[:3, 3]) @ TO_GLTF.T)
    npz["bones/parent"] = np.array([b.parent.name if b.parent else "" for b in bones])
    print("RIG", rig.name, len(bones))
    np.savez_compressed(os.path.join(out, "template.npz"), **npz)
    json.dump({"mpfb_data": data}, open(os.path.join(out, "mpfb.json"), "w"))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "template.blend"))
    print("WROTE", out)


main()
