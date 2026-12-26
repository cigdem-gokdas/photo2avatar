"""Give the template's kept head and neck their own UV layer, with the face drawn larger.

    blender -b template.blend -P template_uv.py -- masks.npz out.npz

masks.npz: keep (vertices kept in the avatar), face (the face region). MakeHuman's own layout spends ~2% of
the texture on the face; here the kept part fills the texture and the face gets about half of it.
Writes out.npz: uv (triangles, 3, 2) in the same triangle order as template.npz, NaN for dropped triangles.
"""

import sys

import bmesh
import bpy
import numpy as np

FACE_SCALE = 2.0
# seen from afar a viewer reads a few texels past an island's edge: next to the dark mouth that made black dots
MARGIN = 0.01


def main():
    a = sys.argv[sys.argv.index("--") + 1:]
    m = np.load(a[0])
    keep, face = m["keep"], m["face"]
    body = bpy.data.objects["body"]
    # unwrap a plain copy (smart_project crashes on the rigged, shape-keyed original); loops stay in order
    me = body.data.copy()
    o = bpy.data.objects.new("unwrap", me)
    bpy.context.scene.collection.objects.link(o)
    if me.shape_keys:
        o.shape_key_clear()
    for other in bpy.context.scene.objects:
        other.select_set(False)
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    uv = me.uv_layers.new(name="head")
    me.uv_layers.active = uv

    def select(pred):
        bpy.ops.object.mode_set(mode="EDIT")
        bm = bmesh.from_edit_mesh(me)
        for f in bm.faces:
            f.select = pred(f)
        bmesh.update_edit_mesh(me)

    def kept(f):
        return all(keep[v.index] for v in f.verts)

    # smart_project sizes islands by surface area: blow the face up on this throwaway copy first
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    centre = co[face & keep].mean(0)
    co[face & keep] = centre + (co[face & keep] - centre) * FACE_SCALE
    me.vertices.foreach_set("co", co.ravel())
    select(kept)
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=MARGIN, scale_to_bounds=True)
    bpy.ops.object.mode_set(mode="OBJECT")
    luv = np.empty(len(me.loops) * 2, np.float32)
    uv.data.foreach_get("uv", luv.ravel())
    me.calc_loop_triangles()
    loops = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("loops", loops)
    tri_uv = luv.reshape(-1, 2)[loops].reshape(-1, 3, 2).copy()
    tv = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tv)
    tri_uv[~keep[tv.reshape(-1, 3)].all(1)] = np.nan
    np.savez(a[1], uv=tri_uv)
    head = body.data.uv_layers.new(name="head")
    head.data.foreach_set("uv", luv.ravel())
    bpy.data.objects.remove(o)
    bpy.ops.wm.save_mainfile()
    print("WROTE", a[1])


main()
