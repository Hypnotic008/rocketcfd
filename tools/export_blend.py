"""Export every mesh of a Blender file (modifiers applied, world coordinates) to one .npz of
<name>_v (vertices) and <name>_f (triangles), for rocketcfd/refcad.py.

  blender -b --disable-autoexec cad/Starship-V3.blend --python tools/export_blend.py -- \
      cad/starship_export/starship_v3_parts.npz
"""
import bpy, numpy as np, sys
out = sys.argv[sys.argv.index("--") + 1]
dg = bpy.context.evaluated_depsgraph_get()
parts = {}
for o in bpy.data.objects:
    if o.type != 'MESH':
        continue
    ev = o.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    M = np.array(o.matrix_world)
    V = np.array([(M @ np.append(v.co[:], 1.0))[:3] for v in me.vertices], np.float32)
    T = np.array([t.vertices[:] for t in me.loop_triangles], np.int32)
    key = o.name.replace(" ", "_")
    parts[key + "_v"] = V; parts[key + "_f"] = T
    print("EXPORT", o.name, V.shape, T.shape)
    ev.to_mesh_clear()
np.savez_compressed(out, **parts)
print("WROTE", out)
