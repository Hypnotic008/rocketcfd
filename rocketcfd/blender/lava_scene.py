"""Headless Blender Cycles scene for rocketcfd LAVA renders.

Invoked as:
  blender --background --python rocketcfd/blender/lava_scene.py -- --preset reentry_lava ...

Presets
  reentry_lava   white studio booster, vorticity/Q volume on a purple-yellow Mach ramp
  hotstage_lava  white stack, hot exhaust emission + cyan displaced-air volume
"""
import math
import os
import sys

import bpy
from mathutils import Vector


def _argv():
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1:]
    return []


def _parse(argv):
    out = dict(preset="reentry_lava", vdb="", out="", width=1280, height=720, samples=64,
               frame=1, mesh_dir="", device="auto")
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            key = a[2:].replace("-", "_")
            val = argv[i + 1]
            if key in ("width", "height", "samples", "frame"):
                val = int(val)
            out[key] = val
            i += 2
        else:
            i += 1
    return out


def _clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _device(prefer):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    chosen = "CPU"
    order = []
    if prefer in ("auto", "optix"):
        order.append("OPTIX")
    if prefer in ("auto", "cuda", "optix"):
        order.append("CUDA")
    for kind in order:
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == kind]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == kind
                chosen = kind
                break
        except Exception:
            continue
    scene.cycles.device = "GPU" if chosen != "CPU" else "CPU"
    scene.cycles.samples = 64
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.volume_step_rate = 1.0
    scene.cycles.volume_max_steps = 256
    # 6 GB laptop: modest tiles, leave headroom for the volume
    scene.cycles.tile_size = 256
    print(f"cycles device {chosen}", flush=True)
    return chosen


def _world(color, strength=1.0):
    world = bpy.data.worlds.new("lava_world")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (*color, 1.0)
    bg.inputs[1].default_value = strength


def _sun_and_area():
    bpy.ops.object.light_add(type="SUN", location=(8, -12, 18))
    sun = bpy.context.object
    sun.data.energy = 3.0
    sun.data.angle = math.radians(8)
    sun.rotation_euler = (math.radians(40), math.radians(15), math.radians(30))
    bpy.ops.object.light_add(type="AREA", location=(-10, 8, 6))
    area = bpy.context.object
    area.data.energy = 400
    area.data.size = 12
    area.rotation_euler = (math.radians(70), 0, math.radians(-40))


def _white_material():
    mat = bpy.data.materials.new("studio_white")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.92, 0.93, 0.94, 1)
    bsdf.inputs["Roughness"].default_value = 0.55
    bsdf.inputs["Specular IOR Level"].default_value = 0.25
    return mat


def _import_meshes(mesh_dir, mat):
    if not mesh_dir or not os.path.isdir(mesh_dir):
        return []
    objs = []
    for fn in sorted(os.listdir(mesh_dir)):
        path = os.path.join(mesh_dir, fn)
        before = set(bpy.data.objects)
        if fn.lower().endswith(".stl"):
            bpy.ops.wm.stl_import(filepath=path)
        elif fn.lower().endswith(".obj"):
            bpy.ops.wm.obj_import(filepath=path)
        else:
            continue
        for o in bpy.data.objects:
            if o not in before and o.type == "MESH":
                o.data.materials.clear()
                o.data.materials.append(mat)
                objs.append(o)
    return objs


def _import_vdb(path):
    if not path or not os.path.exists(path):
        # multi-grid fallback writes siblings; import every matching vdb
        folder = os.path.dirname(path) if path else ""
        stem = os.path.splitext(os.path.basename(path))[0] if path else ""
        found = []
        if folder and os.path.isdir(folder):
            for fn in sorted(os.listdir(folder)):
                if fn.startswith(stem) and fn.endswith(".vdb"):
                    found.append(os.path.join(folder, fn))
        return found
    return [path]


def _volume_object(paths):
    objs = []
    for p in paths:
        before = set(bpy.data.objects)
        bpy.ops.object.volume_import(filepath=p, align="WORLD")
        for o in bpy.data.objects:
            if o not in before and o.type == "VOLUME":
                o.data.grids.load()
                objs.append(o)
    return objs


def _ramp_material(volume, preset):
    mat = bpy.data.materials.new("lava_volume")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    attr = nt.nodes.new("ShaderNodeAttribute")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    # map a scalar attribute through the LAVA colour ramp
    if preset == "hotstage_lava":
        attr.attribute_name = "density"
        # cream -> orange -> crimson, with emission from temperature if present
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.95, 0.90, 0.75, 1)
        ramp.color_ramp.elements[1].position = 1.0
        ramp.color_ramp.elements[1].color = (0.45, 0.04, 0.03, 1)
        mid = ramp.color_ramp.elements.new(0.45)
        mid.color = (1.0, 0.35, 0.05, 1)
        vol.inputs["Density"].default_value = 4.0
        vol.inputs["Emission Strength"].default_value = 6.0
        vol.inputs["Blackbody Intensity"].default_value = 0.0
    else:
        attr.attribute_name = "density"
        # purple -> magenta -> orange -> yellow
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.35, 0.05, 0.65, 1)
        ramp.color_ramp.elements[1].position = 1.0
        ramp.color_ramp.elements[1].color = (1.0, 0.92, 0.15, 1)
        m1 = ramp.color_ramp.elements.new(0.35)
        m1.color = (0.85, 0.10, 0.55, 1)
        m2 = ramp.color_ramp.elements.new(0.65)
        m2.color = (1.0, 0.40, 0.08, 1)
        vol.inputs["Density"].default_value = 18.0
        vol.inputs["Emission Strength"].default_value = 1.2
    nt.links.new(attr.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], vol.inputs["Color"])
    nt.links.new(ramp.outputs["Color"], vol.inputs["Emission Color"])
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    volume.data.materials.append(mat)
    # density grid name: Blender uses the VDB grid name
    names = [g.name for g in volume.data.grids]
    if names:
        attr.attribute_name = names[0]
        vol.inputs["Density Attribute"].default_value = names[0]
    return mat


def _second_channel(volume, grid_name, color, density):
    """Add a second Principled Volume for the cyan displaced-air channel, mixed in."""
    mat = volume.data.materials[0]
    nt = mat.node_tree
    out = nt.nodes["Material Output"]
    base = [n for n in nt.nodes if n.type == "PRINCIPLED_VOLUME"][0]
    vol2 = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol2.inputs["Color"].default_value = (*color, 1)
    vol2.inputs["Density"].default_value = density
    vol2.inputs["Density Attribute"].default_value = grid_name
    add = nt.nodes.new("ShaderNodeAddShader")
    # disconnect existing volume link
    for link in list(nt.links):
        if link.to_node == out:
            nt.links.remove(link)
    nt.links.new(base.outputs["Volume"], add.inputs[0])
    nt.links.new(vol2.outputs["Volume"], add.inputs[1])
    nt.links.new(add.outputs["Shader"], out.inputs["Volume"])


def _bounds(objects):
    pts = []
    for o in objects:
        for c in o.bound_box:
            pts.append(o.matrix_world @ Vector(c))
    if not pts:
        return Vector((0, 0, 0)), 10.0
    arr = np_bounds(pts)
    return arr


def np_bounds(pts):
    xs = [p.x for p in pts]; ys = [p.y for p in pts]; zs = [p.z for p in pts]
    centre = Vector(((min(xs)+max(xs))/2, (min(ys)+max(ys))/2, (min(zs)+max(zs))/2))
    span = max(max(xs)-min(xs), max(ys)-min(ys), max(zs)-min(zs), 1.0)
    return centre, span


def _camera(preset, targets):
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    bpy.context.scene.camera = cam
    cam.data.lens = 50
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36
    centre, span = _bounds(targets)
    dist = 1.8 * span
    if preset == "hotstage_lava":
        cam.location = centre + Vector((0.55 * dist, -0.85 * dist, 0.35 * dist))
    else:
        cam.location = centre + Vector((-0.25 * dist, -0.95 * dist, 0.30 * dist))
    direction = centre - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam.data.clip_end = max(200.0, 8.0 * span)
    return cam


def build(args):
    _clear()
    _device(args["device"])
    scene = bpy.context.scene
    scene.render.resolution_x = int(args["width"])
    scene.render.resolution_y = int(args["height"])
    scene.render.resolution_percentage = 100
    scene.cycles.samples = int(args["samples"])
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = args["out"]
    scene.render.film_transparent = False
    if args["preset"] == "hotstage_lava":
        _world((0.78, 0.80, 0.82), 0.8)
    else:
        _world((0.55, 0.74, 0.92), 1.1)          # light sky blue
    _sun_and_area()
    mat = _white_material()
    meshes = _import_meshes(args.get("mesh_dir", ""), mat)
    paths = _import_vdb(args["vdb"])
    vols = _volume_object(paths)
    if vols:
        _ramp_material(vols[0], args["preset"])
        names = [g.name for g in vols[0].data.grids]
        if args["preset"] == "hotstage_lava":
            # cyan displaced air if a second grid or a sibling file is present
            air = None
            for v in vols:
                for g in v.data.grids:
                    if g.name in ("grad_rho", "air", "shock"):
                        air = g.name
            if air:
                _second_channel(vols[0], air, (0.25, 0.85, 0.90), 1.6)
            elif len(vols) > 1:
                _ramp_material(vols[1], "reentry_lava")
    _camera(args["preset"], meshes + vols)
    # ground plane for contact shadow, under the framed objects
    centre, span = _bounds(meshes + vols)
    bpy.ops.mesh.primitive_plane_add(size=max(40.0, 4.0 * span), location=(centre.x, centre.y, centre.z - 0.55 * span))
    ground = bpy.context.object
    gmat = bpy.data.materials.new("ground")
    gmat.use_nodes = True
    gmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.75, 0.78, 0.80, 1)
    gmat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    ground.data.materials.append(gmat)
    bpy.ops.render.render(write_still=True)
    print("wrote", args["out"], flush=True)


if __name__ == "__main__":
    build(_parse(_argv()))
