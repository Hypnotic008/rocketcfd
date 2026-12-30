"""Headless Blender Cycles scene for rocketcfd LAVA renders.

Invoked as:
  blender --background --python rocketcfd/blender/lava_scene.py -- --preset reentry_lava --aoa 5.0 ...

Presets
  reentry_lava   white studio booster (vertical, tilted by simulated AoA), sky-blue backdrop,
                 self-shadowed vorticity volume (purple->magenta->orange->yellow) with engine-bay fade
  hotstage_lava  white stack, hot exhaust emission (cream->orange->crimson) + cyan displaced-air volume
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
    out = dict(preset="reentry_lava", vdb="", out="", width=1080, height=1350, samples=64,
               frame=1, mesh_dir="", device="auto", aoa=5.0, vertical=1, close_up=0, gap=0.0)
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            key = a[2:].replace("-", "_")
            val = argv[i + 1]
            if key in ("width", "height", "samples", "frame", "vertical", "close_up"):
                val = int(val)
            elif key in ("aoa", "gap"):
                val = float(val)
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
    scene.cycles.volume_step_rate = 0.5
    scene.cycles.volume_max_steps = 512
    scene.cycles.volume_bounces = 4
    scene.cycles.max_bounces = 8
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


def _studio_lights(centre, span):
    bpy.ops.object.light_add(type="SUN", location=(centre.x + 30, centre.y - 40, centre.z + 45))
    sun = bpy.context.object
    sun.data.energy = 4.4
    sun.data.angle = math.radians(3.5)
    sun.rotation_euler = (math.radians(48), math.radians(20), math.radians(32))

    bpy.ops.object.light_add(type="AREA", location=(centre.x - 0.8 * span, centre.y + 0.9 * span, centre.z + 0.4 * span))
    area = bpy.context.object
    area.data.energy = 14000.0
    area.data.size = 0.8 * span
    area.data.color = (0.90, 0.95, 1.0)
    direction = centre - area.location
    area.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _white_material():
    mat = bpy.data.materials.new("studio_white")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.95, 0.96, 0.97, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.42
    bsdf.inputs["Specular IOR Level"].default_value = 0.30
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


def _pick_vdb_paths(path, preset):
    if not path:
        return {}
    folder = os.path.dirname(os.path.abspath(path))
    stem = os.path.splitext(os.path.basename(path))[0]
    def sib(name):
        p = os.path.join(folder, f"{stem}_{name}.vdb")
        return p if os.path.exists(p) and os.path.getsize(p) > 500 else None

    picked = {}
    if preset == "reentry_lava":
        vort = sib("vorticity")
        if vort:
            picked["vorticity"] = vort
        elif os.path.exists(path):
            picked["primary"] = path
    else:
        for k in ("exhaust", "T", "vorticity", "grad_rho"):
            p = sib(k)
            if p:
                picked[k] = p
        if not picked and os.path.exists(path):
            picked["primary"] = path
    return picked


def _load_volume(path, name="lava_vol"):
    before = set(bpy.data.objects)
    bpy.ops.object.volume_import(filepath=path, align="WORLD")
    for o in bpy.data.objects:
        if o not in before and o.type == "VOLUME":
            o.name = name
            o.data.grids.load()
            return o
    return None


def _reentry_vorticity_material(volume):
    """NASA LAVA style: transparent freestream, faded engine-bay skirt so chine & grid-fin vortices pop."""
    mat = bpy.data.materials.new("lava_reentry_vort")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    attr = nt.nodes.new("ShaderNodeAttribute")
    names = [g.name for g in volume.data.grids]
    grid_name = names[0] if names else "vorticity"
    attr.attribute_name = grid_name

    # Normalized vorticity (0..1): ambient air < 0.055 -> 0.0 (transparent)
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.interpolation_type = "SMOOTHSTEP"
    mr.inputs["From Min"].default_value = 0.055
    mr.inputs["From Max"].default_value = 0.80
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = 1.0

    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = 1.05

    # Axial engine-bay fade in volume's local object coordinates (X = booster axial station in meters)
    # Engines are at x = 0..10 m -> attenuate to 0.18x so chine vortices (x = 12..65 m) & grid fins (x = 62..72 m) stand out!
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    fade = nt.nodes.new("ShaderNodeMapRange")
    fade.clamp = True
    fade.interpolation_type = "SMOOTHSTEP"
    fade.inputs["From Min"].default_value = 4.0
    fade.inputs["From Max"].default_value = 18.0
    fade.inputs["To Min"].default_value = 0.16
    fade.inputs["To Max"].default_value = 1.25

    mul_fade = nt.nodes.new("ShaderNodeMath")
    mul_fade.operation = "MULTIPLY"

    mul_d = nt.nodes.new("ShaderNodeMath")
    mul_d.operation = "MULTIPLY"
    mul_d.inputs[1].default_value = 1.65

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.30, 0.10, 0.62, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (1.00, 0.94, 0.35, 1.0)
    e1 = ramp.color_ramp.elements.new(0.28)
    e1.color = (0.68, 0.18, 0.56, 1.0)
    e2 = ramp.color_ramp.elements.new(0.60)
    e2.color = (0.96, 0.44, 0.22, 1.0)
    e3 = ramp.color_ramp.elements.new(0.84)
    e3.color = (1.00, 0.78, 0.24, 1.0)

    vol.inputs["Density Attribute"].default_value = ""
    vol.inputs["Anisotropy"].default_value = 0.25
    vol.inputs["Emission Strength"].default_value = 0.0

    nt.links.new(attr.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], pw.inputs[0])
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["X"], fade.inputs["Value"])
    nt.links.new(pw.outputs["Value"], mul_fade.inputs[0])
    nt.links.new(fade.outputs["Result"], mul_fade.inputs[1])
    nt.links.new(mul_fade.outputs["Value"], mul_d.inputs[0])
    nt.links.new(mul_d.outputs["Value"], vol.inputs["Density"])
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], vol.inputs["Color"])
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])

    volume.data.materials.clear()
    volume.data.materials.append(mat)
    return mat


def _hotstage_material(volume, role="plume"):
    mat = bpy.data.materials.new(f"lava_hotstage_{role}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    attr = nt.nodes.new("ShaderNodeAttribute")
    names = [g.name for g in volume.data.grids]
    attr.attribute_name = names[0] if names else "density"

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.interpolation_type = "SMOOTHSTEP"

    if role == "air":
        mr.inputs["From Min"].default_value = 0.08
        mr.inputs["From Max"].default_value = 0.75
        mul_d = nt.nodes.new("ShaderNodeMath")
        mul_d.operation = "MULTIPLY"
        mul_d.inputs[1].default_value = 0.8
        vol.inputs["Color"].default_value = (0.35, 0.84, 0.90, 1.0)
        vol.inputs["Density Attribute"].default_value = ""
        vol.inputs["Emission Strength"].default_value = 0.0
        nt.links.new(attr.outputs["Fac"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], mul_d.inputs[0])
        nt.links.new(mul_d.outputs["Value"], vol.inputs["Density"])
    else:
        mr.inputs["From Min"].default_value = 0.06
        mr.inputs["From Max"].default_value = 0.82
        mul_d = nt.nodes.new("ShaderNodeMath")
        mul_d.operation = "MULTIPLY"
        mul_d.inputs[1].default_value = 2.6
        mul_e = nt.nodes.new("ShaderNodeMath")
        mul_e.operation = "MULTIPLY"
        mul_e.inputs[1].default_value = 4.2
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.45, 0.04, 0.02, 1.0)
        ramp.color_ramp.elements[1].position = 1.0
        ramp.color_ramp.elements[1].color = (1.00, 0.94, 0.78, 1.0)
        mid = ramp.color_ramp.elements.new(0.45)
        mid.color = (1.00, 0.34, 0.04, 1.0)
        vol.inputs["Density Attribute"].default_value = ""
        nt.links.new(attr.outputs["Fac"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], mul_d.inputs[0])
        nt.links.new(mul_d.outputs["Value"], vol.inputs["Density"])
        nt.links.new(mr.outputs["Result"], mul_e.inputs[0])
        nt.links.new(mul_e.outputs["Value"], vol.inputs["Emission Strength"])
        nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], vol.inputs["Color"])
        nt.links.new(ramp.outputs["Color"], vol.inputs["Emission Color"])

    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    volume.data.materials.clear()
    volume.data.materials.append(mat)
    return mat


def _bounds(objects):
    bpy.context.view_layer.update()
    pts = []
    for o in objects:
        for c in o.bound_box:
            pts.append(o.matrix_world @ Vector(c))
    if not pts:
        return Vector((0, 0, 0)), 10.0
    xs = [p.x for p in pts]; ys = [p.y for p in pts]; zs = [p.z for p in pts]
    centre = Vector(((min(xs)+max(xs))/2, (min(ys)+max(ys))/2, (min(zs)+max(zs))/2))
    span = max(max(xs)-min(xs), max(ys)-min(ys), max(zs)-min(zs), 1.0)
    return centre, span


def _camera(preset, targets, vertical=1, close_up=0, gap=0.0):
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    bpy.context.scene.camera = cam
    cam.data.lens = 55
    cam.data.sensor_fit = "AUTO"
    cam.data.sensor_width = 36
    centre, span = _bounds(targets)
    if preset == "hotstage_lava" and close_up:
        # frame the ring, the vents, and the bells: ship aft is at 72.3 + gap
        focus = Vector((72.3 + 0.5 * float(gap), 0.0, 0.0))
        cam.data.lens = 50
        cam.location = focus + Vector((7.5, -15.5, 6.2))
        direction = focus - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        cam.data.clip_end = 200.0
        return cam
    if preset == "hotstage_lava":
        dist = 1.45 * span
        cam.location = centre + Vector((0.45 * dist, -0.82 * dist, 0.36 * dist))
    elif vertical:
        # Vertical AoA-tilted booster: 3/4 view showing chines, grid fins at top, engines at bottom, and full wake
        dist = 1.62 * span
        cam.location = centre + Vector((0.36 * dist, -0.92 * dist, 0.14 * dist))
    else:
        dist = 1.48 * span
        cam.location = centre + Vector((-0.38 * dist, -0.88 * dist, 0.30 * dist))
    direction = centre - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam.data.clip_end = max(300.0, 10.0 * span)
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
    scene.render.filepath = os.path.abspath(args["out"])
    scene.render.film_transparent = False

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        pass
    scene.view_settings.exposure = 0.25

    if args["preset"] == "hotstage_lava":
        _world((0.86, 0.88, 0.90), 1.0)
    else:
        _world((0.52, 0.82, 0.98), 1.25)

    mat = _white_material()
    meshes = _import_meshes(args.get("mesh_dir", ""), mat)
    picked = _pick_vdb_paths(args["vdb"], args["preset"])
    vols = []
    if args["preset"] == "reentry_lava":
        vpath = picked.get("vorticity") or picked.get("primary")
        if vpath:
            v = _load_volume(vpath, "reentry_vorticity")
            if v:
                _reentry_vorticity_material(v)
                vols.append(v)
    else:
        ppath = picked.get("T") or picked.get("exhaust") or picked.get("vorticity") or picked.get("primary")
        if ppath:
            v = _load_volume(ppath, "hotstage_plume")
            if v:
                _hotstage_material(v, "plume")
                vols.append(v)
        apath = picked.get("grad_rho")
        if apath and apath != ppath:
            v2 = _load_volume(apath, "hotstage_air")
            if v2:
                _hotstage_material(v2, "air")
                vols.append(v2)

    # Reorient CAD + VDB together: vertical (engines down at z=0, grid fins up at z=71m) tilted by simulated AoA
    vertical = int(args.get("vertical", 1)) if args["preset"] == "reentry_lava" else 0
    if vertical:
        aoa_deg = float(args.get("aoa", 5.0))
        bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0, 0, 0))
        root = bpy.context.object
        root.name = "vehicle_root"
        for o in meshes + vols:
            o.parent = root
        # +X (booster axis, engines->top) rotated -90 deg around Y points straight UP (+Z);
        # adding +aoa_deg tilts the booster by its simulated AoA off vertical!
        root.rotation_euler = (0.0, math.radians(-90.0 + aoa_deg), 0.0)
        bpy.context.view_layer.update()

    targets = meshes if meshes else vols
    centre, span = _bounds(targets)
    _studio_lights(centre, span)
    _camera(args["preset"], targets, vertical=vertical,
            close_up=int(args.get("close_up", 0)), gap=float(args.get("gap", 0.0)))

    if args["preset"] == "hotstage_lava":
        bpy.ops.mesh.primitive_plane_add(size=max(60.0, 4.0 * span), location=(centre.x, centre.y, centre.z - 0.55 * span))
        ground = bpy.context.object
        gmat = bpy.data.materials.new("ground")
        gmat.use_nodes = True
        gmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.90, 0.91, 0.92, 1.0)
        gmat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.85
        ground.data.materials.append(gmat)

    bpy.ops.render.render(write_still=True)
    print("wrote", scene.render.filepath, flush=True)


if __name__ == "__main__":
    build(_parse(_argv()))
