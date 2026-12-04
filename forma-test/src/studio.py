"""Shared studio + camera setup for both tracks (Cycles, AgX, reflective floor, 3-point softboxes)."""
import math
import bpy
from mathutils import Vector

# camera presets (Blender Z-up frame, car front = -Y).  name: (location, target, focal length mm)
SHOTS = {
    "front34":   ((-4.6, -5.6, 1.55), (0.0, -0.15, 0.50), 50),
    "rear34":    ((4.8, 5.4, 1.65), (0.0, 0.25, 0.52), 50),
    "side":      ((-9.5, 0.10, 0.62), (0.0, 0.10, 0.56), 50),
    "front":     ((0.0, -8.8, 0.75), (0.0, 0.0, 0.55), 50),
    "rear":      ((0.0, 8.8, 0.80), (0.0, 0.0, 0.58), 50),
    "top":       ((0.0, 0.10, 11.0), (0.0, 0.10, 0.0), 50),
    "hero":      ((-3.3, -4.1, 0.32), (0.05, -0.30, 0.55), 30),
    "wheel":     ((-1.85, -2.00, 0.42), (0.92, -1.375, 0.33), 55),
    "interior":  ((-1.55, -1.05, 1.42), (0.15, -0.30, 0.72), 30),
    "wire":      ((-4.6, -5.6, 1.55), (0.0, -0.15, 0.50), 50),
    "clay":      ((-4.6, -5.6, 1.55), (0.0, -0.15, 0.50), 50),
}


def look_at(ob, target):
    d = Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def setup_render(samples=128, res=(1920, 1080), denoise=True):
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.cycles.samples = samples
    s.cycles.use_adaptive_sampling = True
    s.cycles.adaptive_threshold = 0.02
    s.cycles.use_denoising = denoise
    s.cycles.max_bounces = 8
    s.cycles.glossy_bounces = 4
    s.cycles.transmission_bounces = 8
    s.cycles.transparent_max_bounces = 8
    s.cycles.caustics_reflective = False
    s.cycles.caustics_refractive = False
    s.cycles.blur_glossy = 1.0
    s.render.resolution_x, s.render.resolution_y = res
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "PNG"
    s.view_settings.view_transform = "AgX"
    try:
        s.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass
    s.render.film_transparent = False


def _emission_mat(name, strength, color=(1, 1, 1)):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def setup_studio():
    """Dark gradient cyclorama with glossy floor + key/fill/rim softboxes + overhead strip."""
    # world: dark vertical gradient (used for reflections / background beyond the cyc)
    w = bpy.data.worlds.new("Studio")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.45
    ramp.color_ramp.elements[0].color = (0.004, 0.004, 0.006, 1)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (0.05, 0.05, 0.06, 1)
    mapr = nt.nodes.new("ShaderNodeMapRange")
    mapr.inputs["From Min"].default_value = -1; mapr.inputs["From Max"].default_value = 1
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], mapr.inputs["Value"])
    nt.links.new(mapr.outputs[0], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(bg.outputs[0], out.inputs["Surface"])

    # cyclorama: floor that curves up into a back wall, all around (big bowl)
    bpy.ops.mesh.primitive_circle_add(vertices=96, radius=16, fill_type="NGON", location=(0, 0, 0))
    floor = bpy.context.object; floor.name = "Cyc"
    fm = bpy.data.materials.new("CycFloor"); fm.use_nodes = True
    nt = fm.node_tree
    p = nt.nodes["Principled BSDF"]
    # radial gradient: lighter under the car, falling to near-black at the edges
    tc = nt.nodes.new("ShaderNodeTexCoord")
    grad = nt.nodes.new("ShaderNodeTexGradient"); grad.gradient_type = "SPHERICAL"
    mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (0.11, 0.11, 0.11)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.003, 0.003, 0.004, 1)
    ramp.color_ramp.elements[1].color = (0.045, 0.045, 0.05, 1)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs[0], grad.inputs["Vector"])
    nt.links.new(grad.outputs["Fac"], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.16
    p.inputs["Specular IOR Level"].default_value = 0.5
    floor.data.materials.append(fm)

    # backdrop wall (dark gradient), far behind for every shot is handled by world gradient
    lights = []

    def area(name, loc, target, size, energy, shape="RECTANGLE", size_y=None, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.shape = shape
        ld.size = size
        if size_y:
            ld.size_y = size_y
        ld.energy = energy
        ld.color = color
        ob = bpy.data.objects.new(name, ld)
        bpy.context.scene.collection.objects.link(ob)
        ob.location = loc
        look_at(ob, target)
        lights.append(ob)
        return ob

    area("Key", (-4.5, -4.0, 4.2), (0, 0, 0.5), 3.0, 1700, size_y=2.0)
    area("Fill", (5.0, -2.5, 2.2), (0, 0, 0.5), 3.0, 450, size_y=2.0, color=(0.85, 0.9, 1.0))
    area("Rim", (1.5, 6.5, 3.0), (0, 0, 0.6), 4.0, 1500, size_y=1.0)
    area("TopStrip", (0, 0, 4.8), (0, 0, 0), 6.5, 600, size_y=0.9)
    return floor


def add_camera(shot):
    loc, tgt, lens = SHOTS[shot]
    cam_d = bpy.data.cameras.new("Cam_" + shot)
    cam_d.lens = lens
    cam_d.clip_start = 0.05
    cam_d.clip_end = 200
    cam = bpy.data.objects.new("Cam_" + shot, cam_d)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = loc
    look_at(cam, tgt)
    if shot == "top":
        cam.rotation_euler = (0, 0, math.radians(90))
    bpy.context.scene.camera = cam
    return cam
