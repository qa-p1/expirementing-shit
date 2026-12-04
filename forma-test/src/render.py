"""Beauty renders for one track (identical cameras/lighting for A and B).

python3 render.py <track_dir> <label> [--shots a,b] [--turntable] [--fast]
Writes <track_dir>/renders/*.png, texture_sheet.png, uv_body.png, turntable.mp4/.gif
"""
import math
import os
import subprocess
import sys

import bpy
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import studio

TRACK = os.path.abspath(sys.argv[1])
LABEL = sys.argv[2]
ARGS = sys.argv[3:]
FAST = "--fast" in ARGS
SHOTS = ["front34", "rear34", "side", "front", "rear", "top", "hero", "wheel", "interior", "wire", "clay"]
for a in ARGS:
    if a.startswith("--shots="):
        SHOTS = a.split("=", 1)[1].split(",") if a.split("=", 1)[1] else []
R = os.path.join(TRACK, "renders")
os.makedirs(R, exist_ok=True)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def load():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.join(TRACK, "vanta_x1.glb"))
    for o in list(bpy.data.objects):
        if o.name.startswith("UCX_"):
            bpy.data.objects.remove(o, do_unlink=True)
    for m in bpy.data.materials:
        if m.name.startswith("glass"):
            m.surface_render_method = "BLENDED"
    studio.setup_studio()
    studio.setup_render(samples=32 if FAST else 128, res=(960, 540) if FAST else (1920, 1080))
    bpy.context.scene.render.use_persistent_data = True


def car_meshes():
    return [o for o in bpy.data.objects if o.type == "MESH" and o.name != "Cyc"]


def label(path, text):
    im = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, max(16, im.size[0] // 60))
    d.text((24, im.size[1] - 24), text, fill=(200, 200, 205), font=f, anchor="ls")
    im.save(path)


def render(shot, name=None):
    studio.add_camera(shot)
    p = os.path.join(R, f"{name or shot}.png")
    bpy.context.scene.render.filepath = p
    bpy.ops.render.render(write_still=True)
    label(p, f"VANTA X-1  |  {LABEL}  |  {name or shot}")
    print("rendered", p, flush=True)


def clay_on():
    clay = bpy.data.materials.new("Clay"); clay.use_nodes = True
    b = clay.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.42, 0.42, 0.43, 1); b.inputs["Roughness"].default_value = 0.5
    saved = {}
    for o in car_meshes():
        saved[o.name] = [s.material for s in o.material_slots]
        for s in o.material_slots:
            if not (s.material and s.material.name.startswith(("glass", "Glass"))):
                s.material = clay
    return saved


def restore(saved):
    for o in car_meshes():
        for s, m in zip(o.material_slots, saved.get(o.name, [])):
            s.material = m


def wire_on():
    wm = bpy.data.materials.new("Wire"); wm.use_nodes = True
    nt = wm.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.25, 1.0, 0.2, 1); em.inputs["Strength"].default_value = 2.0
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    made = []
    for o in car_meshes():
        w = o.copy(); w.data = o.data.copy(); w.name = o.name + "_wire"
        bpy.context.scene.collection.objects.link(w)
        w.parent = o.parent; w.matrix_world = o.matrix_world.copy()
        w.data.materials.clear(); w.data.materials.append(wm)
        m = w.modifiers.new("w", "WIREFRAME"); m.thickness = 0.0012; m.use_replace = True; m.use_even_offset = False
        made.append(w)
    return made


def texture_sheet():
    tex = os.path.join(TRACK, "textures")
    files = sorted(f for f in os.listdir(tex) if f.endswith(".png"))
    mats = sorted({f.rsplit("_", 1)[0] for f in files})
    kinds = ["basecolor", "normal", "orm", "emissive"]
    cell = 300
    W, H = 160 + cell * 4, 60 + cell * len(mats)
    sheet = Image.new("RGB", (W, H), (18, 18, 22))
    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(FONT, 18); fs = ImageFont.truetype(FONT, 13)
    d.text((10, 20), f"VANTA X-1 | {LABEL} | texture maps (BaseColor sRGB, Normal OpenGL, ORM = AO/Rough/Metal, Emissive)", fill=(220, 220, 225), font=f)
    for j, k in enumerate(kinds):
        d.text((160 + j * cell + 8, 44), k, fill=(180, 180, 190), font=fs)
    for i, m in enumerate(mats):
        d.text((10, 60 + i * cell + cell // 2), m, fill=(220, 220, 225), font=f)
        for j, k in enumerate(kinds):
            p = os.path.join(tex, f"{m}_{k}.png")
            if os.path.exists(p):
                im = Image.open(p)
                res = im.size[0]
                im = im.convert("RGB").resize((cell - 8, cell - 8), Image.LANCZOS)
                sheet.paste(im, (160 + j * cell + 4, 60 + i * cell + 4))
                d.text((160 + j * cell + 10, 60 + i * cell + cell - 24), f"{res}px", fill=(255, 255, 255), font=fs)
    sheet.save(os.path.join(R, "texture_sheet.png"))


def uv_layout():
    """UV0 layout of every face that uses the body paint atlas (4096 px)."""
    S = 2048
    img = Image.new("RGB", (S, S), (12, 12, 16))
    d = ImageDraw.Draw(img)
    for o in car_meshes():
        me = o.data
        uv = me.uv_layers[0].data if me.uv_layers else None
        if uv is None:
            continue
        idx = [i for i, s in enumerate(o.material_slots) if s.material and s.material.name.startswith("paint")]
        for p in me.polygons:
            if p.material_index not in idx:
                continue
            pts = [(uv[li].uv.x * S, (1 - uv[li].uv.y) * S) for li in p.loop_indices]
            d.polygon(pts, fill=(60, 40, 95), outline=(170, 140, 255))
    f = ImageFont.truetype(FONT, 28)
    d.text((20, 20), f"VANTA X-1 | {LABEL} | UV0 body paint atlas (4096 px)", fill=(255, 255, 255), font=f)
    img.save(os.path.join(R, "uv_body.png"))


def turntable(n=72):
    sc = bpy.context.scene
    studio.setup_render(samples=24, res=(960, 540))
    tdir = os.path.join(R, "turntable_frames")
    os.makedirs(tdir, exist_ok=True)
    root = bpy.data.objects.get("VANTA_X1")
    pivot = bpy.data.objects.new("TT", None); sc.collection.objects.link(pivot)
    cam = studio.add_camera("front34")
    cam.parent = pivot
    for i in range(n):
        pivot.rotation_euler = (0, 0, 2 * math.pi * i / n)
        sc.render.filepath = os.path.join(tdir, f"f{i:03d}.png")
        bpy.ops.render.render(write_still=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", os.path.join(tdir, "f%03d.png"),
                    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "20",
                    os.path.join(R, "turntable.mp4")], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "18", "-i", os.path.join(tdir, "f%03d.png"),
                    "-vf", "scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=bayer",
                    os.path.join(R, "turntable.gif")], check=True)


if __name__ == "__main__":
    load()
    for sh in SHOTS:
        if sh == "clay":
            saved = clay_on(); render("clay"); restore(saved)
        elif sh == "wire":
            made = wire_on(); render("wire", "wireframe"); [bpy.data.objects.remove(w, do_unlink=True) for w in made]
        else:
            render(sh)
    if "--sheets" in ARGS:
        texture_sheet(); uv_layout()
    if "--turntable" in ARGS:
        turntable()
