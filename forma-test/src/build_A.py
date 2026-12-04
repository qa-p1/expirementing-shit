"""Track A post-process: Forma scene GLB -> game-ready VANTA X-1 (bpy).

Forma produced the geometry (vanta_x1.forma: lofts, sweeps, revolves, booleans, subsurf,
mirror, pattern_radial), its LSCM `unwrap` UVs, smooth normals and QEM LODs.
Forma has no image textures, node pivots or hierarchy, so this script:
  * joins Forma parts into the required nodes and sets pivots / parenting,
  * re-packs Forma's UV islands into per-material atlases (islands kept),
  * runs the shared procedural texture pipeline (finish.py / texgen.py),
  * adds collision hulls and exports GLB / FBX / LOD GLBs.
python3 build_A.py <out_dir>
"""
import json
import math
import os
import re
import sys
import time

import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import design as D
import finish as F

OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else os.path.join(HERE, "..", "out", "A_forma"))
WORK = os.path.join(OUT, "work")
T0 = time.time()

GROUPS = {
    "Body": ["body", "body_splitter", "body_canards", "body_diffuser", "body_sideblades", "body_mirrors", "body_buttress",
             "body_scoop", "body_grilles", "body_exhaust", "body_engine", "body_runners"],
    "Glass": ["glass", "glass_louvers"],
    "Door_L": ["door_l"], "Door_R": ["door_r"], "Door_L_Glass": ["door_l_glass"], "Door_R_Glass": ["door_r_glass"],
    "Wing": ["wing"], "Interior": ["interior"], "SteeringWheel": ["steeringwheel"],
    "Lights_Front": ["lights_front"], "Lights_Rear": ["lights_rear"],
}
for t in ("fl", "fr", "rl", "rr"):
    T = t.upper()
    GROUPS[f"Wheel_{T}"] = [f"wheel_{t}", f"tire_{t}"]
    GROUPS[f"Brake_{T}"] = [f"brake_{t}"]
    GROUPS[f"Caliper_{T}"] = [f"caliper_{t}"]


def join(objs, name):
    target = objs[0]
    if len(objs) > 1:
        with bpy.context.temp_override(active_object=target, selected_editable_objects=objs, selected_objects=objs):
            bpy.ops.object.join()
    target.name = name; target.data.name = name
    return target


def set_pivot(ob, pivot):
    ob.data.transform(ob.matrix_basis)
    ob.matrix_basis = Matrix.Identity(4)
    ob.data.transform(Matrix.Translation(-Vector(pivot)))
    ob.location = pivot


def load_forma(glb, lod_ratio=None, skipped=()):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb, merge_vertices=False)
    # glTF importer already converted Forma's Y-up GLB back to the Z-up modelling frame
    for o in list(bpy.data.objects):
        if o.type == "MESH":
            o.data.transform(o.matrix_world)
            o.parent = None
            o.matrix_world = Matrix.Identity(4)
        elif o.type == "EMPTY":
            bpy.data.objects.remove(o, do_unlink=True)
    # canonical material per base name (Forma emits one material per part)
    for o in bpy.data.objects:
        for slot in o.material_slots:
            if slot.material:
                base = re.sub(r"\.\d+$", "", slot.material.name)
                m = bpy.data.materials.get(base) or bpy.data.materials.new(base)
                slot.material = m
    # Forma's decimate failed --strict on a few parts: decimate those in Blender instead
    if lod_ratio:
        for n in skipped:
            o = bpy.data.objects.get(n)
            if o and len(o.data.polygons) > 120:
                d = o.modifiers.new("lod", "DECIMATE"); d.ratio = lod_ratio; d.use_collapse_triangulate = True
                with bpy.context.temp_override(object=o, active_object=o):
                    bpy.ops.object.modifier_apply(modifier="lod")
    nodes = {}
    for node, parts in GROUPS.items():
        objs = [bpy.data.objects[p] for p in parts if p in bpy.data.objects]
        if objs:
            nodes[node] = join(objs, node)
    # pivots + hierarchy
    root = bpy.data.objects.new("VANTA_X1", None)
    bpy.context.scene.collection.objects.link(root)
    for side, sx in (("L", 1), ("R", -1)):
        hinge = (sx * D.DOOR_HINGE[0], D.DOOR_HINGE[1], D.DOOR_HINGE[2])
        set_pivot(nodes[f"Door_{side}"], hinge)
        set_pivot(nodes[f"Door_{side}_Glass"], hinge)
        nodes[f"Door_{side}_Glass"].parent = nodes[f"Door_{side}"]
        nodes[f"Door_{side}_Glass"].location = (0, 0, 0)
    for tag, t, y, xw in (("F", D.TIRE_F, D.Y_FA, D.X_WF), ("R", D.TIRE_R, D.Y_RA, D.X_WR)):
        for side, sx in (("L", 1), ("R", -1)):
            hub = (sx * xw, y, t["r"])
            for k in ("Wheel", "Brake", "Caliper"):
                set_pivot(nodes[f"{k}_{tag}{side}"], hub)
            nodes[f"Brake_{tag}{side}"].parent = nodes[f"Wheel_{tag}{side}"]
            nodes[f"Brake_{tag}{side}"].location = (0, 0, 0)
    sw = nodes["SteeringWheel"]
    set_pivot(sw, (0.30, -0.50, 0.76))
    for n, o in nodes.items():
        if o.parent is None:
            o.parent = root
    return root


def finish_level(root, tex_dir, res_scale, ao_samples, cache=None):
    F.set_aux()
    F.unwrap_atlases(mode="pack")
    bakes = F.bake_all(res_scale=res_scale, ao_scale=0.5, ao_samples=ao_samples, cache=cache)
    tex = F.build_textures(bakes, tex_dir)
    del bakes
    F.build_materials(tex)
    return tex


if __name__ == "__main__":
    skipped = json.load(open(os.path.join(OUT, "forma_lod_skipped.json")))
    stats = {"track": "A", "lods": {}}
    root = load_forma(os.path.join(WORK, "forma_scene.glb"))
    tex = finish_level(root, os.path.join(OUT, "textures"), 1.0, 48, os.path.join(WORK, "bake_LOD0.npz"))
    stats["textures"] = {m: {k: v for k, v in s.items() if k != "_paths"} for m, s in tex.items()}
    F.make_collisions(root)
    stats["lods"]["LOD0"] = F.node_stats()
    blend = os.path.join(WORK, "vanta_x1_LOD0.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    F.export_glb(os.path.join(OUT, "vanta_x1.glb"))
    bpy.ops.wm.open_mainfile(filepath=blend)
    F.export_fbx(os.path.join(OUT, "vanta_x1.fbx"))
    for lvl, ratio, scale in ((1, 0.5, 0.5), (2, 0.2, 0.25), (3, 0.05, 0.125)):
        root = load_forma(os.path.join(WORK, f"forma_scene_LOD{lvl}.glb"), ratio, skipped.get(f"LOD{lvl}", []))
        finish_level(root, os.path.join(OUT, "textures_lod", f"LOD{lvl}"), scale, 24, os.path.join(WORK, f"bake_LOD{lvl}.npz"))
        stats["lods"][f"LOD{lvl}"] = F.node_stats()
        F.export_glb(os.path.join(OUT, f"vanta_x1_LOD{lvl}.glb"))
    stats["build_seconds"] = round(time.time() - T0, 1)
    F.write_json(os.path.join(OUT, "stats.json"), stats)
    print("DONE A", stats["build_seconds"], "s")
