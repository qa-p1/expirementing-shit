"""Track B: full build of the VANTA X-1 without Forma (headless Blender / bpy).

python3 build_B.py <out_dir>      (default ../out/B_custom)
"""
import os
import sys
import time

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_B_geo
import finish as F

OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else os.path.join(HERE, "..", "out", "B_custom"))
TEX = os.path.join(OUT, "textures")
WORK = os.path.join(OUT, "work")
os.makedirs(WORK, exist_ok=True)
T0 = time.time()

root = build_B_geo.build()
F.set_aux()
F.unwrap_atlases(mode="smart")
bakes = F.bake_all(res_scale=1.0, ao_scale=0.5, ao_samples=48, cache=os.path.join(WORK, "bake_LOD0.npz"))
tex = F.build_textures(bakes, TEX)
del bakes
F.build_materials(tex)
cols = F.make_collisions(root)

stats = {"track": "B", "lods": {}, "textures": {m: {k: v for k, v in s.items() if k != "_paths"} for m, s in tex.items()}}
stats["lods"]["LOD0"] = F.node_stats()
lod0_blend = os.path.join(WORK, "vanta_x1_LOD0.blend")
bpy.ops.wm.save_as_mainfile(filepath=lod0_blend)
F.export_glb(os.path.join(OUT, "vanta_x1.glb"))
bpy.ops.wm.open_mainfile(filepath=lod0_blend)
F.export_fbx(os.path.join(OUT, "vanta_x1.fbx"))

for lvl, ratio, tscale in ((1, 0.5, 0.5), (2, 0.2, 0.25), (3, 0.05, 0.125)):
    bpy.ops.wm.open_mainfile(filepath=lod0_blend)
    F.remove_collisions()
    F.decimate_all(ratio)
    F.swap_texture_res(os.path.join(OUT, "textures_lod", f"LOD{lvl}"), tscale)
    stats["lods"][f"LOD{lvl}"] = F.node_stats()
    F.export_glb(os.path.join(OUT, f"vanta_x1_LOD{lvl}.glb"))

stats["build_seconds"] = round(time.time() - T0, 1)
F.write_json(os.path.join(OUT, "stats.json"), stats)
print("DONE B", stats["build_seconds"], "s")
