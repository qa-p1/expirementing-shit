"""Quick clay preview of a .blend or .glb: python3 preview_clay.py in.(blend|glb) out_prefix [shots...]"""
import sys, os
import bpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio

src, prefix = sys.argv[1], sys.argv[2]
shots = sys.argv[3:] or ["front34", "side", "rear34", "top"]
if src.endswith(".blend"):
    bpy.ops.wm.open_mainfile(filepath=src)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=src)
    # glTF importer converts back to Blender Z-up automatically
clay = bpy.data.materials.new("Clay"); clay.use_nodes = True
clay.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.55, 0.55, 0.56, 1)
clay.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.45
for o in list(bpy.data.objects):
    if o.type == "MESH":
        o.data.materials.clear(); o.data.materials.append(clay)
studio.setup_render(samples=24, res=(960, 540))
studio.setup_studio()
for sh in shots:
    studio.add_camera(sh)
    bpy.context.scene.render.filepath = f"{prefix}_{sh}.png"
    bpy.ops.render.render(write_still=True)
