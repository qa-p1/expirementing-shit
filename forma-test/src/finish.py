"""Shared game-ready finishing pipeline (runs inside headless Blender / bpy).

Given a scene whose objects follow the VANTA X-1 naming contract and whose
material slots are named after texgen.MATERIALS, this module
  1. builds per-material UV atlases (Smart UV for Track B, or keeps Forma's LSCM
     islands and only re-packs them for Track A), margin >= 8 px,
  2. bakes object-space position / normal / per-object aux data and whole-car AO
     with Cycles into each material's atlas,
  3. turns those bakes into PBR texture sets with texgen (BaseColor sRGB,
     Normal OpenGL tangent-space, ORM, Emissive),
  4. builds glTF-compatible Principled materials, convex collision hulls,
  5. exports GLB (+FBX) and LODs and returns stats for the report.
"""
import json
import math
import os
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from scipy import ndimage

import texgen

UNIQUE_SKIP = ("Wheel_FR", "Wheel_RR", "Brake_FR", "Brake_RR", "Caliper_FR", "Caliper_RR", "Door_R_Glass")
UV_COPY = {"Wheel_FR": "Wheel_FL", "Wheel_RR": "Wheel_RL", "Brake_FR": "Brake_FL", "Brake_RR": "Brake_RL",
           "Caliper_FR": "Caliper_FL", "Caliper_RR": "Caliper_RL", "Door_R_Glass": "Door_L_Glass"}


def log(*a):
    print("[finish]", *a, flush=True)


def mesh_objects(include_col=False):
    return [o for o in bpy.data.objects if o.type == "MESH" and (include_col or not o.name.startswith("UCX_"))]


def tri_count(o):
    return sum(len(p.vertices) - 2 for p in o.data.polygons)


def res_for(mat):
    return texgen.RES.get(mat, 2048)


# ----------------------------------------------------------------------------- UVs

def _select_only(objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def resolve_pairs():
    """Only share UVs/textures between L/R copies when their topology really matches."""
    global UNIQUE_SKIP
    keep = []
    for dst_n, src_n in UV_COPY.items():
        d, s_ = bpy.data.objects.get(dst_n), bpy.data.objects.get(src_n)
        if d and s_ and len(d.data.polygons) == len(s_.data.polygons) and len(d.data.vertices) == len(s_.data.vertices):
            keep.append(dst_n)
    UNIQUE_SKIP = tuple(keep)
    log("uv-shared copies:", UNIQUE_SKIP)


def unwrap_atlases(mode="smart"):
    resolve_pairs()
    objs = [o for o in mesh_objects() if o.name not in UNIQUE_SKIP]
    for o in objs:
        if not o.data.uv_layers:
            o.data.uv_layers.new(name="UVMap")
    mats = sorted({s.material.name for o in objs for s in o.material_slots if s.material})
    for mname in mats:
        users = [o for o in objs if any(s.material and s.material.name == mname for s in o.material_slots)]
        if not users:
            continue
        margin_px = 12
        margin = margin_px / res_for(mname)
        _select_only(users)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="FACE")
        for o in users:
            bm = bmesh.from_edit_mesh(o.data)
            idx = [i for i, s in enumerate(o.material_slots) if s.material and s.material.name == mname]
            for f in bm.faces:
                f.select = f.material_index in idx
            bmesh.update_edit_mesh(o.data)
        # make the UV editor selection match the mesh selection
        bpy.context.scene.tool_settings.use_uv_select_sync = True
        if mode == "smart":
            bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=margin, area_weight=0.0,
                                     correct_aspect=True, scale_to_bounds=False)
        else:  # keep existing (Forma) islands, re-pack only
            pass
        if mode != "smart":
            bpy.ops.uv.average_islands_scale()  # Forma LSCM islands -> world-consistent texel density
        bpy.ops.uv.pack_islands(udim_source="CLOSEST_UDIM", rotate=True, margin_method="FRACTION",
                                margin=margin, shape_method="CONCAVE", scale=True)
        bpy.ops.object.mode_set(mode="OBJECT")
        log(f"uv atlas {mname}: {len(users)} objects")
    copy_uvs()


def copy_uvs():
    for dst_n, src_n in UV_COPY.items():
        if dst_n not in UNIQUE_SKIP:
            continue
        dst, src = bpy.data.objects.get(dst_n), bpy.data.objects.get(src_n)
        if not dst or not src:
            continue
        if not dst.data.uv_layers:
            dst.data.uv_layers.new(name="UVMap")
        su, du = src.data.uv_layers[0].data, dst.data.uv_layers[0].data
        if len(src.data.polygons) != len(dst.data.polygons):
            log("WARN uv copy topology mismatch", dst_n); continue
        for ps, pd in zip(src.data.polygons, dst.data.polygons):
            m = {src.data.loops[li].vertex_index: su[li].uv.copy() for li in ps.loop_indices}
            for li in pd.loop_indices:
                du[li].uv = m.get(dst.data.loops[li].vertex_index, Vector((0, 0)))


# ----------------------------------------------------------------------------- baking

def _bake_nodes(mat, img, kind):
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if kind == "AO":
        bs = nt.nodes.new("ShaderNodeBsdfDiffuse")
        nt.links.new(bs.outputs[0], out.inputs["Surface"])
    else:
        em = nt.nodes.new("ShaderNodeEmission")
        if kind == "POS":
            tc = nt.nodes.new("ShaderNodeTexCoord"); nt.links.new(tc.outputs["Object"], em.inputs["Color"])
        elif kind == "NRM":
            tc = nt.nodes.new("ShaderNodeTexCoord"); nt.links.new(tc.outputs["Normal"], em.inputs["Color"])
        elif kind == "AUX":
            at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_type = "OBJECT"; at.attribute_name = "vx_aux"
            nt.links.new(at.outputs["Vector"], em.inputs["Color"])
        elif kind == "MASK":
            em.inputs["Color"].default_value = (1, 1, 1, 1)
        nt.links.new(em.outputs[0], out.inputs["Surface"])
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.nodes.active = tex
    tex.select = True


def bake_all(res_scale=1.0, ao_scale=0.5, ao_samples=48, cache=None):
    """Bake POS/NRM/AUX/MASK at full res and AO at ao_scale. Returns {mat: {kind: array}}.
    With cache=<path.npz> an existing bake is reused (texture-only iterations) and new bakes are saved."""
    if cache and os.path.exists(cache):
        z = np.load(cache)
        out = {}
        for k in z.files:
            m, kind = k.rsplit("__", 1)
            out.setdefault(m, {})[kind] = z[k]
        log("bake cache hit", cache)
        return out
    res = _bake_all(res_scale, ao_scale, ao_samples)
    if cache:
        np.savez(cache, **{f"{m}__{k}": v.astype(np.float16 if k != "POS" else np.float32) for m, d in res.items() for k, v in d.items()})
    return res


def _bake_all(res_scale, ao_scale, ao_samples):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.render.bake.margin = 16
    sc.render.bake.margin_type = "EXTEND"
    sc.render.bake.use_clear = True
    if sc.world is None:
        sc.world = bpy.data.worlds.new("bakeworld")
    sc.world.light_settings.distance = 0.6
    objs = [o for o in mesh_objects() if o.name not in UNIQUE_SKIP]
    mats = sorted({s.material.name for o in objs for s in o.material_slots if s.material})
    out = {m: {} for m in mats}
    for kind in ("POS", "NRM", "AUX", "MASK", "AO"):
        imgs = {}
        for m in mats:
            r = int(res_for(m) * res_scale * (ao_scale if kind == "AO" else 1.0))
            img = bpy.data.images.new(f"bake_{m}_{kind}", r, r, alpha=True, float_buffer=True)
            img.colorspace_settings.name = "Non-Color"
            imgs[m] = img
            _bake_nodes(bpy.data.materials[m], img, kind)
        _select_only(objs)
        t = time.time()
        if kind == "AO":
            sc.cycles.samples = ao_samples
            bpy.ops.object.bake(type="AO", margin=16, use_clear=True)
        else:
            sc.cycles.samples = 1
            sc.render.bake.margin = 0 if kind == "MASK" else 16
            bpy.ops.object.bake(type="EMIT", margin=0 if kind == "MASK" else 16, use_clear=True)
        log(f"bake {kind} {time.time() - t:.1f}s")
        for m, img in imgs.items():
            w, h = img.size
            a = np.empty(w * h * 4, np.float32)
            img.pixels.foreach_get(a)
            out[m][kind] = a.reshape(h, w, 4)[..., :3].copy()  # drop alpha: ~25% less memory
            del a
            bpy.data.images.remove(img)
    return out


# ----------------------------------------------------------------------------- textures + materials

def build_textures(bakes, tex_dir, res_scale=1.0):
    os.makedirs(tex_dir, exist_ok=True)
    stats = {}
    for m, B in bakes.items():
        t = time.time()
        mask = B["MASK"][..., 0] > 0.5
        P = B["POS"][..., :3]
        N = B["NRM"][..., :3]
        aux = B["AUX"][..., :3]
        ao = B["AO"][..., 0]
        if ao.shape != mask.shape:
            ao = ndimage.zoom(ao, mask.shape[0] / ao.shape[0], order=1)
        aom = ao > 0.0
        ao = texgen.dilate_fill(ao, (aom & (ndimage.zoom(mask.astype(np.float32), 1, order=0) > 0)) | aom)
        ao = 0.25 + 0.75 * np.clip(ao, 0, 1)  # keep AO from crushing to black in deep cavities
        maps, st = texgen.generate(m, P, N, ao, mask, aux)
        files = {}
        for k, arr in maps.items():
            png = os.path.join(tex_dir, f"{m}_{k}.png")
            texgen.save(png, arr)
            files[k] = png
            if k in ("basecolor", "orm", "emissive") and arr.shape[-1] == 3:
                jpg = os.path.join(tex_dir, f"{m}_{k}.jpg")
                texgen.save(jpg, arr, quality=92)
                files[k + "_jpg"] = jpg
        st["res"] = mask.shape[0]
        st["files"] = {k: os.path.basename(v) for k, v in files.items()}
        stats[m] = st
        stats[m]["_paths"] = files
        log(f"textures {m} {mask.shape[0]}px  {st['px_per_m']:.0f}px/m  {time.time() - t:.1f}s")
    return stats


def _gltf_output_group():
    g = bpy.data.node_groups.get("glTF Material Output")
    if g is None:
        g = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        g.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
        g.interface.new_socket("Thickness", in_out="INPUT", socket_type="NodeSocketFloat")
    return g


def build_materials(tex_stats, use_jpg=True, emissive_strength=6.0):
    grp = _gltf_output_group()
    for m, st in tex_stats.items():
        mat = bpy.data.materials[m]
        f = st["_paths"]
        nt = mat.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs[0], out.inputs["Surface"])

        def img_node(path, noncolor):
            im = bpy.data.images.load(path, check_existing=True)
            im.colorspace_settings.name = "Non-Color" if noncolor else "sRGB"
            n = nt.nodes.new("ShaderNodeTexImage"); n.image = im
            return n

        bc = img_node(f.get("basecolor_jpg", f["basecolor"]) if use_jpg else f["basecolor"], False)
        nt.links.new(bc.outputs["Color"], bsdf.inputs["Base Color"])
        if m == "glass":
            nt.links.new(bc.outputs["Alpha"], bsdf.inputs["Alpha"])
            mat.surface_render_method = "BLENDED"
            mat.use_backface_culling = False
            bsdf.inputs["IOR"].default_value = 1.5
        orm = img_node(f.get("orm_jpg", f["orm"]) if use_jpg else f["orm"], True)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(orm.outputs["Color"], sep.inputs[0])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        go = nt.nodes.new("ShaderNodeGroup"); go.node_tree = grp
        nt.links.new(sep.outputs["Red"], go.inputs["Occlusion"])
        nm = img_node(f["normal"], True)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(nm.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        if "emissive" in f:
            em = img_node(f.get("emissive_jpg", f["emissive"]) if use_jpg else f["emissive"], False)
            nt.links.new(em.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = emissive_strength
        if m == "carbon":
            bsdf.inputs["Coat Weight"].default_value = 0.0  # clear coat expressed via roughness map (portable)


def swap_texture_res(tex_root_lod, scale):
    """Point every material image at a downscaled copy (for LOD GLBs)."""
    from PIL import Image
    os.makedirs(tex_root_lod, exist_ok=True)
    for im in list(bpy.data.images):
        if not im.filepath:
            continue
        src = bpy.path.abspath(im.filepath)
        dst = os.path.join(tex_root_lod, os.path.basename(src))
        if not os.path.exists(dst):
            I = Image.open(src)
            s = max(int(I.size[0] * scale), 64)
            I.resize((s, s), Image.LANCZOS).save(dst, quality=90) if dst.endswith(".jpg") else I.resize((s, s), Image.LANCZOS).save(dst, optimize=True)
        im.filepath = dst
        im.reload()


# ----------------------------------------------------------------------------- collisions

def make_collisions(root):
    cols = []
    body = [o for o in mesh_objects() if o.name in ("Body", "Glass", "Door_L", "Door_R", "Wing")]
    pts = []
    for o in body:
        M = o.matrix_world
        pts += [M @ v.co for v in o.data.vertices]
    pts = np.array([tuple(p) for p in pts])
    # longitudinal slices (Y), lower body and canopy/wing separately
    slices = [(-2.40, -1.40, 0.0, 0.95), (-1.40, -0.40, 0.0, 0.80), (-0.40, 0.60, 0.0, 0.82), (0.60, 1.60, 0.0, 0.98),
              (1.60, 2.55, 0.0, 0.95), (-1.0, 0.9, 0.72, 1.20), (1.75, 2.55, 0.95, 1.20)]
    for i, (y0, y1, z0, z1) in enumerate(slices):
        sel = pts[(pts[:, 1] >= y0) & (pts[:, 1] <= y1) & (pts[:, 2] >= z0) & (pts[:, 2] <= z1)]
        if len(sel) < 8:
            continue
        if len(sel) > 4000:
            sel = sel[np.random.default_rng(i).choice(len(sel), 4000, replace=False)]
        bm = bmesh.new()
        vs = [bm.verts.new(p) for p in sel]
        bmesh.ops.convex_hull(bm, input=vs)
        # drop interior verts left behind by convex_hull
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        # simplify (Unreal/PhysX hull vertex budget)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        me = bpy.data.meshes.new(f"UCX_Body_{i:02d}")
        bm.to_mesh(me); bm.free()
        ob = bpy.data.objects.new(me.name, me)
        bpy.context.scene.collection.objects.link(ob)
        dec = ob.modifiers.new("d", "DECIMATE"); dec.ratio = min(1.0, 120 / max(len(me.polygons), 1))
        with bpy.context.temp_override(object=ob, active_object=ob):
            bpy.ops.object.modifier_apply(modifier="d")
        ob.parent = root
        cols.append(ob)
    for wn in ("Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR"):
        w = bpy.data.objects.get(wn)
        if not w:
            continue
        bb = np.array([tuple(v.co) for v in w.data.vertices])
        r = float(np.max(np.linalg.norm(bb[:, 1:], axis=1)))
        x0, x1 = float(bb[:, 0].min()), float(bb[:, 0].max())
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=r, radius2=r, depth=x1 - x0,
                              matrix=Matrix.Translation(((x0 + x1) / 2, 0, 0)) @ Matrix.Rotation(math.radians(90), 4, "Y"))
        me = bpy.data.meshes.new(f"UCX_{wn}_00"); bm.to_mesh(me); bm.free()
        ob = bpy.data.objects.new(me.name, me)
        bpy.context.scene.collection.objects.link(ob)
        ob.parent = root
        ob.matrix_world = Matrix.Translation(w.matrix_world.translation)
        cols.append(ob)
    log("collisions", len(cols))
    return cols


# ----------------------------------------------------------------------------- export + stats

def node_stats():
    st = {}
    for o in mesh_objects(include_col=True):
        st[o.name] = tri_count(o)
    return st


def export_glb(path):
    for o in list(bpy.data.objects):
        if o.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_yup=True, export_apply=True,
                              export_tangents=True, export_image_format="AUTO", export_materials="EXPORT",
                              export_extras=True, use_selection=False, export_animations=False,
                              export_cameras=False, export_lights=False)
    log("exported", path, f"{os.path.getsize(path) / 1e6:.1f} MB")


def export_fbx(path):
    bpy.ops.export_scene.fbx(filepath=path, path_mode="COPY", embed_textures=True, axis_forward="-Z", axis_up="Y",
                             apply_scale_options="FBX_SCALE_UNITS", mesh_smooth_type="FACE", use_tspace=True,
                             object_types={"EMPTY", "MESH"}, bake_space_transform=False, add_leaf_bones=False)
    log("exported", path, f"{os.path.getsize(path) / 1e6:.1f} MB")


def decimate_all(ratio):
    for o in mesh_objects():
        if tri_count(o) < 40:
            continue
        d = o.modifiers.new("lod", "DECIMATE")
        d.decimate_type = "COLLAPSE"
        d.ratio = ratio
        d.use_collapse_triangulate = True
        with bpy.context.temp_override(object=o, active_object=o):
            bpy.ops.object.modifier_apply(modifier="lod")


def remove_collisions():
    for o in list(bpy.data.objects):
        if o.name.startswith("UCX_"):
            bpy.data.objects.remove(o, do_unlink=True)


def write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=1, default=lambda x: None)


def set_aux():
    """Per-object parameters read by texgen through the AUX bake."""
    import design as D
    for o in bpy.data.objects:
        o["vx_aux"] = (0.0, 0.0, 0.0)
    for tag, t in (("F", D.TIRE_F), ("R", D.TIRE_R)):
        ro = t["rim_r"] - 0.055
        for side in ("L", "R"):
            n = tag + side
            if n_ob := bpy.data.objects.get("Wheel_" + n):
                n_ob["vx_aux"] = (t["rim_r"], t["r"], t["width"])
            if n_ob := bpy.data.objects.get("Brake_" + n):
                n_ob["vx_aux"] = (0.10, ro, 0.0)
            if n_ob := bpy.data.objects.get("Caliper_" + n):
                n_ob["vx_aux"] = (0.0, ro, (150 if tag == "F" else 30) / 360.0)
