"""Geometry QA for a GLB: non-manifold edges, zero-area faces, inward normals, wheel ground contact.

python3 geocheck.py file.glb [more.glb ...]   -> markdown table on stdout
Vertices are welded by position first (glTF splits vertices at UV/normal seams).
"""
import sys

import bmesh
import bpy
from mathutils import Vector


def check(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path, merge_vertices=True)
    rows = []
    for o in sorted(bpy.data.objects, key=lambda o: o.name):
        if o.type != "MESH":
            continue
        bm = bmesh.new(); bm.from_mesh(o.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
        bm.transform(o.matrix_world)
        nm = sum(1 for e in bm.edges if len(e.link_faces) != 2)
        zero = sum(1 for f in bm.faces if f.calc_area() < 1e-10)
        vol = bm.calc_volume(signed=True)
        bad_wind = sum(1 for e in bm.edges if len(e.link_faces) == 2 and not e.is_contiguous)
        zmin = min(v.co.z for v in bm.verts)
        tris = sum(len(f.verts) - 2 for f in bm.faces)
        rows.append((o.name, tris, nm, zero, bad_wind, vol, zmin))
        bm.free()
    return rows


if __name__ == "__main__":
    for p in sys.argv[1:]:
        if not p.endswith(".glb"):
            continue
        rows = check(p)
        print(f"\n`{p.split('/out/')[-1]}`\n")
        print("| node | tris | non-manifold edges | zero-area faces | inconsistent winding | signed volume (m³) | min Z (m) |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for n, t, nm, z, bw, v, zmin in rows:
            if n.startswith("UCX_"):
                continue
            flag = "" if (nm == 0 and z == 0 and bw == 0 and v > 0) else " ⚠"
            print(f"| `{n}`{flag} | {t} | {nm} | {z} | {bw} | {v:.4f} | {zmin:.3f} |")
        wheels = [r for r in rows if r[0].startswith("Wheel_")]
        print("\nWheel ground contact (lowest vertex, Blender Z = glTF Y): " +
              ", ".join(f"{r[0]} {r[6] * 1000:.1f} mm" for r in wheels))
