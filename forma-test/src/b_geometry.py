"""Track B geometry: VANTA X-1 built procedurally in headless Blender (bpy + bmesh).

Every function returns Blender objects in the Z-up modelling frame described in
design.py.  Materials are assigned by *name* (paint, carbon, trim, glass, interior,
tire, rim, disc, caliper, lights) and turned into real PBR materials later.
"""
import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix
from scipy.interpolate import PchipInterpolator

import design as D

# ----------------------------------------------------------------------------- utils

def get_mat(name):
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
    return m


def new_obj(name, bm, mats=("paint",), smooth_angle=40.0):
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    for m in mats:
        me.materials.append(get_mat(m))
    set_smooth(ob, smooth_angle)
    return ob


def set_smooth(ob, angle=40.0):
    me = ob.data
    for p in me.polygons:
        p.use_smooth = True
    # mark sharp edges by angle (hard edges at creases) -> split normals on export
    bm = bmesh.new(); bm.from_mesh(me)
    lim = math.radians(angle)
    for e in bm.edges:
        if len(e.link_faces) == 2:
            e.smooth = e.calc_face_angle(0.0) < lim
        else:
            e.smooth = False
    bm.to_mesh(me); bm.free()


def apply_mods(ob):
    with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob]):
        for m in list(ob.modifiers):
            bpy.ops.object.modifier_apply(modifier=m.name)


def boolean(ob, cutter, op="DIFFERENCE", keep=False):
    mod = ob.modifiers.new("bool", "BOOLEAN")
    mod.operation = op
    mod.solver = "EXACT"
    mod.object = cutter
    mod.use_self = False
    mod.material_mode = "TRANSFER"
    apply_mods(ob)
    if not keep:
        bpy.data.objects.remove(cutter, do_unlink=True)
    return ob


def duplicate(ob, name):
    o2 = ob.copy(); o2.data = ob.data.copy(); o2.name = name; o2.data.name = name
    bpy.context.scene.collection.objects.link(o2)
    return o2


def catmull(points, n_out, closed=False):
    """Centripetal Catmull-Rom through points, resampled to n_out points by arc length."""
    P = np.asarray(points, float)
    if closed:
        P = np.vstack([P[-1], P, P[0], P[1]])
    else:
        P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    dense = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-6) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-6) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-6) ** 0.5
        for t in np.linspace(t1, t2, 24, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            dense.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    if not closed:
        dense.append(P[-2])
    dense = np.array(dense)
    seg = np.linalg.norm(np.diff(dense, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if closed:
        s_tgt = np.linspace(0, s[-1], n_out, endpoint=False)
    else:
        s_tgt = np.linspace(0, s[-1], n_out)
    return np.stack([np.interp(s_tgt, s, dense[:, k]) for k in range(dense.shape[1])], 1)


def loft_rings(bm, rings, closed=True, cap_start=True, cap_end=True, mat=0):
    """rings: list of (N,3) arrays with equal N.  Builds quads (+ n-gon caps)."""
    vs = [[bm.verts.new(p) for p in r] for r in rings]
    n = len(rings[0])
    rng = range(n) if closed else range(n - 1)
    faces = []
    for a, b in zip(vs[:-1], vs[1:]):
        for i in rng:
            j = (i + 1) % n
            f = bm.faces.new((a[i], a[j], b[j], b[i])); f.material_index = mat; faces.append(f)
    if closed and cap_start:
        f = bm.faces.new(list(reversed(vs[0]))); f.material_index = mat
    if closed and cap_end:
        f = bm.faces.new(vs[-1]); f.material_index = mat
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return vs


def prism_yz(name, poly_yz, x0, x1, mats=("trim",)):
    """Extrude a 2D polygon in the YZ plane along X."""
    bm = bmesh.new()
    a = [bm.verts.new((x0, y, z)) for y, z in poly_yz]
    b = [bm.verts.new((x1, y, z)) for y, z in poly_yz]
    n = len(a)
    bm.faces.new(a); bm.faces.new(list(reversed(b)))
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((a[i], a[j], b[j], b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return new_obj(name, bm, mats, smooth_angle=10)


def prism_xy(name, poly_xy, z0, z1, mats=("trim",)):
    bm = bmesh.new()
    a = [bm.verts.new((x, y, z0)) for x, y in poly_xy]
    b = [bm.verts.new((x, y, z1)) for x, y in poly_xy]
    n = len(a)
    bm.faces.new(a); bm.faces.new(list(reversed(b)))
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((a[i], a[j], b[j], b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return new_obj(name, bm, mats, smooth_angle=10)


def prism_xz(name, poly_xz, y0, y1, mats=("trim",), smooth=10):
    bm = bmesh.new()
    a = [bm.verts.new((x, y0, z)) for x, z in poly_xz]
    b = [bm.verts.new((x, y1, z)) for x, z in poly_xz]
    n = len(a)
    bm.faces.new(a); bm.faces.new(list(reversed(b)))
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((a[i], a[j], b[j], b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return new_obj(name, bm, mats, smooth_angle=smooth)


def revolve_x(name, profile_rx, segs=64, mats=("rim",), smooth=35, mat_idx=None):
    """Lathe a closed (r, x) profile around the X axis."""
    P = np.asarray(profile_rx, float)
    rings = []
    for k in range(segs):
        a = 2 * math.pi * k / segs
        rings.append(np.stack([P[:, 1], P[:, 0] * math.cos(a), P[:, 0] * math.sin(a)], 1))
    bm = bmesh.new()
    vs = [[bm.verts.new(p) for p in r] for r in rings]
    n = len(P)
    for s in range(segs):
        a, b = vs[s], vs[(s + 1) % segs]
        for i in range(n):
            j = (i + 1) % n
            f = bm.faces.new((a[i], a[j], b[j], b[i]))
            if mat_idx is not None:
                f.material_index = mat_idx[i]
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return new_obj(name, bm, mats, smooth_angle=smooth)


def sweep_rect(name, path, w, h, mats=("paint",), up=(0, 0, 1), smooth=40, taper=None):
    """Sweep a w x h rectangle (rounded corners) along a polyline path."""
    path = np.asarray(path, float)
    rings = []
    prof = []
    rr = min(w, h) * 0.35
    for cx, cy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        a0 = math.atan2(cy, cx) - math.pi / 4
        for k in range(4):
            a = a0 + k * (math.pi / 2) / 3
            prof.append(((w / 2 - rr) * cx + rr * math.cos(a), (h / 2 - rr) * cy + rr * math.sin(a)))
    upv = np.array(up, float)
    for i, p in enumerate(path):
        t = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
        t /= np.linalg.norm(t)
        side = np.cross(t, upv); side /= np.linalg.norm(side)
        u = np.cross(side, t)
        sc = 1.0 if taper is None else taper[i]
        rings.append(np.array([p + side * x * sc + u * y * sc for x, y in prof]))
    bm = bmesh.new()
    loft_rings(bm, rings)
    return new_obj(name, bm, mats, smooth_angle=smooth)


# ----------------------------------------------------------------------------- body

def body_params(ys):
    K = D.KEYS
    return {i: PchipInterpolator(K[:, 0], K[:, i])(ys) for i in range(1, K.shape[1])}


def half_profile(p, n_half):
    zb, w, zr, zm, ws, zs, wf, zf, wi, zi, zc = p
    ctrl = [
        (0.0, zb), (0.45 * w, zb), (w - 0.07, zb + 0.004), (w - 0.012, zr),
        (w, zm), (0.5 * (w + ws), 0.5 * (zm + zs)), (ws, zs),
        (wf, zf), (0.5 * (wf + wi) + 0.02, 0.5 * (zf + zi) + 0.015), (wi, zi),
        (0.55 * wi, 0.65 * zc + 0.35 * zi), (0.0, zc),
    ]
    return catmull(ctrl, n_half)


def body_rings(n_st=110, n_half=40):
    # station spacing denser near nose and tail
    t = np.linspace(0, 1, n_st)
    t = 0.5 - 0.5 * np.cos(np.pi * t)
    ys = D.Y_NOSE + (D.Y_TAIL - D.Y_NOSE) * (0.65 * t + 0.35 * np.linspace(0, 1, n_st))
    P = body_params(ys)
    rings = []
    for k, y in enumerate(ys):
        hp = half_profile([P[i][k] for i in range(1, 12)], n_half)
        right = np.stack([hp[:, 0], np.full(n_half, y), hp[:, 1]], 1)
        left = right[1:-1][::-1].copy(); left[:, 0] *= -1
        rings.append(np.vstack([right, left]))
    return ys, rings


def make_body():
    ys, rings = body_rings()
    bm = bmesh.new()
    loft_rings(bm, rings)
    body = new_obj("Body", bm, ("paint", "trim", "carbon", "interior"), smooth_angle=45)
    return body, ys, rings


def front_surface_y(rings, x, z):
    """Most-forward y where the body cross-section covers lateral x at height z."""
    for r in rings:
        pts = r[:, [0, 2]]
        # point-in-polygon on the (x,z) ring
        inside = False
        n = len(pts)
        for i in range(n):
            x1, z1 = pts[i]; x2, z2 = pts[(i + 1) % n]
            if (z1 > z) != (z2 > z):
                xi = x1 + (z - z1) * (x2 - x1) / (z2 - z1)
                if x < xi:
                    inside = not inside
        if inside:
            return r[0, 1]
    return rings[-1][0, 1]


# ----------------------------------------------------------------------------- canopy

def canopy_rings(n_st=48, n_arc=36):
    C = D.CANOPY
    ys = np.linspace(C[0, 0], C[-1, 0], n_st)
    f = [PchipInterpolator(C[:, 0], C[:, i])(ys) for i in range(1, 5)]
    rings = []
    for k, y in enumerate(ys):
        bw, bz, rw, rz = (f[i][k] for i in range(4))
        ctrl = [(bw, bz), (0.5 * (bw + rw) + 0.06, bz + 0.62 * (rz - bz)), (rw, rz - 0.015),
                (0.0, rz), (-rw, rz - 0.015), (-0.5 * (bw + rw) - 0.06, bz + 0.62 * (rz - bz)), (-bw, bz)]
        arc = catmull(ctrl, n_arc)
        rings.append(np.stack([arc[:, 0], np.full(n_arc, y), arc[:, 1]], 1))
    return ys, rings


def make_canopy(thick=0.008):
    ys, rings = canopy_rings()
    bm = bmesh.new()
    n = len(rings[0])
    outer = rings
    # inner surface: offset along ring normal (towards centre)
    inner = []
    for r in rings:
        c = np.array([0, r[0, 1], 0.70])
        d = r - c; d /= np.linalg.norm(d, axis=1, keepdims=True)
        inner.append(r - d * thick)
    # build closed solid: outer surface, inner surface, edges
    ov = [[bm.verts.new(p) for p in r] for r in outer]
    iv = [[bm.verts.new(p) for p in r] for r in inner]
    for s in range(len(rings) - 1):
        for i in range(n - 1):
            bm.faces.new((ov[s][i], ov[s][i + 1], ov[s + 1][i + 1], ov[s + 1][i]))
            bm.faces.new((iv[s][i + 1], iv[s][i], iv[s + 1][i], iv[s + 1][i + 1]))
        for i in (0, n - 1):  # base edges
            bm.faces.new((ov[s][i], ov[s + 1][i], iv[s + 1][i], iv[s][i]))
    for s in (0, len(rings) - 1):
        for i in range(n - 1):
            bm.faces.new((ov[s][i], iv[s][i], iv[s][i + 1], ov[s][i + 1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return new_obj("Glass", bm, ("glass",), smooth_angle=50), ys, rings


def canopy_z(ys_c, rings_c, y, x=0.0):
    k = int(np.clip(np.searchsorted(ys_c, y), 0, len(ys_c) - 1))
    r = rings_c[k]
    return float(np.interp(-abs(x), -np.abs(r[: len(r) // 2 + 1, 0]), r[: len(r) // 2 + 1, 2]))


# ----------------------------------------------------------------------------- aero / details

def make_splitter():
    outline = [(-0.97, -1.80), (-0.99, -2.05), (-0.85, -2.25), (-0.45, -2.33), (0.0, -2.345),
               (0.45, -2.33), (0.85, -2.25), (0.99, -2.05), (0.97, -1.80)]
    sp = prism_xy("Splitter", outline, 0.075, 0.095, ("carbon",))
    parts = [sp]
    # canards: two per side
    for sx in (1, -1):
        for k, (z, yy, ln) in enumerate(((0.20, -2.02, 0.28), (0.30, -1.92, 0.22))):
            poly = [(yy - 0.02, z), (yy + ln * 0.75, z + 0.015), (yy + ln * 0.55, z + 0.035)]
            xb = sx * (0.93 - 0.02 * k)
            c = prism_yz(f"Canard_{sx}_{k}", poly, xb, xb + sx * 0.14, ("carbon",))
            c.rotation_euler = (math.radians(-6), 0, 0)
            parts.append(c)
    return parts


def make_diffuser(ys, P):
    # plate following the rear underbody, 7 strakes
    yy = np.linspace(1.55, 2.47, 20)
    zb = PchipInterpolator(D.KEYS[:, 0], D.KEYS[:, 1])(np.clip(yy, None, D.Y_TAIL)) - 0.012
    rings = []
    for y, z in zip(yy, zb):
        rings.append(np.array([(-0.88, y, z - 0.012), (0.88, y, z - 0.012), (0.88, y, z), (-0.88, y, z)]))
    bm = bmesh.new(); loft_rings(bm, rings)
    plate = new_obj("DiffuserPlate", bm, ("carbon",), smooth_angle=20)
    parts = [plate]
    for k in range(7):
        x = -0.66 + k * 0.22
        poly = [(1.60, 0.125), (2.47, 0.215)] + [(y, z - 0.005) for y, z in zip(yy[::-1], zb[::-1])]
        poly = [(y, z) for y, z in poly if y <= 2.47]
        parts.append(prism_yz(f"Strake_{k}", poly, x - 0.006, x + 0.006, ("carbon",)))
    return parts


def make_wing():
    W = D.WING
    # cambered airfoil (YZ), chord along +Y
    n = 28
    t = np.linspace(0, 1, n)
    camber = 0.06 * np.sin(np.pi * t) * W["chord"]
    thick = 0.12 * W["chord"] * (1.4845 * np.sqrt(t) - 0.63 * t - 1.758 * t**2 + 1.4215 * t**3 - 0.5075 * t**4)
    upper = [(W["y"] - W["chord"] / 2 + c * W["chord"], W["z"] + cb + th) for c, cb, th in zip(t, camber, thick)]
    lower = [(W["y"] - W["chord"] / 2 + c * W["chord"], W["z"] + cb - th) for c, cb, th in zip(t, camber, thick)]
    prof = upper + lower[::-1][1:-1]
    # rotate (angle of attack: trailing edge up)
    ang = math.radians(-9)
    cy, cz = W["y"], W["z"]
    prof = [(cy + (y - cy) * math.cos(ang) - (z - cz) * math.sin(ang), cz + (y - cy) * math.sin(ang) + (z - cz) * math.cos(ang)) for y, z in prof]
    half = W["span"] / 2
    wing = prism_yz("Wing", prof, -half, half, ("carbon",))
    parts = [wing]
    # end plates
    for sx in (1, -1):
        ep = [(W["y"] - 0.22, W["z"] - 0.12), (W["y"] + 0.24, W["z"] - 0.16), (W["y"] + 0.26, W["z"] + 0.055),
              (W["y"] - 0.16, W["z"] + 0.03)]
        x0 = sx * half
        parts.append(prism_yz(f"EndPlate_{sx}", ep, x0, x0 + sx * 0.012, ("carbon",)))
    # swan-neck struts: rise from deck, arc over and hook down onto the wing top
    for sx in (1, -1):
        x = sx * 0.40
        path = [(1.88, 0.80), (1.95, 0.94), (2.03, 1.06), (2.11, 1.105), (2.19, 1.10), (2.23, 1.075)]
        outer = catmull(path, 24)
        nrm = []
        for i in range(len(outer)):
            a, b = outer[max(i - 1, 0)], outer[min(i + 1, len(outer) - 1)]
            d = b - a; d /= np.linalg.norm(d)
            nrm.append(np.array([d[1], -d[0]]))
        inner = [p + nm * 0.035 for p, nm in zip(outer, nrm)]
        poly = [tuple(p) for p in outer] + [tuple(p) for p in inner[::-1]]
        parts.append(prism_yz(f"Strut_{sx}", poly, x - 0.008, x + 0.008, ("carbon",)))
    return parts


def make_exhausts():
    parts = []
    for i, (x, z) in enumerate(((-0.075, 0.49), (0.075, 0.49), (-0.075, 0.595), (0.075, 0.595))):
        prof = [(0.040, 2.30), (0.047, 2.30), (0.047, 2.47), (0.044, 2.475), (0.040, 2.47)]
        ob = revolve_x(f"Exhaust_{i}", [(r, x_) for r, x_ in prof], segs=32, mats=("rim",), smooth=30)
        # revolve_x builds around X; rotate so the pipe axis is Y
        ob.data.transform(Matrix.Rotation(math.radians(90), 4, "Z"))
        ob.data.transform(Matrix.Translation((x, 0, z)))
        parts.append(ob)
    # exhaust surround (honeycomb trim plate)
    parts.append(prism_xz("ExhaustSurround", [(-0.16, 0.43), (0.16, 0.43), (0.18, 0.655), (-0.18, 0.655)], 2.405, 2.43, ("grille",)))
    return parts


def make_lights(rings):
    # front full-width LED bar following the nose
    zl = 0.335
    xs = np.linspace(-0.86, 0.86, 41)
    path = [(x, front_surface_y(rings, x, zl) - 0.004, zl + 0.08 * (abs(x) / 0.86) ** 2) for x in xs]
    front = sweep_rect("Lights_Front", path, 0.022, 0.016, ("lights_front",), up=(0, 1, 0), smooth=60)
    # rear light bar on the tail face
    rear = prism_xz("Lights_Rear", [(-0.90, 0.765), (0.90, 0.765), (0.88, 0.795), (-0.88, 0.795)], 2.41, 2.437, ("lights_rear",))
    rear2 = prism_xz("Lights_Rear_lower", [(-0.86, 0.705), (-0.30, 0.705), (-0.30, 0.715), (-0.86, 0.715)], 2.41, 2.433, ("lights_rear",))
    rear3 = prism_xz("Lights_Rear_lower2", [(0.30, 0.705), (0.86, 0.705), (0.86, 0.715), (0.30, 0.715)], 2.41, 2.433, ("lights_rear",))
    return front, [rear, rear2, rear3]


def make_buttresses(ysc, rc):
    parts = []
    for sx in (1, -1):
        y0 = 0.30
        z0 = canopy_z(ysc, rc, y0, 0.50) - 0.02
        path = catmull([(sx * 0.50, y0, z0), (sx * 0.62, 0.9, 0.97), (sx * 0.72, 1.5, 0.92), (sx * 0.80, 2.10, 0.86), (sx * 0.82, 2.40, 0.84)], 30)
        tap = np.linspace(1.0, 0.85, len(path))
        parts.append(sweep_rect(f"Buttress_{sx}", path, 0.07, 0.13, ("paint",), taper=tap))
    return parts


def make_roof_scoop(ysc, rc):
    # body coloured spine + scoop sitting on the canopy roof
    ys = np.linspace(-0.60, 1.05, 34)
    rings = []
    for y in ys:
        zr = canopy_z(ysc, rc, min(y, 0.74), 0.0) if y < 0.74 else 0.90 - (y - 0.74) * 0.35
        grow = np.clip((y + 0.05) / 0.30, 0, 1)  # scoop rises behind y=-0.05
        h = 0.012 + 0.075 * grow * np.clip((1.05 - y) / 0.4, 0.2, 1)
        w = 0.10 + 0.08 * grow
        ctrl = [(w, zr - 0.02), (w * 0.95, zr + h * 0.8), (0.0, zr + h), (-w * 0.95, zr + h * 0.8), (-w, zr - 0.02)]
        arc = catmull(ctrl, 16)
        rings.append(np.stack([arc[:, 0], np.full(16, y), arc[:, 1]], 1))
    bm = bmesh.new(); loft_rings(bm, rings, closed=True)
    scoop = new_obj("RoofScoop", bm, ("paint", "trim"), smooth_angle=50)
    # scoop mouth (dark) at y ~ 0.05
    k = np.searchsorted(ys, 0.12)
    r = rings[k]
    zr = canopy_z(ysc, rc, 0.12, 0.0)
    mouth = [(x, z) for x, z in zip(r[:, 0] * 0.8, zr + (r[:, 2] - zr) * 0.8) if z > zr + 0.006]
    if len(mouth) > 3:
        parts = [prism_xz("ScoopMouth", mouth, 0.115, 0.13, ("grille",))]
    else:
        parts = []
    return [scoop] + parts


def make_engine_cover():
    parts = []
    # engine block under louvers (dark)
    parts.append(prism_xz("EngineBlock", [(-0.40, 0.70), (0.40, 0.70), (0.30, 0.84), (-0.30, 0.84)], 0.85, 1.90, ("trim",)))
    for sx in (1, -1):
        for k in range(6):
            y = 0.95 + k * 0.15
            parts.append(prism_xz(f"Runner_{sx}_{k}", [(sx * 0.12, 0.83), (sx * 0.26, 0.83), (sx * 0.24, 0.86), (sx * 0.14, 0.86)], y, y + 0.08, ("rim",)))
    # louvered glass slats
    for k in range(10):
        y = 0.82 + k * 0.118
        poly = [(y, 0.885), (y + 0.10, 0.865), (y + 0.10, 0.871), (y, 0.893)]
        parts.append(prism_yz(f"Louver_{k}", poly, -0.50, 0.50, ("glass",)))
    return parts


def make_mirrors():
    parts = []
    for sx in (1, -1):
        stalk = sweep_rect(f"MirrorStalk_{sx}", [(sx * 0.84, -0.80, 0.735), (sx * 0.93, -0.84, 0.80), (sx * 1.00, -0.86, 0.83)], 0.03, 0.012, ("carbon",))
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=1.0)
        for v in bm.verts:
            v.co = Vector((v.co.x * 0.075, v.co.y * 0.05 + (0.02 if v.co.y > 0 else 0), v.co.z * 0.042))
        ob = new_obj(f"MirrorHousing_{sx}", bm, ("carbon",), smooth_angle=60)
        ob.location = (sx * 1.02, -0.86, 0.84)
        parts += [stalk, ob]
    return parts


def make_side_blades():
    parts = []
    for sx in (1, -1):
        poly = [(0.06, 0.28), (0.20, 0.30), (0.14, 0.72), (0.04, 0.74)]
        x0 = sx * 0.935
        parts.append(prism_yz(f"SideBlade_{sx}", poly, x0, x0 + sx * 0.05, ("carbon",)))
    return parts


def make_intakes():
    """Cutters for the huge side intakes + honeycomb grille inserts."""
    cutters, grilles = [], []
    for sx in (1, -1):
        poly = [(0.10, 0.30), (0.80, 0.36), (0.80, 0.74), (0.20, 0.71)]
        x0 = sx * 0.83
        cutters.append(prism_yz(f"IntakeCut_{sx}", poly, x0, x0 + sx * 0.5, ("trim",)))
        g = [(0.14, 0.32), (0.78, 0.37), (0.78, 0.72), (0.22, 0.69)]
        gx = sx * 0.835
        grilles.append(prism_yz(f"IntakeGrille_{sx}", g, gx, gx + sx * 0.01, ("grille",)))
    # front lower grille (nose)
    grilles.append(prism_xz("FrontGrille", [(-0.55, 0.12), (0.55, 0.12), (0.62, 0.25), (-0.62, 0.25)], -2.20, -2.12, ("grille",)))
    return cutters, grilles


def make_wheel_well_cutters():
    cut = []
    for sx in (1, -1):
        for y, t, nm in ((D.Y_FA, D.TIRE_F, "F"), (D.Y_RA, D.TIRE_R, "R")):
            r = t["r"] + 0.035
            x_in = 0.70 if nm == "F" else 0.64
            prof = [(0.0, 0.0), (r, 0.0), (r, 0.70), (0.0, 0.70)]
            ob = revolve_x(f"WellCut_{nm}{sx}", [(rr, xx) for rr, xx in prof], segs=64, mats=("trim",), smooth=30)
            ob.data.transform(Matrix.Translation((x_in if sx > 0 else -x_in - 0.70, y, t["r"])))
            cut.append(ob)
    return cut


def make_panel_gap_cutters():
    """Thin slot cutters that produce real 4 mm panel gaps (frunk lid, engine cover, bumper line)."""
    g = 0.004
    cutters = []

    def loop_slot(name, loop_xy, z0, z1):
        P = catmull(loop_xy, 64, closed=True)
        c = P.mean(0)
        d = P - c; d /= np.linalg.norm(d, axis=1, keepdims=True)
        outer = P + d * g / 2
        inner = P - d * g / 2
        bm = bmesh.new()
        ob_ = [bm.verts.new((x, y, z0)) for x, y in outer]
        ot_ = [bm.verts.new((x, y, z1)) for x, y in outer]
        ib_ = [bm.verts.new((x, y, z0)) for x, y in inner]
        it_ = [bm.verts.new((x, y, z1)) for x, y in inner]
        n = len(P)
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((ob_[i], ob_[j], ot_[j], ot_[i]))
            bm.faces.new((ib_[j], ib_[i], it_[i], it_[j]))
            bm.faces.new((ot_[i], ot_[j], it_[j], it_[i]))
            bm.faces.new((ob_[j], ob_[i], ib_[i], ib_[j]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        cutters.append(new_obj(name, bm, ("trim",), smooth_angle=5))

    loop_slot("GapFrunk", [(0.0, -2.05), (0.38, -1.98), (0.44, -1.55), (0.42, -1.10), (0.0, -1.02), (-0.42, -1.10), (-0.44, -1.55), (-0.38, -1.98)], 0.40, 1.0)
    loop_slot("GapEngine", [(0.0, 0.55), (0.56, 0.62), (0.58, 1.40), (0.56, 2.05), (0.0, 2.12), (-0.56, 2.05), (-0.58, 1.40), (-0.56, 0.62)], 0.72, 1.2)
    return cutters


def make_doors(body, glass):
    """Split real scissor doors (with 4 mm gaps) out of the body and canopy."""
    y0, y1 = D.DOOR_Y
    door_poly = [(y0 + 0.02, 0.22), (y0 - 0.03, 0.46), (y0, 0.80), (y1 - 0.02, 0.80), (y1 + 0.03, 0.55), (y1 - 0.06, 0.22)]
    g = 0.004
    big = [(y - g if i < 3 else y + g, z + (g if z > 0.5 else -g)) for i, (y, z) in enumerate(door_poly)]
    doors = {}
    for side, sx in (("L", 1), ("R", -1)):
        xa, xb = sx * 0.70, sx * 1.30
        d = duplicate(body, f"Door_{side}")
        boolean(d, prism_yz("doorvol", door_poly, xa, xb, ("interior",)), "INTERSECT")
        boolean(body, prism_yz("doorcut", big, xa - sx * 0.001, xb, ("interior",)), "DIFFERENCE")
        # door window = side part of the canopy inside the door span
        if side == "R":  # exact-boolean intersect is flaky on this side: mirror the left window instead
            gw = duplicate(doors["L"][1], "Door_R_Glass")
            gw.data.transform(Matrix.Scale(-1, 4, (1, 0, 0))); gw.data.flip_normals()
            win_big = [(y0 + 0.03 - g, 0.69), (y0 + 0.03 - g, 0.99), (y1 - 0.10 + g, 1.04), (y1 - 0.10 + g, 0.69)]
            boolean(glass, prism_yz("wincut", win_big, sx * 0.48, sx * 1.2, ("glass",)), "DIFFERENCE")
            doors[side] = (d, gw)
            continue
        gw = duplicate(glass, f"Door_{side}_Glass")
        win_poly = [(y0 + 0.03, 0.70), (y0 + 0.03, 0.98), (y1 - 0.10, 1.03), (y1 - 0.10, 0.70)]
        win_big = [(y0 + 0.03 - g, 0.69), (y0 + 0.03 - g, 0.99), (y1 - 0.10 + g, 1.04), (y1 - 0.10 + g, 0.69)]
        boolean(gw, prism_yz("winvol", win_poly, sx * 0.48, sx * 1.2, ("glass",)), "INTERSECT")
        boolean(glass, prism_yz("wincut", win_big, sx * 0.48, sx * 1.2, ("glass",)), "DIFFERENCE")
        doors[side] = (d, gw)
    return doors


# ----------------------------------------------------------------------------- interior

def make_interior():
    parts = []
    for sx in (1, -1):
        x = sx * 0.30
        # seat base and back (bucket with bolsters)
        base = [(-0.30, 0.44), (0.12, 0.44), (0.14, 0.52), (-0.28, 0.54)]
        parts.append(prism_yz(f"SeatBase_{sx}", [(y + 0.0, z) for y, z in base], x - 0.22, x + 0.22, ("interior",)))
        back = [(0.08, 0.46), (0.22, 0.47), (0.36, 0.98), (0.26, 1.00)]
        parts.append(prism_yz(f"SeatBack_{sx}", back, x - 0.21, x + 0.21, ("interior",)))
        for bx in (-1, 1):
            bol = [(0.06, 0.50), (0.18, 0.50), (0.30, 0.90), (0.20, 0.90)]
            xb = x + bx * 0.22
            parts.append(prism_yz(f"Bolster_{sx}_{bx}", bol, xb - 0.04, xb + 0.04, ("interior",)))
        hr = [(0.27, 0.90), (0.36, 0.92), (0.38, 1.0), (0.30, 1.0)]
    # dash
    dash = [(-0.98, 0.72), (-0.60, 0.70), (-0.56, 0.80), (-0.62, 0.86), (-0.92, 0.80)]
    parts.append(prism_yz("Dash", dash, -0.62, 0.62, ("interior",)))
    # centre console
    parts.append(prism_yz("Console", [(-0.62, 0.42), (0.15, 0.42), (0.10, 0.58), (-0.58, 0.74)], -0.09, 0.09, ("interior",)))
    # floor pan
    parts.append(prism_xy("Floor", [(-0.64, -0.95), (0.64, -0.95), (0.64, 0.20), (-0.64, 0.20)], 0.40, 0.43, ("interior",)))
    return parts


def make_steering_wheel():
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, segments=1, radius=0)  # placeholder (no-op)
    bm.free()
    # rim: torus around local Y axis (column axis), flat-bottom racing wheel
    R, r = 0.17, 0.016
    segs, rs = 48, 10
    rings = []
    for k in range(segs + 1):
        a = 2 * math.pi * k / segs
        rx = R * math.cos(a)
        rz = R * math.sin(a) * (0.82 if math.sin(a) < 0 else 1.0)
        c = np.array([rx, 0.0, max(rz, -R * 0.72)])
        t = np.array([-math.sin(a), 0, math.cos(a)])
        nrm = np.array([math.cos(a), 0, math.sin(a)])
        ring = [c + nrm * r * math.cos(b) + np.array([0, 1, 0]) * r * math.sin(b) for b in np.linspace(0, 2 * math.pi, rs, endpoint=False)]
        rings.append(np.array(ring))
    rings = rings[:-1]
    bm = bmesh.new()
    vs = [[bm.verts.new(p) for p in r_] for r_ in rings]
    for s in range(segs):
        a, b = vs[s], vs[(s + 1) % segs]
        for i in range(rs):
            j = (i + 1) % rs
            bm.faces.new((a[i], a[j], b[j], b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    # hub + spokes
    for (x0, z0, x1, z1) in ((-0.155, 0.0, 0.0, -0.01), (0.155, 0.0, 0.0, -0.01), (0.0, -0.12, 0.0, -0.01)):
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation(((x0 + x1) / 2, 0.01, (z0 + z1) / 2)) @
                              Matrix.Rotation(math.atan2(z1 - z0, x1 - x0), 4, "Y").inverted() @
                              Matrix.Diagonal((math.hypot(x1 - x0, z1 - z0), 0.02, 0.035, 1)))
    bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=0.045, radius2=0.04, depth=0.05,
                          matrix=Matrix.Translation((0, 0.03, -0.01)) @ Matrix.Rotation(math.radians(90), 4, "X"))
    ob = new_obj("SteeringWheel", bm, ("interior",), smooth_angle=50)
    return ob


# ----------------------------------------------------------------------------- wheels

def tire_profile(t):
    R, W, Rr = t["r"], t["width"], t["rim_r"]
    h = R - Rr
    pts = []
    # inner bead -> sidewall (outer face, +x) -> tread -> sidewall (-x) -> bead
    pts += [(Rr - 0.005, W / 2 - 0.02), (Rr + 0.01, W / 2 - 0.005), (Rr + 0.35 * h, W / 2 + 0.006),
            (Rr + 0.7 * h, W / 2 + 0.004), (R - 0.025, W / 2 - 0.006), (R - 0.006, W / 2 - 0.022)]
    # tread with 4 circumferential grooves
    xs = np.linspace(W / 2 - 0.03, -W / 2 + 0.03, 9)
    grooves = [-0.32, -0.11, 0.11, 0.32]
    tread = []
    xx = np.linspace(W / 2 - 0.03, -W / 2 + 0.03, 60)
    for x in xx:
        tread.append(x)
    gw = 0.012
    tp = []
    for g in grooves[::-1]:
        pass
    edges = sorted([gc * W - gw / 2 for gc in grooves] + [gc * W + gw / 2 for gc in grooves], reverse=True)
    cur = W / 2 - 0.03
    pts.append((R, cur))
    for k in range(0, len(edges), 2):
        e1, e2 = edges[k], edges[k + 1]
        pts += [(R, e1), (R - 0.008, e1 - 0.001), (R - 0.008, e2 + 0.001), (R, e2)]
    pts.append((R, -W / 2 + 0.03))
    pts += [(R - 0.006, -W / 2 + 0.022), (R - 0.025, -W / 2 + 0.006), (Rr + 0.7 * h, -W / 2 - 0.004),
            (Rr + 0.35 * h, -W / 2 - 0.006), (Rr + 0.01, -W / 2 + 0.005), (Rr - 0.005, -W / 2 + 0.02)]
    return pts


def make_tire(name, t, segs=72):
    ob = revolve_x(name, tire_profile(t), segs=segs, mats=("tire",), smooth=40)
    return ob


def make_rim(name, t, n_spokes=10, segs=72):
    Rr, W = t["rim_r"], t["width"]
    # barrel + lips (closed profile r,x)
    prof = [(Rr + 0.012, W / 2 + 0.004), (Rr - 0.012, W / 2 + 0.004), (Rr - 0.018, W / 2 - 0.02), (Rr - 0.025, -W / 2 + 0.01),
            (Rr - 0.012, -W / 2 - 0.002), (Rr + 0.008, -W / 2 - 0.002), (Rr - 0.004, -W / 2 + 0.015), (Rr - 0.004, W / 2 - 0.015)]
    barrel = revolve_x(name, prof, segs=segs, mats=("rim",), smooth=35)
    bm = bmesh.new(); bm.from_mesh(barrel.data)
    # hub
    hub_prof = [(0.03, W / 2 - 0.035), (0.085, W / 2 - 0.035), (0.095, W / 2 - 0.06), (0.095, W / 2 - 0.13), (0.03, W / 2 - 0.13)]
    hub = revolve_x("tmp_hub", hub_prof, segs=36, mats=("rim",))
    bm.from_mesh(hub.data); bpy.data.objects.remove(hub, do_unlink=True)
    # centre-lock nut (12-sided)
    nut = revolve_x("tmp_nut", [(0.0, W / 2 - 0.03), (0.05, W / 2 - 0.03), (0.05, W / 2 - 0.005), (0.035, W / 2 + 0.008), (0.0, W / 2 + 0.008)], segs=12)
    bm.from_mesh(nut.data); bpy.data.objects.remove(nut, do_unlink=True)
    # spokes: twin-spoke pairs (n_spokes*2 total) with concave dish
    for k in range(n_spokes * 2):
        a = 2 * math.pi * (k // 2) / n_spokes + (0.06 if k % 2 else -0.06)
        r0, r1 = 0.08, Rr - 0.012
        L = r1 - r0
        dish = 0.045
        sb = bmesh.new()
        n = 8
        for i in range(n + 1):
            s = i / n
            r = r0 + L * s
            x = W / 2 - 0.045 - dish * math.sin(math.pi * s * 0.8) + 0.03 * s * s
            wdt = 0.022 - 0.008 * s
            for (dx, dw) in ((0.012, -1), (0.012, 1), (-0.012, 1), (-0.012, -1)):
                sb.verts.new((x + dx, r, dw * wdt / 2))
        sb.verts.ensure_lookup_table()
        V = sb.verts
        for i in range(n):
            for q in range(4):
                a0, a1 = i * 4 + q, i * 4 + (q + 1) % 4
                sb.faces.new((V[a0], V[a1], V[a1 + 4], V[a0 + 4]))
        sb.faces.new([V[3], V[2], V[1], V[0]])
        sb.faces.new([V[n * 4], V[n * 4 + 1], V[n * 4 + 2], V[n * 4 + 3]])
        bmesh.ops.recalc_face_normals(sb, faces=sb.faces[:])
        bmesh.ops.rotate(sb, verts=sb.verts[:], cent=(0, 0, 0), matrix=Matrix.Rotation(a, 3, "X"))
        tmp = bpy.data.meshes.new("tmp"); sb.to_mesh(tmp); sb.free()
        bm.from_mesh(tmp); bpy.data.meshes.remove(tmp)
    bm.to_mesh(barrel.data); bm.free()
    set_smooth(barrel, 35)
    return barrel


def make_disc(name, t):
    Rr = t["rim_r"]
    ro = Rr - 0.055
    th = 0.034
    xc = t["width"] / 2 - 0.16
    prof = [(0.10, xc + 0.05), (0.13, xc + 0.05), (0.13, xc + th / 2), (ro, xc + th / 2), (ro, xc - th / 2), (0.125, xc - th / 2),
            (0.12, xc + 0.04), (0.10, xc + 0.04)]
    return revolve_x(name, prof, segs=72, mats=("disc",), smooth=30), ro, xc


def make_caliper(name, t, ro, xc, angle_deg):
    th = 0.034
    a0, a1 = math.radians(angle_deg - 32), math.radians(angle_deg + 32)
    n = 16
    bm = bmesh.new()
    rings = []
    for i in range(n + 1):
        a = a0 + (a1 - a0) * i / n
        r_in, r_out = ro - 0.06, ro + 0.018
        sec = [(xc + th / 2 + 0.032, r_in), (xc + th / 2 + 0.032, r_out), (xc - th / 2 - 0.03, r_out), (xc - th / 2 - 0.03, r_in)]
        # carve a slot so the disc passes through: model as U-section (8 pts)
        sec = [(xc + th / 2 + 0.032, r_in), (xc + th / 2 + 0.032, r_out), (xc - th / 2 - 0.03, r_out), (xc - th / 2 - 0.03, r_in),
               (xc - th / 2 - 0.004, r_in), (xc - th / 2 - 0.004, ro - 0.004), (xc + th / 2 + 0.004, ro - 0.004), (xc + th / 2 + 0.004, r_in)]
        rings.append(np.array([(x, r * math.cos(a), r * math.sin(a)) for x, r in sec]))
    loft_rings(bm, rings)
    bmesh.ops.bevel(bm, geom=[e for e in bm.edges if e.calc_face_angle(0) > 1.2], offset=0.004, segments=2, affect="EDGES", clamp_overlap=True)
    return new_obj(name, bm, ("caliper",), smooth_angle=40)
