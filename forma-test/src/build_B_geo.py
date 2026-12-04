"""Assemble the Track B VANTA X-1 (geometry + node hierarchy) in headless Blender.

Produces named, correctly pivoted objects:
  Body, Glass, Interior, Door_L(+Door_L_Glass), Door_R(+Door_R_Glass), Wing,
  Wheel_FL/FR/RL/RR, Brake_*, Caliper_*, SteeringWheel, Lights_Front, Lights_Rear
"""
import math
import sys, os
import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design as D
import b_geometry as G


def join(objs, name):
    objs = [o for o in objs if o is not None]
    target = objs[0]
    with bpy.context.temp_override(active_object=target, selected_editable_objects=objs, selected_objects=objs):
        bpy.ops.object.join()
    target.name = name; target.data.name = name
    return target


def bake_transform(ob):
    """Apply object transform into mesh data (location/rotation/scale -> identity)."""
    ob.data.transform(ob.matrix_basis)
    ob.matrix_basis = Matrix.Identity(4)


def set_pivot(ob, pivot):
    bake_transform(ob)
    ob.data.transform(Matrix.Translation(-Vector(pivot)))
    ob.location = pivot


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)

    body, ys, rings = G.make_body()
    glass, ysc, rc = G.make_canopy()

    # --- cut wheel wells, side intakes and panel-gap slots into the body
    for c in G.make_wheel_well_cutters():
        G.boolean(body, c, "DIFFERENCE")
    cutters, grilles = G.make_intakes()
    for c in cutters:
        G.boolean(body, c, "DIFFERENCE")
    for c in G.make_panel_gap_cutters():
        G.boolean(body, c, "DIFFERENCE")

    # --- doors (real gaps) split from body + canopy
    doors = G.make_doors(body, glass)

    # --- body add-ons (all part of the Body node, multi-material)
    extra = []
    extra += G.make_splitter()
    extra += G.make_diffuser(ys, None)
    extra += G.make_side_blades()
    extra += G.make_mirrors()
    extra += G.make_buttresses(ysc, rc)
    extra += G.make_roof_scoop(ysc, rc)
    extra += grilles
    extra += G.make_exhausts()
    eng = G.make_engine_cover()
    louvers = [o for o in eng if o.name.startswith("Louver")]
    extra += [o for o in eng if not o.name.startswith("Louver")]
    for o in extra:
        bake_transform(o)
    body = join([body] + extra, "Body")
    glass = join([glass] + louvers, "Glass")

    wing = join(G.make_wing(), "Wing")
    lf, lr = G.make_lights(rings)
    lr = join(lr, "Lights_Rear")

    interior = join(G.make_interior(), "Interior")
    sw = G.make_steering_wheel()
    sw.location = (0.30, -0.50, 0.76)
    sw.rotation_euler = (math.radians(20), 0, 0)

    # doors: pivot at hinge, window glass parented to the door
    for side, sx in (("L", 1), ("R", -1)):
        d, gw = doors[side]
        hinge = (sx * D.DOOR_HINGE[0], D.DOOR_HINGE[1], D.DOOR_HINGE[2])
        set_pivot(d, hinge)
        set_pivot(gw, hinge)
        gw.parent = d
        gw.location = (0, 0, 0)

    # wheels
    wheels = {}
    for tag, t, y, xw in (("F", D.TIRE_F, D.Y_FA, D.X_WF), ("R", D.TIRE_R, D.Y_RA, D.X_WR)):
        for side, sx in (("L", 1), ("R", -1)):
            nm = f"{tag}{side}"
            tire = G.make_tire(f"Tire_{nm}", t)
            rim = G.make_rim(f"Wheel_{nm}", t)
            wheel = join([rim, tire], f"Wheel_{nm}")
            disc, ro, xc = G.make_disc(f"Brake_{nm}", t)
            cal = G.make_caliper(f"Caliper_{nm}", t, ro, xc, angle_deg=150 if tag == "F" else 30)
            for o in (wheel, disc, cal):
                if sx < 0:  # right side: rotate the geometry 180 deg about Z (keeps chirality / lettering readable)
                    o.data.transform(Matrix.Rotation(math.pi, 4, "Z"))
                    if o is cal:
                        o.data.transform(Matrix.Scale(-1, 4, (0, 1, 0)))
                        o.data.flip_normals()
                o.location = (sx * xw, y, t["r"])
            # caliper stays on the upright (front: behind axle, top-rear; rear: front-top)
            disc.parent = wheel; disc.location = (0, 0, 0)
            wheels[nm] = (wheel, disc, cal)

    root = bpy.data.objects.new("VANTA_X1", None)
    bpy.context.scene.collection.objects.link(root)
    for o in [body, glass, wing, lf, lr, interior, sw, doors["L"][0], doors["R"][0]] + [w[0] for w in wheels.values()] + [w[2] for w in wheels.values()]:
        o.parent = root
    return root


if __name__ == "__main__":
    build()
    out = sys.argv[-1] if sys.argv[-1].endswith(".blend") else "/tmp/claude-0/s/010146852068/scratchpad/b_geo.blend"
    bpy.ops.wm.save_as_mainfile(filepath=out)
    tris = 0
    for o in bpy.data.objects:
        if o.type == "MESH":
            n = sum(len(p.vertices) - 2 for p in o.data.polygons)
            tris += n
            print(f"{o.name:24s} tris={n}")
    print("TOTAL tris", tris)
