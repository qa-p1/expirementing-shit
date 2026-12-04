"""VANTA X-1 shared design data (used by both tracks).

Modelling frame (Blender / Forma, Z-up):  X = lateral (+X = car's LEFT),
Y = longitudinal (FRONT is -Y), Z = up.  Origin on the ground under the
centre of the wheelbase.  Units: metres.
glTF export maps (x, y, z) -> (x, z, -y), so the final GLB is Y-up with
forward = +Z, exactly as the brief asks.
"""
import numpy as np

LENGTH, WIDTH, HEIGHT, WHEELBASE = 4.65, 2.08, 1.12, 2.75
FRONT_OVERHANG = 0.85
Y_NOSE = -WHEELBASE / 2 - FRONT_OVERHANG          # -2.225
Y_TAIL = Y_NOSE + LENGTH                            # +2.425
Y_FA, Y_RA = -WHEELBASE / 2, WHEELBASE / 2          # front / rear axle

# 265/35 R20 front, 345/30 R21 rear
TIRE_F = dict(rim_in=20, width=0.265, aspect=0.35)
TIRE_R = dict(rim_in=21, width=0.345, aspect=0.30)
for t in (TIRE_F, TIRE_R):
    t["rim_r"] = t["rim_in"] * 0.0254 / 2
    t["r"] = t["rim_r"] + t["width"] * t["aspect"]
X_WF = WIDTH / 2 - TIRE_F["width"] / 2 - 0.035      # wheel centre lateral offset
X_WR = WIDTH / 2 - TIRE_R["width"] / 2 - 0.012

# Key body stations: y, zb, w, zr, zm, ws, zs, wf, zf, wi, zi, zc
#  zb bottom, w max half-width, zr rocker z, zm z of max width, (ws,zs) shoulder,
#  (wf,zf) fender crest, (wi,zi) inner valley / deck edge, zc centre-line height
KEYS = np.array([
    [-2.225, 0.17, 0.66, 0.19, 0.22, 0.64, 0.26, 0.58, 0.28, 0.36, 0.28, 0.28],
    [-2.150, 0.12, 0.86, 0.15, 0.23, 0.84, 0.33, 0.78, 0.37, 0.42, 0.36, 0.35],
    [-1.950, 0.11, 0.97, 0.15, 0.27, 0.95, 0.48, 0.88, 0.55, 0.46, 0.46, 0.44],
    [-1.700, 0.11, 1.01, 0.16, 0.31, 0.99, 0.63, 0.90, 0.71, 0.48, 0.55, 0.53],
    [-1.375, 0.11, 1.035, 0.17, 0.35, 1.02, 0.75, 0.905, 0.82, 0.50, 0.62, 0.59],
    [-1.100, 0.11, 1.02, 0.17, 0.37, 1.00, 0.75, 0.89, 0.80, 0.52, 0.67, 0.65],
    [-0.950, 0.11, 0.99, 0.17, 0.39, 0.97, 0.73, 0.87, 0.765, 0.62, 0.73, 0.70],
    [-0.600, 0.11, 0.955, 0.17, 0.40, 0.94, 0.70, 0.84, 0.73, 0.66, 0.725, 0.42],
    [-0.200, 0.11, 0.945, 0.17, 0.40, 0.93, 0.70, 0.84, 0.73, 0.66, 0.725, 0.42],
    [0.150, 0.11, 0.96, 0.17, 0.41, 0.945, 0.74, 0.86, 0.775, 0.64, 0.76, 0.48],
    [0.450, 0.11, 1.00, 0.17, 0.43, 0.985, 0.80, 0.895, 0.86, 0.60, 0.80, 0.70],
    [0.900, 0.12, 1.035, 0.18, 0.45, 1.02, 0.86, 0.915, 0.92, 0.58, 0.81, 0.72],
    [1.375, 0.13, 1.04, 0.20, 0.46, 1.025, 0.88, 0.92, 0.93, 0.58, 0.81, 0.72],
    [1.800, 0.18, 1.03, 0.24, 0.48, 1.015, 0.87, 0.91, 0.91, 0.58, 0.81, 0.73],
    [2.150, 0.28, 1.00, 0.32, 0.52, 0.985, 0.85, 0.88, 0.87, 0.57, 0.82, 0.79],
    [2.425, 0.38, 0.955, 0.42, 0.55, 0.94, 0.82, 0.85, 0.83, 0.56, 0.815, 0.80],
])

# Canopy (bubble) key stations: y, base half-width, base z, roof half-width, roof z
CANOPY = np.array([
    [-0.97, 0.60, 0.735, 0.10, 0.745],
    [-0.75, 0.64, 0.73, 0.36, 0.90],
    [-0.45, 0.66, 0.725, 0.42, 1.06],
    [-0.15, 0.66, 0.725, 0.43, 1.12],
    [0.15, 0.645, 0.755, 0.41, 1.10],
    [0.45, 0.60, 0.80, 0.36, 1.03],
    [0.75, 0.57, 0.81, 0.22, 0.92],
])

DOOR_Y = (-0.95, 0.02)          # door cut (front, rear) along Y
DOOR_HINGE = (0.93, -0.93, 0.70)  # +X side hinge point (scissor door, front-top of door)
INTAKE_Y = (0.10, 0.80)
WING = dict(y=2.20, z=1.065, span=1.90, chord=0.36)
