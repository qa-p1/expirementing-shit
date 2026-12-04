"""Procedural PBR texture generation (numpy + Pillow only).

Every material is evaluated per texel from maps baked out of the mesh:
  P   object-space position (m), N object-space normal, AO (Cycles), mask,
  AUX per-object parameters (wheel radii etc.)
so the patterns are tied to real-world scale (consistent texel density, no
stretching across UV islands) and work for any UV layout (Forma LSCM or Blender).
Each material function returns base (sRGB 0..1), rough, metal, height (m),
micro-AO, optional emissive (linear) and optional alpha.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial import cKDTree

import design as D

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

ACID = np.array([0.62, 1.0, 0.05])          # acid green (sRGB)
VIOLET = np.array([0.085, 0.050, 0.150])    # midnight violet (sRGB)


# ----------------------------------------------------------------------------- noise helpers

def _hash3(ix, iy, iz, seed=0):
    h = (ix.astype(np.int64) * 73856093) ^ (iy.astype(np.int64) * 19349663) ^ (iz.astype(np.int64) * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float32) / float(0xFFFFFF)


def cell(P, size, seed=0):
    q = np.floor(P / size)
    return _hash3(q[..., 0], q[..., 1], q[..., 2], seed)


def vnoise(P, freq, seed=0):
    p = P * freq
    i = np.floor(p); f = p - i
    f = f * f * (3 - 2 * f)
    i = i.astype(np.int64)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * (f[..., 2] if dz else 1 - f[..., 2])
                out = out + w * _hash3(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz, seed)
    return out


def fbm(P, freq, octaves=4, seed=0):
    a, s, n = 0.5, 0.0, 0.0
    for o in range(octaves):
        s = s + a * vnoise(P, freq * 2 ** o, seed + o)
        n += a; a *= 0.5
    return s / n


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def triplanar_uv(P, N):
    """Pick the dominant axis plane: returns (a, b) planar coordinates."""
    ax = np.argmax(np.abs(N), axis=-1)
    a = np.where(ax == 0, P[..., 1], P[..., 0])
    b = np.where(ax == 2, P[..., 1], P[..., 2])
    return a, b


# ----------------------------------------------------------------------------- panel gaps (shared design)

def _poly_pts(poly, closed=True, step=0.0004):
    pts = []
    n = len(poly)
    rng = range(n) if closed else range(n - 1)
    for i in rng:
        a = np.array(poly[i], float); b = np.array(poly[(i + 1) % n], float)
        k = max(int(np.linalg.norm(b - a) / step), 1)
        for t in np.linspace(0, 1, k, endpoint=False):
            pts.append(a + (b - a) * t)
    return np.array(pts)


def _smooth_loop(poly, n=600):
    P = np.asarray(poly, float)
    P = np.vstack([P[-1], P, P[0], P[1]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, 40, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return _poly_pts(out, True)


DOOR_POLY = [(D.DOOR_Y[0] + 0.02, 0.22), (D.DOOR_Y[0] - 0.03, 0.46), (D.DOOR_Y[0], 0.80), (D.DOOR_Y[1] - 0.02, 0.80),
             (D.DOOR_Y[1] + 0.03, 0.55), (D.DOOR_Y[1] - 0.06, 0.22)]
FRUNK = [(0.0, -2.05), (0.38, -1.98), (0.44, -1.55), (0.42, -1.10), (0.0, -1.02), (-0.42, -1.10), (-0.44, -1.55), (-0.38, -1.98)]
ENGINE = [(0.0, 0.55), (0.56, 0.62), (0.58, 1.40), (0.56, 2.05), (0.0, 2.12), (-0.56, 2.05), (-0.58, 1.40), (-0.56, 0.62)]


def panel_gap_distance(P, N, mask):
    """Distance (m) from each texel to the nearest designed panel-gap line."""
    d = np.full(P.shape[:2], 1.0, np.float32)
    idx = np.nonzero(mask)
    p = P[idx]
    n = N[idx]
    res = np.full(len(p), 1.0, np.float32)
    # door outlines (YZ plane) on the body sides
    tree = cKDTree(_poly_pts(DOOR_POLY, True))
    sel = (np.abs(p[:, 0]) > 0.68)
    if sel.any():
        dd, _ = tree.query(p[sel][:, [1, 2]], distance_upper_bound=0.02)
        res[sel] = np.minimum(res[sel], np.minimum(dd, 1.0))
    # frunk lid and engine cover (XY plane) on top surfaces
    for loop, zmin in ((FRUNK, 0.35), (ENGINE, 0.70)):
        tree = cKDTree(_smooth_loop(loop))
        sel = (p[:, 2] > zmin) & (n[:, 2] > 0.2)
        if sel.any():
            dd, _ = tree.query(p[sel][:, [0, 1]], distance_upper_bound=0.02)
            res[sel] = np.minimum(res[sel], np.minimum(dd, 1.0))
    # front & rear bumper splits (planes y = const on the lower sides) + fuel flap
    for y0, zmax in ((-1.86, 0.55), (2.08, 0.60)):
        sel = (p[:, 2] < zmax) & (np.abs(p[:, 0]) > 0.6)
        res[sel] = np.minimum(res[sel], np.abs(p[sel][:, 1] - y0))
    fc = np.array([-1.0, 0.98, 0.76])
    sel = p[:, 0] < -0.8
    if sel.any():
        r = np.linalg.norm(p[sel][:, 1:] - fc[1:], axis=1)
        res[sel] = np.minimum(res[sel], np.abs(r - 0.055))
    d[idx] = res
    return d


# ----------------------------------------------------------------------------- text strip helper

def text_strip(text, w=4096, h=256, size=180, repeat=2, spacing=0.5):
    img = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT, size)
    for k in range(repeat):
        cx = int((k + 0.25) * w / repeat)
        dr.text((cx, h // 2), text, fill=255, font=font, anchor="mm")
    return np.asarray(img, np.float32) / 255.0


_STRIPS = {}


def sample_strip(key, text, u, v, **kw):
    if key not in _STRIPS:
        _STRIPS[key] = text_strip(text, **kw)
    S = _STRIPS[key]
    h, w = S.shape
    x = np.clip((u % 1.0) * (w - 1), 0, w - 1)
    y = np.clip((1 - v) * (h - 1), 0, h - 1)
    return ndimage.map_coordinates(S, [y.ravel(), x.ravel()], order=1).reshape(u.shape)


# ----------------------------------------------------------------------------- materials

def m_paint(P, N, AO, mask, aux):
    H = P.shape[:2]
    flake_r = cell(P, 0.0007, 11)
    flake = smoothstep(0.90, 0.97, flake_r)
    tint = cell(P, 0.0007, 12)[..., None]
    low = fbm(P, 3.0, 3, 5)
    base = VIOLET[None, None, :] * (0.94 + 0.12 * low[..., None])
    base = base * (1 - 0.35 * flake[..., None]) + flake[..., None] * (VIOLET * 1.7 + 0.03 * tint)
    rough = 0.50 + 0.05 * (low - 0.5) - 0.10 * flake
    metal = 0.22 + 0.40 * flake
    height = np.zeros(H, np.float32)
    # acid-green accents: twin stripes over the top and a rocker stripe on each side
    ax = np.abs(P[..., 0])
    top = smoothstep(0.15, 0.35, N[..., 2]) * (P[..., 1] < 2.30)
    stripe = top * (smoothstep(0.068, 0.072, ax) - smoothstep(0.108, 0.112, ax))
    stripe += top * (smoothstep(0.128, 0.132, ax) - smoothstep(0.138, 0.142, ax))
    side = smoothstep(0.5, 0.7, np.abs(N[..., 0])) * (P[..., 1] > -1.0) * (P[..., 1] < 0.95)
    stripe += side * (smoothstep(0.195, 0.198, P[..., 2]) - smoothstep(0.222, 0.225, P[..., 2]))
    stripe = np.clip(stripe, 0, 1)[..., None]
    base = base * (1 - stripe) + ACID * stripe
    rough = rough * (1 - stripe[..., 0]) + 0.42 * stripe[..., 0]
    metal = metal * (1 - stripe[..., 0]) + 0.05 * stripe[..., 0]
    # panel gaps -> height, AO and colour
    d = panel_gap_distance(P, N, mask)
    gap = 1 - smoothstep(0.0006, 0.0024, d)
    height -= 0.0025 * gap
    base *= (1 - 0.85 * gap)[..., None]
    rough = rough + 0.2 * gap
    micro_ao = 1 - 0.75 * (1 - smoothstep(0.0004, 0.006, d))
    return dict(base=base, rough=rough, metal=metal, height=height, ao=micro_ao)


def m_carbon(P, N, AO, mask, aux, tow=0.005):
    a, b = triplanar_uv(P, N)
    ua, vb = a / tow, b / tow
    i, j = np.floor(ua), np.floor(vb)
    warp = ((i + j) % 4) < 2                      # 2x2 twill
    fa, fb = ua - i, vb - j
    across = np.where(warp, fb, fa)
    along = np.where(warp, fa, fb)
    prof = np.sin(np.pi * across)
    fib = cell(np.stack([np.where(warp, vb * 14, ua * 14), np.zeros_like(ua), np.zeros_like(ua)], -1), 1.0, 3)
    lum = np.where(warp, 0.085, 0.040) + 0.022 * prof + 0.012 * (fib - 0.5)
    lum *= 0.95 + 0.1 * np.sin(np.pi * along) ** 0.5
    base = np.stack([lum, lum, lum * 1.08], -1)
    height = 0.00022 * prof + 0.00012 * np.sin(np.pi * along) + 0.00002 * fib
    orange = fbm(P, 9.0, 3, 21)
    rough = 0.07 + 0.09 * orange + 0.03 * (1 - prof)   # clear-coat roughness variation
    metal = np.zeros_like(lum)
    ao = 0.88 + 0.12 * prof
    return dict(base=base, rough=rough, metal=metal, height=height, ao=ao)


def m_trim(P, N, AO, mask, aux):
    g = fbm(P, 220.0, 2, 31)
    lum = 0.032 + 0.01 * g
    base = np.stack([lum, lum, lum], -1)
    return dict(base=base, rough=0.55 + 0.12 * g, metal=np.zeros_like(lum), height=0.00003 * g, ao=np.ones_like(lum))


def m_grille(P, N, AO, mask, aux, cellsz=0.011, wall=0.0018):
    a, b = triplanar_uv(P, N)
    # hexagonal (honeycomb) distance field
    s = cellsz
    q = np.stack([a / s, b / s], -1)
    r = np.array([1.0, np.sqrt(3.0)])
    h = r * 0.5
    A = np.mod(q, r) - h
    B = np.mod(q - h, r) - h
    gv = np.where((A * A).sum(-1) < (B * B).sum(-1), np.linalg.norm(A, axis=-1), np.linalg.norm(B, axis=-1))
    # approx hex edge distance using max-norm on hex axes
    Aa = np.where(((A * A).sum(-1) < (B * B).sum(-1))[..., None], A, B)
    hexd = np.maximum(np.abs(Aa[..., 0]) * 0.5 + np.abs(Aa[..., 1]) * np.sqrt(3) / 2, np.abs(Aa[..., 0]))
    edge = smoothstep(0.5 - wall / s, 0.5 - wall / s * 0.4, hexd)
    lum = 0.004 + 0.04 * edge
    base = np.stack([lum, lum, lum * 1.05], -1)
    return dict(base=base, rough=0.45 + 0.3 * (1 - edge), metal=0.2 * edge, height=-0.004 * (1 - edge), ao=0.15 + 0.85 * edge)


def m_glass(P, N, AO, mask, aux):
    sm = fbm(P, 6.0, 4, 41)
    lum = np.full(P.shape[:2], 0.05, np.float32)
    base = np.stack([lum, lum * 1.05, lum * 1.2], -1)
    alpha = np.full_like(lum, 0.30)
    # ceramic frit band along the canopy base
    frit = smoothstep(0.80, 0.765, P[..., 2]) * (P[..., 2] > 0.6)
    alpha = alpha * (1 - frit) + 0.97 * frit
    base = base * (1 - frit[..., None]) + 0.01 * frit[..., None]
    rough = 0.03 + 0.10 * smoothstep(0.55, 0.85, sm) + 0.3 * frit
    return dict(base=base, rough=rough, metal=np.zeros_like(lum), height=np.zeros_like(lum), ao=np.ones_like(lum), alpha=alpha)


def m_interior(P, N, AO, mask, aux):
    fib = cell(P, 0.0005, 51)
    g = fbm(P, 60.0, 3, 52)
    lum = 0.040 + 0.012 * g + 0.008 * fib
    base = np.stack([lum * 1.02, lum * 0.95, lum * 1.12], -1)
    height = 0.00004 * fib
    rough = 0.86 + 0.08 * fib
    ao = np.ones_like(lum)
    # diamond quilting + acid-green stitching on the seat cushions/backs
    seat = (np.abs(P[..., 0]) > 0.08) & (np.abs(P[..., 0]) < 0.52) & (P[..., 1] > -0.32) & (P[..., 2] > 0.44)
    u = (P[..., 1] + P[..., 2]) / 0.07
    v = (P[..., 2] - P[..., 1]) / 0.07
    du = np.abs(u - np.round(u)); dv = np.abs(v - np.round(v))
    seam = np.minimum(du, dv)
    quilt = seat * (1 - smoothstep(0.0, 0.05, seam))
    height = height - 0.0015 * quilt
    ao = ao - 0.35 * quilt
    stitch = seat * (smoothstep(0.065, 0.075, seam) - smoothstep(0.085, 0.095, seam)) * (np.sin((u + v) * 90) > 0.3)
    base = base * (1 - 0.8 * stitch[..., None]) + ACID * 0.55 * stitch[..., None]
    rough = rough - 0.3 * stitch
    return dict(base=base, rough=rough, metal=np.zeros_like(lum), height=height, ao=ao)


def m_tire(P, N, AO, mask, aux):
    rim_r, R, W = aux[..., 0], aux[..., 1], np.maximum(aux[..., 2], 0.1)
    x = P[..., 0]
    r = np.sqrt(P[..., 1] ** 2 + P[..., 2] ** 2)
    th = (np.arctan2(P[..., 2], P[..., 1]) / (2 * np.pi)) % 1.0
    g = fbm(P, 300.0, 2, 61)
    lum = 0.030 + 0.008 * g
    rough = 0.88 + 0.06 * g
    height = 0.00005 * g
    # tread blocks: directional lateral grooves on the contact patch
    tread = (r > R - 0.012) & (np.abs(x) < W / 2 - 0.012)
    lat = np.abs(x) / (W / 2)
    ph = (th * 64 + 1.2 * lat) % 1.0
    lgroove = tread * (lat > 0.18) * (1 - smoothstep(0.03, 0.06, np.minimum(ph, 1 - ph)))
    circ = tread * 0.0
    for gc in (0.11, 0.32):
        circ = np.maximum(circ, tread * (1 - smoothstep(0.004, 0.007, np.abs(np.abs(x) - gc * W))))
    groove = np.maximum(lgroove, circ)
    height -= 0.006 * groove
    lum = lum * (1 - 0.6 * groove)
    rough = np.where(tread, rough - 0.04, rough)
    # raised sidewall lettering on the outer face (+X)
    side = (N[..., 0] > 0.45) & (r < R - 0.015) & (r > rim_r + 0.008)
    vband = (r - (rim_r + 0.018)) / np.maximum(R - rim_r - 0.045, 0.01)
    letters = side * sample_strip("tire", "VANTA      X-1  CORSA", th, np.clip(vband, 0, 1), size=150) * (vband > 0) * (vband < 1)
    small = side * sample_strip("tire2", "345/30 ZR21  RACE COMPOUND", (th + 0.25) % 1, np.clip((vband - 0.0) * 2.2, 0, 1), size=110, repeat=2) * (vband * 2.2 < 1) * (vband > 0)
    let = np.clip(letters + 0.6 * small, 0, 1)
    height += 0.0008 * let
    lum = lum + 0.035 * let
    rough = rough - 0.12 * let
    ao = 1 - 0.6 * groove
    base = np.stack([lum, lum, lum], -1)
    return dict(base=base, rough=rough, metal=np.zeros_like(lum), height=height, ao=ao)


def m_rim(P, N, AO, mask, aux):
    r = np.sqrt(P[..., 1] ** 2 + P[..., 2] ** 2)
    brush = cell(np.stack([r / 0.00025, np.zeros_like(r), np.zeros_like(r)], -1), 1.0, 71)
    forged = fbm(P, 25.0, 4, 72)
    lum = 0.50 + 0.07 * forged + 0.04 * (brush - 0.5)
    base = np.stack([lum, lum * 1.0, lum * 1.06], -1)
    rough = 0.20 + 0.07 * brush + 0.08 * (forged - 0.5)
    return dict(base=base, rough=rough, metal=np.ones_like(lum), height=0.00002 * brush, ao=np.ones_like(lum))


def m_disc(P, N, AO, mask, aux):
    r = np.sqrt(P[..., 1] ** 2 + P[..., 2] ** 2)
    ro = np.maximum(aux[..., 1], 0.15)
    th = np.arctan2(P[..., 2], P[..., 1])
    rings = 0.5 + 0.5 * np.sin(r / 0.00035 * 2 * np.pi) * (0.5 + 0.5 * vnoise(np.stack([r * 40, th * 0, r * 0], -1), 1.0, 81))
    g = fbm(P, 40.0, 3, 82)
    lum = 0.36 + 0.06 * rings + 0.04 * g
    rough = 0.36 + 0.10 * rings + 0.05 * g
    metal = np.ones_like(lum)
    height = 0.00002 * rings
    ao = np.ones_like(lum)
    face = np.abs(N[..., 0]) > 0.7
    friction = face & (r > 0.132) & (r < ro - 0.003)
    # cross-drilled holes: 3 staggered rows x 24
    hole = np.zeros_like(lum)
    for k, rr in enumerate((0.035, 0.022, 0.009)):
        rc = ro - rr - 0.006
        a0 = (k * 2 * np.pi / 24 / 3)
        phase = (th - a0) % (2 * np.pi / 24) - np.pi / 24
        dx = phase * rc
        dr = r - rc
        dist = np.sqrt(dx * dx + dr * dr)
        hole = np.maximum(hole, 1 - smoothstep(0.0032, 0.0042, dist))
    hole *= friction
    chamfer = friction * (smoothstep(0.0032, 0.0040, 0) * 0)
    lum = lum * (1 - 0.95 * hole)
    rough = rough + 0.4 * hole
    height -= 0.004 * hole
    ao = ao - 0.85 * hole
    # vented edge: dark vane gaps on the outer rim face
    edge = (np.abs(N[..., 0]) < 0.4) & (r > ro - 0.004)
    vane = edge * ((np.abs((th * 36 / (2 * np.pi)) % 1.0 - 0.5) < 0.28) & (np.abs(P[..., 0] - np.median(P[..., 0])) < 1))
    vane = vane * (np.abs(np.abs(N[..., 0])) < 0.4)
    lum = lum * (1 - 0.85 * vane)
    ao = ao - 0.6 * vane
    # hat: black anodised
    hat = r < 0.132
    lum = np.where(hat, 0.03 + 0.01 * g, lum)
    rough = np.where(hat, 0.45, rough)
    metal = np.where(hat, 0.6, metal)
    base = np.stack([lum, lum, lum * 1.03], -1)
    return dict(base=base, rough=rough, metal=metal, height=height, ao=ao)


def m_caliper(P, N, AO, mask, aux):
    g = fbm(P, 80.0, 3, 91)
    base = np.broadcast_to(ACID * 0.92, P.shape).copy() * (0.96 + 0.06 * g)[..., None]
    rough = 0.30 + 0.06 * g
    # black "VANTA" decal on the outward face
    r = np.sqrt(P[..., 1] ** 2 + P[..., 2] ** 2)
    th = (np.arctan2(P[..., 2], P[..., 1]) / (2 * np.pi)) % 1.0
    ro = np.maximum(aux[..., 1], 0.15)
    out = np.abs(N[..., 0]) > 0.6
    thc = aux[..., 2]
    u = ((th - thc + 0.5) % 1.0 - 0.5) * 5.6 + 0.5
    v = (r - (ro - 0.045)) / 0.05
    sel = out & (u > 0) & (u < 1) & (v > 0) & (v < 1)
    let = sel * sample_strip("cal", "VANTA", np.clip(u, 0, 1), np.clip(v, 0, 1), w=1024, h=256, size=170, repeat=1)
    base = base * (1 - let[..., None]) + 0.02 * let[..., None]
    return dict(base=base, rough=rough, metal=np.zeros_like(rough), height=0.00015 * let, ao=np.ones_like(rough))


def _lights(P, N, AO, mask, aux, col):
    cellx = 0.012
    ph = (P[..., 0] / cellx) % 1.0
    led = smoothstep(0.42, 0.30, np.abs(ph - 0.5))
    glow = 0.25 + 0.75 * led
    lens = np.full(P.shape[:2], 0.85, np.float32)
    base = np.stack([lens, lens, lens], -1) * (0.6 + 0.4 * col)
    em = col[None, None, :] * glow[..., None]
    return dict(base=base, rough=0.12 + 0.1 * (1 - led), metal=np.zeros_like(lens), height=0.0003 * led, ao=np.ones_like(lens), emissive=em)


def m_lights_front(P, N, AO, mask, aux):
    return _lights(P, N, AO, mask, aux, np.array([0.85, 0.93, 1.0]))


def m_lights_rear(P, N, AO, mask, aux):
    return _lights(P, N, AO, mask, aux, np.array([1.0, 0.03, 0.02]))


MATERIALS = {
    "paint": m_paint, "carbon": m_carbon, "trim": m_trim, "grille": m_grille, "glass": m_glass,
    "interior": m_interior, "tire": m_tire, "rim": m_rim, "disc": m_disc, "caliper": m_caliper,
    "lights_front": m_lights_front, "lights_rear": m_lights_rear,
}
RES = {"paint": 4096, "carbon": 4096}  # everything else 2048


# ----------------------------------------------------------------------------- assembly

def dilate_fill(arr, mask):
    """Fill texels outside mask with nearest inside value (UV padding)."""
    if mask.all():
        return arr
    _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
    return arr[iy, ix]


def height_to_normal(h, P, mask):
    """Tangent-space (OpenGL, +Y = +V) normal from a height field in metres.
    Arrays are stored bottom-row-first (row index = v)."""
    dPdu = np.gradient(P, axis=1)
    dPdv = np.gradient(P, axis=0)
    lu = np.linalg.norm(dPdu, axis=-1)
    lv = np.linalg.norm(dPdv, axis=-1)
    med = np.median(lu[mask]) if mask.any() else 1e-3
    lu = np.clip(lu, med * 0.3, med * 3)
    lv = np.clip(lv, med * 0.3, med * 3)
    dhdu = np.gradient(h, axis=1) / lu
    dhdv = np.gradient(h, axis=0) / lv
    n = np.stack([-dhdu, -dhdv, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5, med


def to_srgb8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def save(path, arr, quality=None):
    """arr bottom-row-first -> image file (top-row-first)."""
    a = np.flipud(arr)
    if a.ndim == 2:
        img = Image.fromarray(to_srgb8(a), "L")
    elif a.shape[2] == 3:
        img = Image.fromarray(to_srgb8(a), "RGB")
    else:
        img = Image.fromarray(to_srgb8(a), "RGBA")
    if path.endswith(".jpg"):
        img.convert("RGB").save(path, quality=quality or 92, subsampling=0, optimize=True)
    else:
        img.save(path, optimize=True)


def generate(mat, P, N, AO, mask, aux):
    """Returns dict of final maps (bottom-row-first float arrays) + stats."""
    P = dilate_fill(P, mask)
    N = dilate_fill(N, mask)
    aux = dilate_fill(aux, mask)
    AO = dilate_fill(AO, mask)
    N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
    out = MATERIALS[mat](P, N, AO, mask, aux)
    nrm, mpt = height_to_normal(np.asarray(out["height"], np.float32), P, mask)
    ao = np.clip(AO * out["ao"], 0, 1)
    orm = np.stack([ao, np.clip(out["rough"], 0.02, 1), np.clip(out["metal"], 0, 1)], -1)
    base = np.clip(out["base"], 0, 1)
    if "alpha" in out:
        base = np.concatenate([base, np.clip(out["alpha"], 0, 1)[..., None]], -1)
    res = dict(basecolor=base, normal=nrm, orm=orm)
    if "emissive" in out:
        res["emissive"] = np.clip(out["emissive"], 0, 1)
    return res, dict(m_per_px=float(mpt), px_per_m=float(1.0 / mpt) if mpt > 0 else 0.0, coverage=float(mask.mean()))
