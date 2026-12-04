# VANTA X-1 — Forma vs. no-Forma: build report

Fictional mid-engine 2-seat hypercar, 4.65 × 2.08 × 1.12 m, wheelbase 2.75 m, built as a game-ready asset twice:

* **Track A (Forma):** all geometry is authored in Forma-Pipe (`A_forma/vanta_x1.forma`) and evaluated by the
  Forma CLI built from source (`cargo build --release`, forma 0.4.4). Every exported part passes `--strict`
  (WT=ok NM=0, see `A_forma/forma_eval_LOD0.txt`). Python/bpy is only used for the post-process the brief asks for
  (axes/pivots/hierarchy, textures, LODs, collision).
* **Track B (no Forma):** headless Blender 5.3 (`pip install bpy`), bmesh + exact booleans + modifiers.

Both tracks share the design data (`src/design.py`), the procedural texture generator (`src/texgen.py`),
the finishing pipeline (`src/finish.py`) and an identical studio/camera rig (`src/studio.py`), so the
comparison isolates the modelling tool.

![comparison](comparison_hero.png)

{{OVERVIEW}}

## 1. Deliverables

| | Track A — Forma | Track B — Blender bpy |
|---|---|---|
| source | `A_forma/vanta_x1.forma` (+ `src/forma/*.py`) | `src/build_B*.py`, `src/b_geometry.py` |
| GLB LOD0 / 1 / 2 / 3 | `A_forma/vanta_x1.glb`, `_LOD1..3.glb` | `B_custom/vanta_x1.glb`, `_LOD1..3.glb` |
| FBX | `A_forma/vanta_x1.fbx` (embedded textures) | `B_custom/vanta_x1.fbx` |
| textures | `A_forma/textures/` (+ `textures_lod/`) | `B_custom/textures/` (+ `textures_lod/`) |
| renders | `A_forma/renders/` (11 shots, texture sheet, UV layout, turntable mp4/gif) | `B_custom/renders/` (same) |
| Forma extras | `forma_4view.png` (Forma's own renderer), `blueprint.svg` | — |

Conventions in every GLB: glTF 2.0, metres, **Y-up, forward = +Z, +X = car's left**, origin on the ground under
the centre of the wheelbase. Node tree:

```
VANTA_X1
├─ Body  Glass  Interior  Wing  SteeringWheel  Lights_Front  Lights_Rear
├─ Door_L (pivot = hinge) └─ Door_L_Glass        Door_R (pivot = hinge) └─ Door_R_Glass
├─ Wheel_FL (pivot = hub centre, spins about local X) └─ Brake_FL      ... FR / RL / RR
├─ Caliper_FL ... (pivot = hub centre, NOT parented to the wheel -> does not spin)
└─ UCX_Body_00..06 (convex hulls), UCX_Wheel_FL_00 ... (one cylinder per wheel)   [LOD0 GLB + FBX only]
```
Right-side wheels are the left-side geometry rotated 180° about Z (not mirrored), so tyre lettering reads correctly and
the spin axis is still local X.

## 2. Triangle counts (per node, per LOD)

LOD targets were 50 % / 20 % / 5 % of LOD0. Track B uses Blender's Decimate (collapse, UVs preserved, textures reused
at ½, ¼, ⅛ resolution). Track A uses **Forma's own `decimate`** (QEM, keeps WT=ok NM=0) and re-`unwrap`s each LOD, so
each Track A LOD gets its own re-baked texture set (also ½ / ¼ / ⅛ res). Where Forma's decimate broke `--strict`, that
part was decimated in Blender instead (see §5).

{{TRI_TABLES}}

## 3. Textures

All maps are generated procedurally in Python (numpy + Pillow + scipy, no image assets). Each material atlas is
evaluated per texel from Cycles bakes of the mesh: object-space position, normal, per-object parameters
(tyre / disc radii) and whole-car ambient occlusion. Patterns are therefore defined in real-world units
(consistent scale across UV islands and LODs) and work for any UV layout (Forma's LSCM or Blender's Smart UV).

* **BaseColor** sRGB · **Normal** OpenGL / tangent space (+Y = +V, glTF convention) · **ORM** R = AO, G = roughness,
  B = metallic · **Emissive** for both light bars (`KHR_materials_emissive_strength` = 6). Glass BaseColor carries alpha
  (alphaMode BLEND).
* GLBs embed JPEG (q92) BaseColor / ORM / Emissive and PNG Normal (+ PNG glass BaseColor for alpha). Lossless PNG masters
  are in `textures/`.
* Body paint and carbon atlases are 4096², everything else 2048². UV padding is 12 px (margin = 12 / atlas size) plus a
  16 px bake margin and nearest-texel dilation of every map to the atlas edge.

What's in the maps:

| material | content |
|---|---|
| paint | matte midnight violet, per-0.7 mm metallic flake cells (metal + roughness + tint), low-frequency roughness drift, acid-green twin top stripes + rocker stripes, **panel gaps** (door outlines, frunk, engine cover, bumper splits, fuel flap) baked into height → normal, AO and colour |
| carbon | 2×2 twill weave of 5 mm tows (warp/weft brightness, tow crown, fibre striations), clear-coat roughness variation (orange peel), weave height in the normal map |
| tire | rubber grain, 4 circumferential + 64 directional lateral grooves in the tread, **raised sidewall lettering** "VANTA X-1 CORSA" and size/compound text in height → normal (+ roughness/colour change) |
| disc | 3 staggered rows × 24 cross-drilled holes, concentric machining rings, vented edge vanes, black anodised bell |
| rim | forged / brushed gunmetal: concentric brushing lines in roughness + normal, forging mottling |
| caliper | acid-green paint, black "VANTA" decal |
| interior | alcantara-like fibre noise, diamond quilting + acid-green stitching on the seats |
| grille | hexagonal honeycomb mesh (walls raised, cells deep in AO + height) |
| trim | satin black plastic grain |
| glass | dark tint, alpha 0.3, smudge roughness, opaque ceramic frit band along the canopy base |
| lights_front / _rear | segmented LED strip emissive pattern (12 mm pitch), cool white / red |

AO: Cycles AO bake of the **whole car** (all parts occlude each other, 0.6 m distance) multiplied with per-material
micro-occlusion (panel gaps, drilled holes, grooves, quilting). Measured texel density per atlas is in the tables above.

## 4. Validation

`npx gltf-validator` does not work: the npm package `gltf-validator` is a library with no `bin` entry
(`npm error could not determine executable to run`). `src/validate.mjs` runs the same official Khronos validator
through its JS API (`validateBytes`). Output for every GLB:

```
{{VALIDATOR}}
```

Geometry checks (`--strict` in Forma for Track A, bmesh checks for both tracks after export):

{{GEOCHECK}}

## 5. What worked, what failed, Forma limitations hit

{{NOTES}}

## 6. Importing into engines

**Common:** metres, Y-up, forward +Z, so no rotation/scale fix is needed for glTF importers. Wheels spin about their
local X; steer by rotating `Wheel_F*` (and `Caliper_F*`, which is deliberately not parented to the wheel) about the
vertical axis at the same pivot. Doors open by rotating `Door_L/R` about their local X (scissor). Hide or strip
`UCX_*` nodes from rendering.

**Unity (2022+/6):** install *glTFast* (com.unity.cloud.gltfast) and drop in `vanta_x1.glb`, or use the FBX.
Put LOD0-3 under one `LODGroup`. For `UCX_*`: remove the MeshRenderer and add a convex `MeshCollider`. Add
`WheelCollider`s on empties at the `Wheel_*` pivots (radius 0.347 m front / 0.370 m rear) and copy their pose
to the wheel nodes each frame. ORM maps go straight into URP/HDRP Lit via a small shader graph (R→AO, G→smoothness
= 1-G, B→metallic) — glTFast's own shaders read them as is.

**Unreal Engine 5:** import `vanta_x1.fbx` (or the GLB via Interchange / glTF importer). `UCX_Body_##` follows
UE's custom-collision naming. Add `vanta_x1_LOD1..3` in the Static Mesh editor (*LOD Import*). For a Chaos
vehicle, import the FBX as a Skeletal Mesh with *Import Meshes in Bone Hierarchy* so `Wheel_*` become bones.
Normal maps are OpenGL-style: tick **Flip Green Channel** on the normal textures when they come in through FBX
(the glTF importer handles it).

**Godot 4.x:** import the GLB directly (ORM, emissive strength and alpha blend are supported). Rename `UCX_*`
nodes with a `-colonly` suffix (or use an import script) to get collision-only shapes. Use `VehicleBody3D` with
`VehicleWheel3D` nodes at the wheel pivots. Use visibility ranges for LOD1-3, or let Godot's auto-LOD work on LOD0.
