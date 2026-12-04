# forma-test — VANTA X-1 hypercar, built twice

A fictional mid-engine hypercar (**VANTA X-1**) built as a game-ready asset in two ways, then
rendered in the same studio for a side-by-side comparison:

| | Track A — **Forma** | Track B — **no Forma** |
|---|---|---|
| Geometry | [`wrong-nebula/forma`](https://github.com/wrong-nebula/forma) Forma-Pipe script (`out/A_forma/vanta_x1.forma`): loft, sweep, extrude2d, revolve, booleans, subsurf(crease), mirror, pattern_radial, unwrap, smooth, decimate | headless Blender 5.3 (`pip install bpy`) + bmesh: spline-lofted body, exact booleans, real panel gaps, Smart UV, Decimate |
| Textures | shared procedural pipeline (numpy/Pillow) driven by Cycles bakes | same |
| Output | `out/A_forma/` | `out/B_custom/` |

Read **[`out/REPORT.md`](out/REPORT.md)** for triangle counts, texture list, validator output,
what worked / failed, Forma limitations hit and Unity/Unreal/Godot import notes.
`out/comparison.png` puts the renders side by side.

## Layout

```
forma-test/
  src/
    design.py          shared dimensions + key cross-sections (both tracks)
    forma/             Track A: vanta_x1.forma.tmpl, solve_cuts.py (boolean nudge solver), gen_forma.py
    b_geometry.py      Track B: modelling primitives (loft, revolve, sweep, booleans ...)
    build_B_geo.py     Track B: assembly, node names, pivots, hierarchy
    build_B.py         Track B: full build (geometry -> UV -> bake -> textures -> GLB/FBX/LODs)
    build_A.py         Track A: Forma GLB -> nodes/pivots/atlases/textures -> GLB/FBX/LODs
    finish.py          shared: UV atlases, Cycles bakes, materials, collisions, export
    texgen.py          shared: procedural PBR textures (carbon twill, paint flakes, tyre tread + lettering, ...)
    studio.py render.py  shared studio + cameras, beauty renders, turntable
    make_report.py validate.mjs  gltf-validator wrapper, comparison image, tables, zip
  out/
    A_forma/  vanta_x1.forma, vanta_x1.glb (+LOD1-3), .fbx, textures/, renders/, blueprint.svg, forma_4view.png
    B_custom/ vanta_x1.glb (+LOD1-3), .fbx, textures/, renders/
    comparison.png  REPORT.md
```

## Re-run

```bash
# deps
pip install bpy==5.3.0 numpy pillow scipy trimesh rtree pygltflib
(cd /path/to/forma && cargo build --release)          # FORMA_BIN defaults to /home/user/wrong-nebula/forma/target/release/forma
npm install                                            # gltf-validator (library; src/validate.mjs is the CLI)

cd src
python3 build_B.py                                     # Track B  (~20 min on 4 CPU cores)
python3 forma/solve_cuts.py && python3 forma/gen_forma.py   # Track A geometry with Forma
python3 build_A.py                                     # Track A post-process
python3 render.py ../out/A_forma "Track A: Forma" --sheets --turntable
python3 render.py ../out/B_custom "Track B: Blender bpy" --sheets --turntable
python3 make_report.py
```

The `vanta_x1_package.zip` (everything) is not committed: it's over GitHub's 100 MB file limit. Rebuild it
with `make_report.py`.
