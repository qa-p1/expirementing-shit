"""Generate the final vanta_x1.forma and run Forma for Track A.

1. fill the template with the solver-chosen boolean nudges (cuts.json)
2. evaluate once, ray-cast the exported body to fit the front LED bar onto the nose
3. final strict eval: scene .glb + Forma's own 4-view .png + .svg blueprint
4. LOD1-3 via Forma's own `decimate` (QEM) + `unwrap`

python3 gen_forma.py <out_dir>
"""
import json
import os
import re
import subprocess
import sys

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
FORMA = os.environ.get("FORMA_BIN", "/home/user/wrong-nebula/forma/target/release/forma")
OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "out", "A_forma"))
WORK = os.path.join(OUT, "work")
os.makedirs(WORK, exist_ok=True)


def forma(args, script_path):
    p = subprocess.run([FORMA, "eval", "--strict", "--scene"] + args + [script_path], capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit(f"forma failed ({p.returncode})")
    return p.stdout


def fill(tmpl, cuts, light_path):
    def rep(m):
        dx, dy, dz = cuts[m.group(1)]
        return f"{dx}, {dy}, {dz}"
    s = re.sub(r"\{N:([_a-z0-9]+)\}", rep, tmpl)
    s = s.replace("{N:...}", "{N:...}")
    pts = ", ".join(f"({x:.4f}, {y:.4f}, {z:.4f})" for x, y, z in light_path)
    s = s.replace("LIGHT_PATH", f"[{pts}]")
    # Forma smooth normals (angle-weighted, 40 deg hard edges) on every exported part
    s = s.replace("| unwrap()", "| smooth(40) | unwrap()")
    return s


def light_path_from(body_glb):
    sc = trimesh.load(body_glb, force="scene")
    mesh = None
    for name, g in sc.geometry.items():
        if name.startswith("body") and not name.startswith("body_"):
            mesh = g
    if mesh is None:
        mesh = sc.dump(concatenate=True)
    # Forma GLB is Y-up: (x, y, z)_forma -> (x, z, -y)_gltf
    xs = np.linspace(-0.86, 0.86, 25)
    pts = []
    for x in xs:
        z = 0.335 + 0.08 * (abs(x) / 0.86) ** 2
        origin = np.array([[x, z, 3.0]])          # in glTF frame, in front of the car (+Z = forward)
        d = np.array([[0.0, 0.0, -1.0]])
        loc, _, _ = mesh.ray.intersects_location(origin, d, multiple_hits=False)
        yb = -float(loc[0][2]) if len(loc) else -2.18   # back to Forma/Blender Y
        pts.append((x, yb - 0.004, z))
    return pts


if __name__ == "__main__":
    tmpl = open(os.path.join(HERE, "vanta_x1.forma.tmpl")).read()
    cuts = json.load(open(os.path.join(HERE, "cuts.json")))
    guess = [(x, -2.18 + 0.05 * (abs(x) / 0.86) ** 2, 0.335 + 0.08 * (abs(x) / 0.86) ** 2) for x in np.linspace(-0.86, 0.86, 9)]
    src = fill(tmpl, cuts, guess)
    p0 = os.path.join(WORK, "pass0.forma")
    open(p0, "w").write(src)
    forma(["--out", os.path.join(WORK, "pass0.glb")], p0)
    lp = light_path_from(os.path.join(WORK, "pass0.glb"))
    src = fill(tmpl, cuts, lp)
    final = os.path.join(OUT, "vanta_x1.forma")
    open(final, "w").write(src)
    obs = forma(["--out", os.path.join(WORK, "forma_scene.glb"), "--render", os.path.join(OUT, "forma_4view.png"),
                 "--size", "1600", "--draw", os.path.join(OUT, "blueprint.svg")], final)
    open(os.path.join(OUT, "forma_eval_LOD0.txt"), "w").write(obs)
    print(obs[:4000])
    parts = re.findall(r"^- ([a-z_0-9]+): ", obs, re.M)
    # LODs with Forma's own QEM decimate (keeps WT=ok NM=0), then re-unwrap
    counts = dict(re.findall(r"^- ([a-z_0-9]+): V=\d+ F=(\d+)", obs, re.M))
    lod_log = {}
    for lvl, ratio in ((1, 0.5), (2, 0.2), (3, 0.05)):
        skip = {p for p in parts if int(counts.get(p, 0)) < 120}   # tiny parts: nothing to gain
        for attempt in range(12):
            lod_src = src + "\n# ---- LOD%d: Forma QEM decimate (ratio %.2f) ----\n" % (lvl, ratio)
            for p in parts:
                if p not in skip:
                    lod_src += f"{p} = {p} | decimate(ratio={ratio}) | smooth(40) | unwrap()\n"
            lp_ = os.path.join(WORK, f"vanta_x1_LOD{lvl}.forma")
            open(lp_, "w").write(lod_src)
            pr = subprocess.run([FORMA, "eval", "--strict", "--scene", "--out", os.path.join(WORK, f"forma_scene_LOD{lvl}.glb"), lp_],
                                capture_output=True, text=True)
            if pr.returncode == 0:
                break
            m = re.search(r"invariant violation on '([a-z_0-9]+)'|line \d+: .*?'([a-z_0-9]+)'", pr.stdout + pr.stderr)
            bad = (m.group(1) or m.group(2)) if m else None
            print(f"LOD{lvl} attempt {attempt}: decimate failed on {bad} -> keep it undecimated")
            if not bad or bad in skip:
                raise SystemExit(pr.stdout + pr.stderr)
            skip.add(bad)
        lod_log[f"LOD{lvl}"] = sorted(skip)
        open(os.path.join(OUT, f"forma_eval_LOD{lvl}.txt"), "w").write(pr.stdout)
        print(f"LOD{lvl}:", pr.stdout.splitlines()[0])
    json.dump(lod_log, open(os.path.join(OUT, "forma_lod_skipped.json"), "w"), indent=1)
