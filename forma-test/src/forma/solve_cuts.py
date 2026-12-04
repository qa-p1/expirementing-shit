"""Find boolean-cutter nudges that keep Forma's --strict invariants (WT=ok NM=0).

Forma's CSG on dense curved (subsurf) meshes is sensitive to near-tangent /
near-coincident configurations: the same cut can pass or fail when moved by a
fraction of a millimetre.  This script evaluates the body/canopy boolean chain
step by step and, for every step, tries a short list of sub-millimetre to
few-millimetre nudges until the result passes --strict.  The chosen offsets are
written to cuts.json and baked into vanta_x1.forma by gen_forma.py.
"""
import itertools
import json
import os
import subprocess
import sys

FORMA = os.environ.get("FORMA_BIN", "/home/user/wrong-nebula/forma/target/release/forma")
HERE = os.path.dirname(os.path.abspath(__file__))

NUDGES = [(0, 0, 0), (0.0011, 0, 0), (0, 0.0013, 0), (0, 0, 0.0017), (-0.0023, 0.0007, 0), (0.0031, -0.0019, 0.0011),
          (0, -0.0029, 0.0021), (0.0047, 0.0031, -0.0013), (-0.0041, -0.0037, 0.0029), (0.0063, 0.0011, 0.0041),
          (0.0083, -0.0051, -0.0027), (-0.0071, 0.0067, 0.0053), (0.011, 0.002, -0.006), (-0.013, -0.009, 0.004)]
# plus a deterministic pseudo-random tail (up to ~1.5 cm) for stubborn cuts
import random as _r
_g = _r.Random(7)
NUDGES += [tuple(round(_g.uniform(-0.015, 0.015), 4) for _ in range(3)) for _ in range(40)]


def run(script):
    p = subprocess.run([FORMA, "eval", "--strict", "-"], input=script, capture_output=True, text=True, timeout=600)
    return p.returncode == 0, (p.stdout + p.stderr).strip().splitlines()[:3]


def solve(prelude, steps):
    """steps: list of (name, template) where template uses {dx},{dy},{dz} and {prev}."""
    chosen = {}
    chain = ""
    prev = steps[0][2]
    for name, tmpl, _ in steps:
        ok = False
        for k, (dx, dy, dz) in enumerate(NUDGES):
            expr = tmpl.format(prev=prev, dx=dx, dy=dy, dz=dz)
            script = prelude + chain + f"\n{name} = {expr}\nchk = {name}\n"  # named part => strict check applies
            ok, out = run(script)
            print(f"{name} nudge#{k} ({dx},{dy},{dz}) -> {'OK' if ok else out[0][:110]}", flush=True)
            if ok:
                chosen[name] = (dx, dy, dz)
                chain += f"\n{name} = {expr}\n"
                break
        if not ok:
            print("FAILED", name); sys.exit(1)
        prev = name
    return chosen


if __name__ == "__main__":
    spec = json.load(open(os.path.join(HERE, "cut_steps.json")))
    prelude = open(os.path.join(HERE, spec["prelude"])).read()
    res = {}
    for chain in spec["chains"]:
        res.update(solve(prelude, [(s["name"], s["expr"], chain["start"]) for s in chain["steps"]]))
    json.dump(res, open(os.path.join(HERE, "cuts.json"), "w"), indent=1)
    print("SOLVED", res)
