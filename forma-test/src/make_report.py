"""Validate all GLBs, build comparison.png, REPORT.md tables and the deliverable zip.

python3 make_report.py   (paths relative to forma-test/)
"""
import json
import os
import subprocess
import zipfile

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "out")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
TRACKS = {"A_forma": "Track A: Forma", "B_custom": "Track B: Blender bpy (no Forma)"}


def validate():
    files = []
    for t in TRACKS:
        for f in sorted(os.listdir(os.path.join(OUT, t))):
            if f.endswith(".glb"):
                files.append(os.path.join(OUT, t, f))
    p = subprocess.run(["node", os.path.join(ROOT, "src", "validate.mjs")] + files, capture_output=True, text=True, cwd=ROOT)
    txt = p.stdout + p.stderr
    open(os.path.join(OUT, "validator_output.txt"), "w").write(txt)
    return txt, p.returncode


def comparison():
    shots = ["hero", "front34", "rear34", "side"]
    W, H = 960, 540
    img = Image.new("RGB", (W * 2 + 30, 90 + (H + 20) * len(shots)), (12, 12, 15))
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 30)
    for j, (t, lab) in enumerate(TRACKS.items()):
        d.text((10 + j * (W + 10) + W // 2, 45), lab, fill=(230, 230, 235), font=f, anchor="mm")
        for i, s in enumerate(shots):
            p = os.path.join(OUT, t, "renders", f"{s}.png")
            if os.path.exists(p):
                img.paste(Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS), (10 + j * (W + 10), 90 + i * (H + 20)))
    img.save(os.path.join(OUT, "comparison.png"))
    # compact hero-only version
    hero = Image.new("RGB", (W * 2 + 30, H + 90), (12, 12, 15))
    d = ImageDraw.Draw(hero)
    for j, (t, lab) in enumerate(TRACKS.items()):
        d.text((10 + j * (W + 10) + W // 2, 45), lab, fill=(230, 230, 235), font=f, anchor="mm")
        p = os.path.join(OUT, t, "renders", "hero.png")
        if os.path.exists(p):
            hero.paste(Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS), (10 + j * (W + 10), 80))
    hero.save(os.path.join(OUT, "comparison_hero.png"))


def tri_tables():
    md = []
    for t, lab in TRACKS.items():
        st = json.load(open(os.path.join(OUT, t, "stats.json")))
        lods = st["lods"]
        names = sorted({n for l in lods.values() for n in l}, key=lambda n: (n.startswith("UCX"), n))
        md.append(f"\n#### {lab}\n")
        md.append("| node | " + " | ".join(lods) + " |")
        md.append("|---|" + "---:|" * len(lods))
        for n in names:
            md.append(f"| `{n}` | " + " | ".join(str(lods[l].get(n, "")) for l in lods) + " |")
        tot = {l: sum(v for k, v in lods[l].items() if not k.startswith("UCX")) for l in lods}
        md.append("| **total (render)** | " + " | ".join(f"**{tot[l]}** ({100 * tot[l] / tot['LOD0']:.0f}%)" for l in lods) + " |")
        md.append("\nTextures (" + lab + "):\n")
        md.append("| material | res | measured texel density | maps |")
        md.append("|---|---:|---:|---|")
        for m, s in sorted(st["textures"].items()):
            maps = ", ".join(sorted(k for k in s["files"] if not k.endswith("_jpg")))
            md.append(f"| {m} | {s['res']}² | {s['px_per_m']:.0f} px/m | {maps} |")
    return "\n".join(md)


def make_zip():
    z = os.path.join(ROOT, "vanta_x1_package.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for base, dirs, files in os.walk(OUT):
            if "/work" in base or "turntable_frames" in base:
                continue
            for f in files:
                p = os.path.join(base, f)
                zf.write(p, os.path.relpath(p, ROOT))
        for base, dirs, files in os.walk(os.path.join(ROOT, "src")):
            if "__pycache__" in base:
                continue
            for f in files:
                p = os.path.join(base, f)
                zf.write(p, os.path.relpath(p, ROOT))
        zf.write(os.path.join(ROOT, "README.md"), "README.md")
    return z


if __name__ == "__main__":
    txt, rc = validate()
    print(txt)
    comparison()
    open(os.path.join(OUT, "tri_tables.md"), "w").write(tri_tables())
    if os.path.exists(os.path.join(OUT, "REPORT.md")):
        z = make_zip()
        print("zip", z, os.path.getsize(z) / 1e6, "MB")
