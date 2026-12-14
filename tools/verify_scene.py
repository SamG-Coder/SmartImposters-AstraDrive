"""Audit the complete editable and runtime scene with only the Python standard library."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
from collections import Counter

root = Path(__file__).resolve().parents[1]
scene = root / "scene"
parser = argparse.ArgumentParser()
parser.add_argument("--update", action="store_true", help="write the manifest after an intentional asset change")
args = parser.parse_args()

data = scene / "Content/Data"
art = scene / "Art"
with (data / "Blocks.csv").open() as f:
    placements = list(csv.reader(f))
# Transparent layers need a placement for each parked car, including duplicates.
for i in range(9):
    name = f"Traffic{i}"
    body = Counter(tuple(row[1:]) for row in placements if row[0] == name)
    glass = Counter(tuple(row[1:]) for row in placements if row[0] == name + "_Glass")
    if body != glass:
        raise ValueError(f"{name} has unmatched parked body and glass transforms")
meshes = {row[0] for row in placements} | {"GT", "GT_Glass", "Rim", "Sky", "Shade"}
for i in range(9):
    meshes.update({f"Traffic{i}", f"Traffic{i}_Glass"})
if meshes != {f.stem for f in data.glob("*.rmesh")}:
    raise ValueError("Unexpected mesh list")
faces = 0
for model in sorted(meshes):
    path = data / (model + ".rmesh")
    with path.open("rb") as f:
        magic, count = struct.unpack("<4sI", f.read(8))
        if magic != b"RDG2" or not count:
            raise ValueError(path)
        for _ in range(count):
            raw, n, t = struct.unpack("<64sII", f.read(72))
            kind, tex = raw.rstrip(b"\0").decode().split("|")
            if tex and not (art / "Maps" / (tex + ".png")).is_file():
                raise ValueError(f"Missing texture {tex}")
            if model.endswith("_Glass") and (model.startswith("GT") or model.startswith("Traffic")):
                if kind != "Pane":
                    raise ValueError(f"Unexpected glazing in {model}")
            faces += t
            f.seek(n * 56 + t * 12, 1)
        if f.tell() != path.stat().st_size:
            raise ValueError(path)
files = sorted(p for p in scene.rglob("*") if p.is_file())
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
summary = dict(meshes=len(meshes), triangles=faces, placements=len(placements),
               blends=len(list(art.rglob("*.blend"))), maps=len(list(art.rglob("*.png"))))
report = {"summary":summary, "sha256": {p.relative_to(root).as_posix():digest(p) for p in files}}
manifest = root / "scene.json"
if args.update:
    manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
elif report != json.loads(manifest.read_text(encoding="utf-8")):
    raise ValueError("Files differ from the published scene manifest")
print(summary, len(files), "scene files")
