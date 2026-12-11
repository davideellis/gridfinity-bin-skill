#!/usr/bin/env bash
# Synthetic end-to-end check: render fake phone photos of tools on the reference plate,
# trace them, compare against the true outlines, then build a bin and check its meshes.
# Usage: tests/run_tests.sh   (needs: opencv-python-headless shapely manifold3d numpy matplotlib pillow trimesh)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
S="$HERE/../gridfinity-tool-bins/scripts"
OUT="$(mktemp -d)"
cd "$OUT"

echo "== light plate, wrench + screwdriver, 2x zoom"
python3 "$HERE/render_synthetic.py" --out s1.jpg --tools wrench,screwdriver --cam 120,90,1000 >/dev/null
python3 "$S/trace_tools.py" s1.jpg --out t1 >/dev/null
python3 "$HERE/compare.py" t1/trace.json s1.jpg.truth.json 1.0 | grep corrected

echo "== dark plate + extension, long tool, 1x"
python3 "$HERE/render_synthetic.py" --out s2.jpg --tools long --ext 1 --dark 1 --cam 210,100,1000 --look 200,100 --f35 26 >/dev/null
python3 "$S/trace_tools.py" s2.jpg --out t2 >/dev/null
python3 "$HERE/compare.py" t2/trace.json s2.jpg.truth.json 1.0 | grep corrected

echo "== build a bin and check it is watertight"
cat > bin.json <<'EOF'
{"name": "test-bin", "label": "Test",
 "tools": [{"trace": "t1/trace.json", "id": 0, "name": "A", "depth": 8, "shape": "round"},
           {"trace": "t1/trace.json", "id": 1, "name": "B", "depth": 6, "shape": "flat"}]}
EOF
python3 "$S/make_bin.py" bin.json --out bin >/dev/null
python3 - <<'EOF'
import glob, trimesh
bad = 0
for f in sorted(glob.glob("bin/*.stl")):
    m = trimesh.load(f); m.merge_vertices()
    print(f, "watertight" if m.is_watertight else "NOT WATERTIGHT")
    bad += not m.is_watertight
raise SystemExit(bad)
EOF
echo "all good (outputs in $OUT)"
