#!/usr/bin/env python3
"""Zip the skill folder into a .skill file that Claude can install.

    python tools/package_skill.py [out_dir]     -> out_dir/gridfinity-tool-bins.skill (default: dist/)
"""
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKILL = os.path.join(ROOT, "gridfinity-tool-bins")
out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "dist")
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, "gridfinity-tool-bins.skill")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for d, dirs, files in os.walk(SKILL):
        dirs[:] = [x for x in dirs if x not in ("__pycache__", "evals")]
        for f in files:
            if f.endswith(".pyc"):
                continue
            p = os.path.join(d, f)
            z.write(p, os.path.relpath(p, ROOT))
print("wrote", out)
