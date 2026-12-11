"""Render a synthetic phone photo of tools lying on the reference plate (for testing)."""
import sys, json, argparse
import numpy as np, cv2
from PIL import Image
from shapely.geometry import box, Point, Polygon
from shapely.ops import unary_union
from shapely import affinity
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gridfinity-tool-bins", "scripts"))
from common import (MARKERS_A, MARKERS_B, PLATE_W, PLATE_H, marker_black_cells, marker_zone)

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--cam", default="200,110,1100")   # camera centre mm
ap.add_argument("--look", default="100,100")       # look-at point on plate
ap.add_argument("--f35", type=float, default=52)
ap.add_argument("--exif", type=int, default=1)
ap.add_argument("--ext", type=int, default=0)
ap.add_argument("--dark", type=int, default=0)
ap.add_argument("--tools", default="wrench")
a = ap.parse_args()

S = 10  # texture px/mm
width = PLATE_W * (2 if a.ext else 1)
ids = {**MARKERS_A, **(MARKERS_B if a.ext else {})}
base, ink = ((35, 35, 35), (240, 240, 240)) if a.dark else ((238, 238, 235), (20, 20, 20))
tex = np.zeros((int(PLATE_H * S), int(width * S), 3), np.uint8); tex[:] = base

def fill(img, geom, col, sc=S, H=PLATE_H, hole=None):
    for p in getattr(geom, "geoms", [geom]):
        if p.is_empty: continue
        pts = np.asarray(p.exterior.coords); pts = np.column_stack([pts[:, 0] * sc, (H - pts[:, 1]) * sc])
        cv2.fillPoly(img, [pts.astype(np.int32)], col, cv2.LINE_AA)
        for h in p.interiors:
            q = np.asarray(h.coords); q = np.column_stack([q[:, 0] * sc, (H - q[:, 1]) * sc])
            cv2.fillPoly(img, [q.astype(np.int32)], hole if hole is not None else base, cv2.LINE_AA)

for i in ids:
    if a.dark:
        fill(tex, marker_zone(i), ink); fill(tex, marker_black_cells(i), base, hole=ink)
    else:
        fill(tex, marker_black_cells(i), ink, hole=base)
if a.ext:
    cv2.line(tex, (int(240 * S), 0), (int(240 * S), tex.shape[0]), (120, 120, 120), 2)

# --- tools (true outlines, mm), with heights
def wrench(cx, cy, L=170, ang=0):
    g = unary_union([box(-L / 2 + 15, -7, L / 2 - 15, 7), Point(-L / 2 + 12, 0).buffer(13),
                     Point(L / 2 - 12, 0).buffer(15)])
    g = g.difference(box(L / 2 - 8, -6, L / 2 + 10, 6))  # open jaw
    return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), cx, cy)

tools = []
if "wrench" in a.tools: tools.append(("wrench", wrench(100, 120, 160, 8), 6.0))
if "screwdriver" in a.tools:
    sd = unary_union([box(-50, -11, 20, 11).buffer(3), box(20, -3, 90, 3)])
    tools.append(("screwdriver", affinity.translate(sd, 100 if not a.ext else 250, 75), 25.0))
if "long" in a.tools:
    tools.append(("long", wrench(200, 100, 330, 0), 7.0))
json.dump([{"name": n, "outline": np.asarray(g.exterior.coords).tolist(), "height": h} for n, g, h in tools],
          open(a.out + ".truth.json", "w"))

# --- camera
w, h = 4032, 3024
f = a.f35 / 43.267 * np.hypot(w, h)
K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
C = np.array([float(v) for v in a.cam.split(",")])
L = np.array([*[float(v) for v in a.look.split(",")], 0.0])
z = L - C; z /= np.linalg.norm(z)
up = np.array([0, 1.0, 0]); x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
R = np.vstack([x, y, z]); t = -R @ C
P = K @ np.column_stack([R, t])
def proj(pts3):
    pts3 = np.column_stack([pts3, np.ones(len(pts3))]); q = (P @ pts3.T).T; return q[:, :2] / q[:, 2:]

img = np.zeros((h, w, 3), np.uint8); img[:] = (40, 70, 110)
img = (img + np.random.normal(0, 6, img.shape)).clip(0, 255).astype(np.uint8)
Hm = K @ np.column_stack([R[:, 0], R[:, 1], t])
Ttex = np.array([[1 / S, 0, 0], [0, -1 / S, PLATE_H], [0, 0, 1]])
warped = cv2.warpPerspective(tex, Hm @ Ttex, (w, h), flags=cv2.INTER_LINEAR)
m = cv2.warpPerspective(np.full(tex.shape[:2], 255, np.uint8), Hm @ Ttex, (w, h))
img[m > 0] = warped[m > 0]
# soft shadows then tools
shadow = img.copy()
for n, g, ht in tools:
    sg = affinity.translate(g, 2.5, -2.5).buffer(1.5)
    q = proj(np.column_stack([np.asarray(sg.exterior.coords), np.zeros(len(sg.exterior.coords))]))
    cv2.fillPoly(shadow, [q.astype(np.int32)], (150, 150, 150) if not a.dark else (20, 20, 20), cv2.LINE_AA)
img = cv2.addWeighted(img, 0.45, shadow, 0.55, 0)
img = cv2.GaussianBlur(img, (0, 0), 2.0) if False else img
for n, g, ht in tools:
    col = (70, 72, 78) if not a.dark else (190, 195, 200)
    b = np.asarray(g.exterior.coords)
    bot = proj(np.column_stack([b, np.zeros(len(b))])); top = proj(np.column_stack([b, np.full(len(b), ht)]))
    for i in range(len(b) - 1):
        quad = np.array([bot[i], bot[i + 1], top[i + 1], top[i]])
        cv2.fillPoly(img, [quad.astype(np.int32)], col, cv2.LINE_AA)
    cv2.fillPoly(img, [bot.astype(np.int32)], col, cv2.LINE_AA)
    cv2.fillPoly(img, [top.astype(np.int32)], tuple(c + 15 for c in col), cv2.LINE_AA)
img = cv2.GaussianBlur(img, (0, 0), 1.2)
img = (img + np.random.normal(0, 3, img.shape)).clip(0, 255).astype(np.uint8)
pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
ex = Image.Exif()
if a.exif:
    ex.get_ifd(0x8769)[41989] = int(a.f35)
pil.save(a.out, quality=90, exif=ex.tobytes())
print("saved", a.out)
