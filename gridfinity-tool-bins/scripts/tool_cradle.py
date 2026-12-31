#!/usr/bin/env python3
"""Two small Gridfinity cradles for one big, long tool lying flat (large adjustable wrench, pry bar...).

Instead of a full-length tray, two blocks hold the tool: one where it flares into the head, one
around the end of the handle. Both are cut with the tool's own traced outline, so the flare stops it
sliding one way and the closed end stops it the other. The head hangs clear of the baseplate.

Usage: tool_cradle.py cradle.json --out DIR
cradle.json: {"name", "label", "trace": "trace.json", "id": 0, "scale": 0.96 (parallax: true/traced
length), "head_left": true, "handle_thickness", "head_thickness", "thick_to": mm from the head tip where
the thick part ends, "depth": 9, "clearance": 1.0, "end_gap": mm of block past the handle end,
"span": columns from the head cradle to the end cradle inclusive, "rows": 2, "shift_y": 0}
"""
import argparse, json, math, os, sys
import numpy as np
from shapely import affinity
from shapely.geometry import Polygon, box
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GRID, BIN_GAP, OUTER_R, INLAY_T, rounded_rect, extrude, text_geom, write_3mf, geom_patch, ensure_dir
import make_bin as mb

D = {"depth": 9.0, "clearance": 1.0, "end_gap": 20.0, "span": 7, "rows": 2, "shift_y": 0.0, "head_clear": 0.8,
     "baseplate_top": 4.4, "label_height": 6.0, "head_left": True, "scale": 1.0, "two_color": True}


def build(raw, base, out):
    c = {**D, **raw}
    tr = json.load(open(os.path.join(base, c["trace"])))
    p = Polygon(tr["tools"][c["id"]]["outline_mm"]).buffer(0)
    p = affinity.scale(p, c["scale"], c["scale"], origin=(0, 0))
    if not c["head_left"]:
        p = affinity.rotate(p, 180, origin=(0, 0))

    def sec(g, x):
        b = g.intersection(box(x, -999, x + 1, 999)).bounds
        return b[1], b[3]
    b = p.bounds; L = b[2] - b[0]
    xs = b[0] + L * np.linspace(.4, .85, 20)
    m = np.polyfit(xs, [sum(sec(p, x)) / 2 for x in xs], 1)
    p = affinity.rotate(p, -math.degrees(math.atan(m[0])), origin=(0, 0)); b = p.bounds
    yc = np.mean([sum(sec(p, x)) / 2 for x in b[0] + L * np.linspace(.4, .85, 20)])
    p = affinity.translate(p, -b[0], -yc)                       # tip at x 0, handle axis at y 0
    foot = p.buffer(c["clearance"])
    # columns are counted back from the block that closes the handle end
    right = p.bounds[2] + c["clearance"] + c["end_gap"]
    n_head = math.ceil((c["span"] * GRID - BIN_GAP - right + 1) / -GRID) if right > c["span"] * GRID - BIN_GAP + 1 else 0
    ny_f, H = c["rows"], c["rows"] * GRID - BIN_GAP
    foot = affinity.translate(foot, 0, c["shift_y"]); tool = affinity.translate(p, 0, c["shift_y"])
    drop = (c["head_thickness"] - c["handle_thickness"]) / 2    # head hangs this far below the handle
    z_f = math.ceil((c["baseplate_top"] + c["head_clear"] + drop + 0.5) * 10) / 10
    top = z_f + c["depth"]
    thick = foot.intersection(box(-99, -999, c["thick_to"] + c["clearance"], 999))
    ensure_dir(out); files, vol, blocks = [], 0, []
    for k, nm in ((c["span"] - 1, "head-cradle"), (0, "end-cradle")):
        x1 = right - k * GRID; x0 = x1 - (GRID - BIN_GAP); cx = (x0 + x1) / 2
        body = mb.bin_body(1, c["rows"], top).translate((cx, 0, 0))
        if thick.bounds and thick.bounds[2] > x0:
            sys.exit("ERROR: the thick part reaches the head cradle; raise end_gap or lower span")
        body = body - extrude(foot, z_f, top + 1)
        parts = [("bin", body, 1)]
        if nm == "head-cradle" and c.get("label"):
            t = text_geom(c["label"], c["label_height"], 0, 0, max_width=GRID - 9)
            lo = max(sec(foot, x)[1] for x in np.arange(x0, x1, 2)); lo2 = min(sec(foot, x)[0] for x in np.arange(x0, x1, 2))
            y = (lo2 - H / 2) / 2 if (lo2 + H / 2) >= (H / 2 - lo) else (lo + H / 2) / 2
            if max(lo2 + H / 2, H / 2 - lo) < c["label_height"] + 2.5:
                sys.exit("ERROR: no room for the label beside the handle")
            t = affinity.translate(t, cx, y)
            body = body - extrude(t, top - INLAY_T, top + 1)
            parts = [("bin", body, 1)] + ([("accent", extrude(t, top - INLAY_T, top), 2)] if c["two_color"] else [])
        else:
            t = None
        parts = [(a, q.translate((-cx, 0, 0)), e) for a, q, e in parts]
        f = f"{c['name']}_{nm}.3mf"; write_3mf(os.path.join(out, f), parts, f[:-4])
        files.append(f); vol += body.volume(); blocks.append((x0, x1, t))
    # grid squares used
    col0 = right - math.ceil(right / GRID) * GRID
    cells = set(); nx = round((right - col0) / GRID); r_lo = math.floor((tool.bounds[1] + H / 2) / GRID); r_hi = math.floor((tool.bounds[3] + H / 2) / GRID)
    for i in range(nx):
        for r in range(r_lo, r_hi + 1):
            q = box(col0 + i * GRID, -H / 2 + r * GRID, col0 + (i + 1) * GRID - BIN_GAP, -H / 2 + (r + 1) * GRID - BIN_GAP)
            if q.intersects(tool) or (0 <= r < ny_f and any(abs(q.bounds[2] - bb[1]) < 1 for bb in blocks)):
                cells.add((i, r))
    s = {"name": c["name"], "files": files, "holder_height_mm": round(top, 1), "slot_floor_mm": z_f, "plastic_cm3": round(vol / 1000, 1),
         "area_units": [nx, r_hi - r_lo + 1], "squares_used": len(cells), "rows_below": -r_lo, "empty_columns_between": c["span"] - 2,
         "columns_left_of_head_cradle": nx - c["span"], "tool_length_mm": round(L, 1),
         "tallest_above_baseplate_mm": round(z_f + c["handle_thickness"] + drop - c["baseplate_top"], 1)}
    json.dump(s, open(os.path.join(out, c["name"] + "_summary.json"), "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 5))
    for i in range(nx):
        for r in range(r_lo, r_hi + 1):
            ax.add_patch(plt.Rectangle((col0 + i * GRID, -H / 2 + r * GRID), GRID - BIN_GAP, GRID - BIN_GAP,
                                       fc="#dfe6ee" if (i, r) in cells else "#f7f7f7", ec="#bbb"))
    for x0, x1, t in blocks:
        ax.add_patch(geom_patch(rounded_rect(GRID - BIN_GAP, H, OUTER_R, (x0 + x1) / 2, 0), fc="#555", ec="k"))
    ax.add_patch(geom_patch(tool, fc="#b8c2cc", ec="#334", alpha=.85))
    for *_, t in blocks:
        if t is not None: ax.add_patch(geom_patch(t, fc="#f07020", ec="none"))
    ax.set_xlim(col0 - 4, right + 4); ax.set_ylim(-H / 2 + r_lo * GRID - 4, -H / 2 + (r_hi + 1) * GRID + 4); ax.set_aspect("equal")
    ax.set_title(f"{c['name']}: two cradles, {s['holder_height_mm']} mm tall, {s['plastic_cm3']} cm3; {nx}x{r_hi - r_lo + 1} area, "
                 f"{len(cells)} squares used"); fig.tight_layout()
    fig.savefig(os.path.join(out, c["name"] + "_preview.png"), dpi=100); plt.close(fig)
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cradle"); ap.add_argument("--out", default="out"); a = ap.parse_args()
    print(json.dumps(build(json.load(open(a.cradle)), os.path.dirname(os.path.abspath(a.cradle)), a.out), indent=1))
