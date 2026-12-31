#!/usr/bin/env python3
"""Build a Gridfinity bin with tool-shaped pockets from traced outlines.

    python make_bin.py CONFIG.json --out DIR [--fit-test]

CONFIG.json:
{
  "name": "wrenches-metric",           # file name stem
  "label": "Metric wrenches",          # label text; omit for tool names, "" for none
  "tools": [
    {"trace": "trace.json", "id": 0, "name": "10 mm wrench",
     "depth": 6,                       # pocket depth (mm)
     "thickness": 6,                   # optional, for parallax; defaults to depth
     "shape": "flat",                  # "flat" (straight sides) or "round" (default)
     "notch": true, "rotate": 0}       # optional per-tool overrides
  ],
  "clearance": 1.0, "two_color": true, "label_text": true, "finger_notch": true,
  "units": null, "height_units": null, "max_units": null
}
"""
import argparse
import json
import math
import os
import sys
import numpy as np
from shapely.geometry import Point, LineString, Polygon, box
from shapely.ops import unary_union
from shapely import affinity

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (GRID, BIN_GAP, HEIGHT_UNIT, OUTER_R, BASE_H, FOOT_STEPS, INLAY_T,
                    rounded_rect, extrude, frustum, text_geom, correct_parallax, smooth_outline, local_radius, correct_parallax_variable, write_3mf,
                    write_stl, ensure_dir, safe_name, polys_of, geom_patch)
from manifold3d import Manifold

DEFAULTS = {"clearance": 1.0, "two_color": True, "label_text": True, "finger_notch": True,
            "wall": 2.5, "spacing": 3.0, "notch_radius": 10.0, "floor_min": 1.2,
            "label_strip": 12.0, "smooth": 4.0, "split": False, "diagonal": False, "bed_margin": 2.0, "min_gap": 2.0, "layout": "rows", "notch_position": None, "label_place": "auto", "edits": [], "only_pieces": None, "balance": True, "label_height": 6.0, "units": None, "height_units": None,
            "height_mm": None, "max_units": None}
BED_SINGLE, BED_DUAL = (256.0, 256.0), (235.5, 256.0)  # Bambu X2D; dual-nozzle width is narrower


def load_compartment(t, cfg):
    """A plain rectangular well inside a shadow bin, for loose items (blades, bits):
    {"name": ..., "box_mm": [length, width], "depth": mm, "notch": true}. No clearance is added."""
    L, Wd = t["box_mm"]
    pocket = rounded_rect(L, Wd, t.get("corner_r", 3.0))
    notch = None
    if t.get("notch", cfg["finger_notch"]):
        r = cfg["notch_radius"]
        notch = Point(0, Wd / 2 - r * 0.3).buffer(r, quad_segs=24)
    foot = unary_union([pocket] + ([notch] if notch is not None else []))
    return {"name": t.get("name", "compartment"), "depth": float(t["depth"]), "pocket": pocket,
            "notch": notch, "foot": foot, "parallax_trim_pct": 0.0, "size": [L, Wd]}


def load_tool(t, cfg, base_dir, notes):
    if "box_mm" in t:
        return load_compartment(t, cfg)
    path = t["trace"] if os.path.isabs(t["trace"]) else os.path.join(base_dir, t["trace"])
    tr = json.load(open(path))
    tool = next(x for x in tr["tools"] if x["id"] == t.get("id", 0))
    depth = float(t["depth"])
    thick = float(t.get("thickness", depth))
    pts = np.asarray(tool["outline_mm"], float)
    if t.get("shape", "round") == "flat":
        heights = np.full(len(pts), thick)          # straight sides: top edge at full thickness
    else:
        # round parts: the silhouette edge sits at the local radius (a thin shaft barely
        # needs correcting, a fat handle a lot), never above half the stated thickness
        heights = np.minimum(local_radius(pts), thick / 2)
    scale = None
    if t.get("true_length_mm"):
        # measured with calipers: scale the whole outline to match
        scale = float(t["true_length_mm"]) / float(tool["length_mm"])
        notes.append(f"{t.get('name', 'tool')}: scaled {scale:.3f} to the measured length.")
    elif t.get("edge_height"):
        # every silhouette edge at one known height (a tool symmetric about its mid-plane): the
        # photo enlarges it evenly, so a plain scale-down undoes it
        scale = 1 - float(t["edge_height"]) / float(tr["camera"]["height_mm"])
    if scale is None and tr["camera"].get("f35_source") == "assumed":
        heights = heights * 0.5  # camera height is uncertain: under-correct (looser) rather than risk too tight
        notes.append(f"{t.get('name', 'tool')}: lens unknown, parallax correction halved (fit may be a bit loose).")
    outline = Polygon(pts * scale) if scale else correct_parallax_variable(pts, tr["camera"], heights)
    sm = float(t.get("smooth", cfg["smooth"]))
    if sm > 0:  # after the parallax step, which can leave small kinks of its own
        outline = smooth_outline(np.asarray(outline.exterior.coords)[:-1], sigma=sm)
    removed = (tool["area_mm2"] - outline.area) / max(tool["area_mm2"], 1) * 100
    pocket = outline.buffer(cfg["clearance"], quad_segs=16).simplify(0.03)
    pocket = Polygon(pocket.exterior.coords)  # no islands inside a pocket
    if t.get("flip"):   # stored other side up from how it was photographed
        pocket = affinity.scale(pocket, -1, 1, origin=(0, 0))
    # orient: long axis along x, then any manual extra rotation
    mrr = pocket.minimum_rotated_rectangle
    xy = np.asarray(mrr.exterior.coords)[:4]
    e = [xy[1] - xy[0], xy[2] - xy[1]]
    long_e = max(e, key=np.linalg.norm)
    ang = -math.degrees(math.atan2(long_e[1], long_e[0])) + float(t.get("rotate", 0))
    c = pocket.centroid
    pocket = affinity.rotate(affinity.translate(pocket, -c.x, -c.y), ang, origin=(0, 0))
    if not t.get("rotate"):
        # The smallest box around a tool is skewed by lopsided handles, which leaves
        # screwdrivers a degree or few off straight. Straighten on the tool's centreline
        # instead: the line through the middle of every cross-section, tip to handle end.
        tilt, scatter = centreline_tilt(pocket)
        if abs(tilt) < 8 and scatter < 3.0:
            pocket = affinity.rotate(pocket, -tilt, origin=(0, 0))
    # point every tool the same way: heavier end (handle, head) to the right
    b = pocket.bounds
    mid = (b[0] + b[2]) / 2
    left = pocket.intersection(box(b[0] - 1, b[1] - 1, mid, b[3] + 1)).area
    if left > pocket.area - left and not t.get("rotate"):
        pocket = affinity.rotate(pocket, 180, origin=(0, 0))
    if t.get("mirror_head_mm"):
        # jaws are symmetric, but glare can add bumps to one side. Rebuild the first N mm of the
        # head (the solid end) from its cleaner half, mirrored about the jaw centreline.
        b = pocket.bounds
        L = float(t["mirror_head_mm"])
        ends = [box(b[0] - 1, b[1] - 1, b[0] + L, b[3] + 1), box(b[2] - L, b[1] - 1, b[2] + 1, b[3] + 1)]
        parts = [pocket.intersection(e) for e in ends]
        k = max(range(2), key=lambda i: parts[i].area / max(parts[i].convex_hull.area, 1e-9))
        head = parts[k]
        x0, x1 = (b[0], b[0] + L) if k == 0 else (b[2] - L, b[2])
        mids = []
        for x in np.linspace(x0 + 0.15 * L, x1 - 0.05 * L, 25):
            sl = head.intersection(box(x - 0.2, b[1] - 1, x + 0.2, b[3] + 1))
            if not sl.is_empty:
                mids.append((sl.bounds[1] + sl.bounds[3]) / 2)
        yc = float(np.median(mids))
        up = head.intersection(box(x0 - 1, yc, x1 + 1, b[3] + 1))
        dn = head.intersection(box(x0 - 1, b[1] - 1, x1 + 1, yc))
        keep = t.get("mirror_keep")      # "+y" / "-y" in the tool's own frame, else the smaller half
        half = (up if keep == "+y" else dn) if keep else min((up, dn), key=lambda g: g.area)
        sym = unary_union([half, affinity.scale(half, 1, -1, origin=(0, yc))]).buffer(0.05)
        rest = pocket.difference(ends[k])
        g = unary_union([rest, sym]).buffer(0.5, join_style=1).buffer(-0.5, join_style=1)
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda q: q.area)
        pocket = Polygon(g.exterior.coords)
    if t.get("fill_head_mm"):
        # shiny jaws and pivots trace ragged (bites, holes, pinched necks). Close the head
        # end: fill dents and gaps narrower than ~2 x fill_radius in its first N mm, but keep
        # its taper (a convex hull would turn long jaws into a wide triangle).
        b = pocket.bounds
        L = float(t["fill_head_mm"]); rr = float(t.get("fill_radius", 5))
        ends = [box(b[0] - 1, b[1] - 1, b[0] + L, b[3] + 1), box(b[2] - L, b[1] - 1, b[2] + 1, b[3] + 1)]
        parts = [pocket.intersection(e) for e in ends]
        # the head is the solid end; the handle end has the gap between the grips
        k = max(range(2), key=lambda i: parts[i].area / max(parts[i].convex_hull.area, 1e-9))
        closed = pocket.buffer(rr, join_style=1).buffer(-rr, join_style=1).intersection(ends[k])
        g = unary_union([pocket, closed])
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda q: q.area)
        pocket = Polygon(g.exterior.coords)
    if t.get("open_mm"):
        # knock off thin spurs (glare, stamped lettering) narrower than 2 x open_mm
        r = float(t["open_mm"])
        g = pocket.buffer(-r, join_style=1).buffer(r, join_style=1)
        cut = pocket.difference(g)
        parts = getattr(cut, "geoms", [cut])
        # only drop small bits; a big piece is a real narrow neck (a joint), keep it
        spurs = [q for q in parts if not q.is_empty and q.area < 4 * r * r * 3]
        for q in sorted(spurs, key=lambda q: q.area):
            g = pocket.difference(q.buffer(0.05)).buffer(0.5, join_style=1).buffer(-0.5, join_style=1)
            if g.geom_type == "MultiPolygon":
                big = max(g.geoms, key=lambda x: x.area)
                # crumbs left at the tip of a spur are fine to drop; a second real piece is not
                if g.area - big.area < q.area:
                    g = big
            if g.geom_type == "Polygon" and g.area > 0.97 * pocket.area:
                pocket = Polygon(g.exterior.coords).simplify(0.02)   # skip it if it cut the tool apart
        # clear the hairline slivers that cutting and closing can leave on the edge
        g = pocket.buffer(-0.3, join_style=1).buffer(0.3, join_style=1)
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda x: x.area)
        pocket = Polygon(g.exterior.coords).simplify(0.03)
    notch = None
    if t.get("notch", cfg["finger_notch"]):
        r = cfg["notch_radius"]
        minx, miny, maxx, maxy = pocket.bounds
        cx = pocket.centroid.x
        hit = pocket.intersection(LineString([(cx, miny - 1), (cx, maxy + 1)]))
        ytop = hit.bounds[3] if not hit.is_empty else maxy
        notch = Point(cx, ytop - r * 0.3).buffer(r, quad_segs=24)
        npos = t.get("notch_position") or cfg["notch_position"] or (
            "end" if cfg["layout"] == "nest" else "side")
        if npos == "end":
            # scoop at the handle end, so the sides stay clear for nesting neighbours
            hit = pocket.intersection(LineString([(maxx - 3, miny - 1), (maxx - 3, maxy + 1)]))
            ymid = (hit.bounds[1] + hit.bounds[3]) / 2 if not hit.is_empty else pocket.centroid.y
            notch = Point(maxx - r * 0.3, ymid).buffer(r, quad_segs=24)
            if notch.intersection(pocket).area < 0.25 * notch.area:
                # split ends (plier handles): the middle is empty, so scoop at the tip of the
                # handle that reaches farthest instead of floating between the two
                pts = np.asarray(pocket.exterior.coords)
                far = pts[pts[:, 0].argmax()]
                notch = Point(far[0] - r * 0.3, far[1]).buffer(r, quad_segs=24)
    foot = unary_union([pocket] + ([notch] if notch is not None else []))
    # raised floors under thinner ends: {"side": "-x", "length": mm, "depth": mm}, in the tool's own frame
    steps, b = [], pocket.bounds
    for st in t.get("steps", []):
        n = float(st["length"])
        win = {"-x": box(b[0] - 1, b[1] - 1, b[0] + n, b[3] + 1), "+x": box(b[2] - n, b[1] - 1, b[2] + 1, b[3] + 1),
               "-y": box(b[0] - 1, b[1] - 1, b[2] + 1, b[1] + n), "+y": box(b[0] - 1, b[3] - n, b[2] + 1, b[3] + 1)}[st["side"]]
        steps.append((win, float(st["depth"])))
    return {"name": t.get("name", f"tool {tool['id']}"), "depth": depth, "pocket": pocket, "steps": steps,
            "notch": notch, "foot": foot, "parallax_trim_pct": round(removed, 1),
            "size": [round(tool["length_mm"], 1), round(tool["width_mm"], 1)]}


def centreline_tilt(poly, step=1.0):
    """Angle (deg) of the line fitted through the midpoints of vertical slices of a roughly
    horizontal shape, and how far (mm, std) those midpoints stray from it."""
    b = poly.bounds
    mids = []
    for x in np.arange(b[0] + 3, b[2] - 3, step):
        seg = poly.intersection(LineString([(x, b[1] - 1), (x, b[3] + 1)]))
        if not seg.is_empty:
            mids.append((x, (seg.bounds[1] + seg.bounds[3]) / 2))
    if len(mids) < 10:
        return 0.0, 99.0
    m = np.array(mids)
    k, c = np.polyfit(m[:, 0], m[:, 1], 1)
    return math.degrees(math.atan(k)), float((m[:, 1] - (k * m[:, 0] + c)).std())


def shelf_pack(items, usable_w, spacing):
    """Rows left-to-right; returns (placements, total_w, total_h) or None if too wide."""
    order = sorted(range(len(items)), key=lambda i: -(items[i].bounds[3] - items[i].bounds[1]))
    rows, cur, x, rh = [], [], 0.0, 0.0
    for i in order:
        b = items[i].bounds
        w, h = b[2] - b[0], b[3] - b[1]
        if w > usable_w + 1e-6:
            return None
        if cur and x + spacing + w > usable_w:
            rows.append((cur, rh)); cur, x, rh = [], 0.0, 0.0
        cur.append((i, x if not cur else x + spacing, w, h))
        x = (x if len(cur) == 1 else x + spacing) + w
        rh = max(rh, h)
    if cur:
        rows.append((cur, rh))
    place, y = {}, 0.0
    total_w = 0.0
    for k, (row, rh) in enumerate(rows):
        if k:
            y += spacing
        for i, x0, w, h in row:
            place[i] = (x0, y + (rh - h) / 2)
            total_w = max(total_w, x0 + w)
        y += rh
    return place, total_w, y


def plan_layout(tools, cfg):
    inner = lambda n: n * GRID - BIN_GAP - 2 * cfg["wall"]
    label_h = cfg["label_strip"] if cfg["label_on"] else 0.0
    bed = BED_DUAL if cfg["two_color"] else BED_SINGLE
    max_u = cfg["max_units"] or [int((bed[0] + BIN_GAP) // GRID), int((bed[1] + BIN_GAP) // GRID)]
    if cfg["split"]:
        max_u = [12, max_u[1]]  # long along x; cut into printable pieces afterwards
    best = None
    for rot in (0, 90):
        items = [affinity.rotate(t["foot"], rot, origin=(0, 0)) for t in tools]
        for nx in range(1, max_u[0] + 1):
            if cfg["units"] and nx != cfg["units"][0]:
                continue
            res = shelf_pack(items, inner(nx), cfg["spacing"])
            if not res:
                continue
            place, tw, th = res
            ny = max(1, math.ceil((th + label_h + 2 * cfg["wall"] + BIN_GAP) / GRID - 1e-9))
            if cfg["units"]:
                if ny > cfg["units"][1]:
                    continue
                ny = cfg["units"][1]
            if ny > max_u[1]:
                continue
            score = (nx * ny, abs(nx - ny))
            if best is None or score < best[0]:
                best = (score, rot, nx, ny, place, tw, th, items)
    if best is None:
        longest = max(tools, key=lambda t: t["foot"].bounds[2] - t["foot"].bounds[0])
        L = longest["foot"].bounds[2] - longest["foot"].bounds[0]
        lim = max(max_u) * GRID - BIN_GAP - 2 * cfg["wall"]
        why = (f"'{longest['name']}' needs {L:.0f} mm but the longest pocket a {max(max_u)}-unit bin can hold "
               f"is {lim:.0f} mm" if L > lim else "together they need more area than one bin")
        hint = ("This tool is longer than the printer can make in one bin." if L > lim else
                "Split the tools into two bins" + (", or set two_color false for a 6-unit width." if cfg["two_color"] else "."))
        sys.exit(f"ERROR: doesn't fit in one bin within the bed limit ({max_u[0]}x{max_u[1]} units): {why}. {hint}")
    _, rot, nx, ny, place, tw, th, items = best
    W, H = nx * GRID - BIN_GAP, ny * GRID - BIN_GAP
    # centre the packed block in the area below the label strip
    x0 = -W / 2 + cfg["wall"] + (inner(nx) - tw) / 2
    area_h = H - 2 * cfg["wall"] - label_h
    y0 = -H / 2 + cfg["wall"] + (area_h - th) / 2
    placed = []
    for i, t in enumerate(tools):
        b = items[i].bounds
        dx, dy = x0 + place[i][0] - b[0], y0 + place[i][1] - b[1]
        mv = lambda g: None if g is None else affinity.translate(affinity.rotate(g, rot, origin=(0, 0)), dx, dy)
        placed.append({**t, "pocket": mv(t["pocket"]), "notch": mv(t["notch"]), "foot": mv(t["foot"]),
                       "steps": [(mv(g), d) for g, d in t.get("steps", [])]})
    return nx, ny, W, H, placed


def plan_nested(tools, cfg):
    """Alternate the tools end for end and slide each one up against the last, so a handle
    sits beside its neighbour's shaft. Much narrower than rows of bounding boxes for
    screwdrivers, files, punches and other tools with a fat end and a thin end."""
    inner = lambda n: n * GRID - BIN_GAP - 2 * cfg["wall"]
    label_h = cfg["label_strip"] if cfg["label_on"] else 0.0
    bed = BED_DUAL if cfg["two_color"] else BED_SINGLE
    cap = [int((bed[0] + BIN_GAP) // GRID), int((bed[1] + BIN_GAP) // GRID)]
    gap = cfg["spacing"]
    length = max(t["foot"].bounds[2] - t["foot"].bounds[0] for t in tools)
    n_len = max(1, math.ceil((length + 2 * cfg["wall"] + BIN_GAP) / GRID - 1e-9))
    if cfg["units"]:
        n_len = max(n_len, cfg["units"][0])
    L = inner(n_len)

    def stack(order, first_rot):
        placed_feet, moves = [], {}
        for i, ti in enumerate(order):
            rot = (first_rot + (180 if i % 2 else 0)) % 360
            f = affinity.rotate(tools[ti]["foot"], rot, origin=(0, 0))
            b = f.bounds
            # handle-right tools hug the right wall, flipped ones the left wall
            dx = (L / 2 - b[2]) if rot == 0 else (-L / 2 - b[0])
            g = affinity.translate(f, dx, 0)
            if not placed_feet:
                dy = -g.bounds[1]
            else:
                done = unary_union(placed_feet)
                hi = done.bounds[3] - g.bounds[1] + gap   # clearly clear of everything placed
                lo = done.bounds[1] - g.bounds[1]          # level with the first tool
                # largest move down that still keeps `gap` from every placed tool
                while hi - lo > 0.1:
                    mid = (hi + lo) / 2
                    if affinity.translate(g, 0, mid).distance(done) >= gap:
                        hi = mid
                    else:
                        lo = mid
                dy = hi
            placed_feet.append(affinity.translate(g, 0, dy))
            moves[ti] = (rot, dx, dy)
        bb = unary_union(placed_feet).bounds
        return bb[3] - bb[1], [moves[i] for i in range(len(tools))], bb

    import itertools
    orders = list(itertools.permutations(range(len(tools)))) if len(tools) <= 6 else [tuple(range(len(tools)))]
    best = min((stack(o, r) for o in orders for r in (0, 180)), key=lambda x: x[0])
    _, moves, allb = best
    across = allb[3] - allb[1]
    n_across = max(1, math.ceil((across + label_h + 2 * cfg["wall"] + BIN_GAP) / GRID - 1e-9))
    if label_h and cfg["label_place"] == "auto":
        n_free = max(1, math.ceil((across + 2 * cfg["wall"] + BIN_GAP) / GRID - 1e-9))
        if n_free < n_across:
            # the label strip would cost a whole unit: put the text in a free spot instead
            n_across, label_h = n_free, 0.0
            cfg["label_free"] = True
    if cfg["units"]:
        n_across = max(n_across, cfg["units"][1])
    # long axis along x if it fits the bed that way, otherwise along y
    along_x = n_len <= cap[0] and n_across <= cap[1]
    if cfg["split"]:
        along_x = True  # laid out along x and cut into pieces at grid lines afterwards
        if n_across > cap[1]:
            sys.exit(f"ERROR: nested layout is {n_across} units across, more than the bed allows.")
    elif not along_x and not (n_len <= cap[1] and n_across <= cap[0]):
        sys.exit(f"ERROR: nested layout needs {n_len}x{n_across} units, more than the bed allows.")
    W, H = n_len * GRID - BIN_GAP, n_across * GRID - BIN_GAP
    y0 = -H / 2 + cfg["wall"] + ((H - 2 * cfg["wall"] - label_h) - across) / 2 - allb[1]
    placed = []
    for t, (rot, dx, dy) in zip(tools, moves):
        def mv(g, rot=rot, dx=dx, dy=dy):
            if g is None:
                return None
            g = affinity.translate(affinity.rotate(g, rot, origin=(0, 0)), dx, dy + y0)
            return g if along_x else affinity.rotate(g, 90, origin=(0, 0))
        placed.append({**t, "pocket": mv(t["pocket"]), "notch": mv(t["notch"]), "foot": mv(t["foot"]),
                       "steps": [(mv(g), d) for g, d in t.get("steps", [])]})
    if along_x:
        return n_len, n_across, W, H, placed, 0
    return n_across, n_len, H, W, placed, 90


def free_label(text, W, H, placed, cfg, clear=2.0, region=None):
    """Biggest label text that fits in an empty part of the bin top (either direction).
    `region` limits the search, e.g. to one piece of a split bin so text never crosses a joint."""
    inner = rounded_rect(W - 2 * cfg["wall"], H - 2 * cfg["wall"], 1.0)
    if region is not None:
        inner = inner.intersection(region.buffer(-cfg["wall"]))
    busy = unary_union([t["foot"] for t in placed]).buffer(clear)
    for cap in np.arange(cfg["label_height"], 3.4, -0.5):
        for ang in ((90, 0) if H > W else (0, 90)):
            g = affinity.rotate(text_geom(text, cap, 0, 0), ang, origin=(0, 0))
            gb = g.bounds
            bw, bh = gb[2] - gb[0], gb[3] - gb[1]
            ib = inner.bounds
            best = None
            for x in np.arange(ib[0] + bw / 2, ib[2] - bw / 2, 1.5):
                for y in np.arange(ib[1] + bh / 2, ib[3] - bh / 2, 1.5):
                    r = box(x - bw / 2 - 1, y - bh / 2 - 1, x + bw / 2 + 1, y + bh / 2 + 1)
                    if inner.contains(r) and not r.intersects(busy):
                        # prefer spots far from the pockets (most room around the text)
                        d = r.distance(unary_union([t["foot"] for t in placed]))
                        if best is None or d > best[0]:
                            best = (d, x, y)
            if best:
                return affinity.translate(g, best[1] - (gb[0] + gb[2]) / 2, best[2] - (gb[1] + gb[3]) / 2)
    return None


def apply_edits(placed, edits):
    """Hand fixes after a test print, in the bin's layout coordinates (mm; x = long axis of the
    layout before any preview turn, origin at the bin centre). Ops, each with "tool": name:
      {"op": "add", "polygon": [[x, y], ...], "hull": false}  widen / reshape a pocket (also fills
                                                              a stray plastic tab inside it)
      {"op": "extend", "end": "-x" | "+x", "by": mm, "window": 12}  lengthen a tip
      {"op": "finger_hole", "at": [x, y], "r": 10}            scoop beside the pocket
    Returns the shapes touched, so callers can check they stay clear of seams."""
    from shapely.geometry import MultiPoint
    by_name = {t["name"]: t for t in placed}
    touched = []
    for e in edits:
        t = by_name[e["tool"]]
        if e["op"] == "add":
            g = Polygon(e["polygon"])
            if e.get("hull"):
                g = MultiPoint(e["polygon"]).convex_hull
            g = g.buffer(e.get("round", 0.0), quad_segs=12) if e.get("round") else g
            t["pocket"] = Polygon(unary_union([t["pocket"], g]).exterior.coords)
        elif e["op"] == "extend":
            b = t["pocket"].bounds
            w = e.get("window", 12.0)
            sign = -1 if e["end"] == "-x" else 1
            win = box(b[0] - 1, b[1] - 1, b[0] + w, b[3] + 1) if sign < 0 else box(b[2] - w, b[1] - 1, b[2] + 1, b[3] + 1)
            tip = t["pocket"].intersection(win)
            steps = np.linspace(0, e["by"], max(2, int(e["by"] / 0.25) + 1))
            g = unary_union([affinity.translate(tip, sign * d, 0) for d in steps])
            t["pocket"] = Polygon(unary_union([t["pocket"], g]).exterior.coords)
        elif e["op"] == "finger_hole":
            g = Point(*e["at"]).buffer(e.get("r", 10.0), quad_segs=24)
            t["notch"] = g if t["notch"] is None else unary_union([t["notch"], g])
        else:
            raise SystemExit(f"unknown edit op {e['op']}")
        touched.append(g)
        t["foot"] = unary_union([t["pocket"]] + ([t["notch"]] if t["notch"] is not None else []))
    return touched


def bin_body(nx, ny, top):
    parts = []
    for i in range(nx):
        for j in range(ny):
            cx, cy = (i - (nx - 1) / 2) * GRID, (j - (ny - 1) / 2) * GRID
            # the foot profile only ever widens, so each foot is one convex hull; the top ring
            # is inset 0.01 mm so it sits strictly inside the block above (no touching edges)
            pts = []
            for k, (z, w, r) in enumerate(FOOT_STEPS):
                w -= 0.02 if k == len(FOOT_STEPS) - 1 else 0.0
                ring = rounded_rect(w, w, r, cx, cy)
                pts += [(x, y, z) for x, y in ring.exterior.coords]
            parts.append(Manifold.hull_points(pts))
    W, H = nx * GRID - BIN_GAP, ny * GRID - BIN_GAP
    parts.append(extrude(rounded_rect(W, H, OUTER_R), BASE_H - 0.05, top))
    return Manifold.batch_boolean(parts, __import__("manifold3d").OpType.Add)


def preview(path, W, H, placed, label_geom, cfg, title, pieces=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6 * H / W + 0.6))
    for pc in (pieces or [{"outline": rounded_rect(W, H, OUTER_R)}]):
        ax.add_patch(geom_patch(pc["outline"], fc="#d9d9d9", ec="#555", lw=1))
    acc = "#e8692a" if cfg["two_color"] else "#9a9a9a"
    for t in placed:
        ax.add_patch(geom_patch(t["foot"], fc=acc, ec="#333", lw=0.6))
        for win, d in t.get("steps", []):
            g = t["pocket"].intersection(win)
            ax.add_patch(geom_patch(g, fc="#f2a37a", ec="#333", lw=0.6))
            c = g.representative_point()
            ax.text(c.x, c.y, f"{d:g} mm", ha="center", va="center", fontsize=6)
        b = t["pocket"].bounds
        ax.text((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, f"{t['name']}\n{t['depth']:g} mm deep",
                ha="center", va="center", fontsize=7, color="white" if cfg["two_color"] else "black")
    if label_geom is not None and not label_geom.is_empty:
        ax.add_patch(geom_patch(label_geom, fc=acc if cfg["two_color"] else "#444", ec="none"))
    ax.set_title(title, fontsize=9)
    ax.set_xlim(-W / 2 - 3, W / 2 + 3); ax.set_ylim(-H / 2 - 3, H / 2 + 3)
    ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plain_bin(raw, out):
    """An ordinary open Gridfinity bin (no tool pockets), for things that just get dropped in.
    {"name": ..., "plain": {"units": [x, y], "height_units": 4, "wall": 1.6, "floor": 1.2}}
    or give "fit_mm": [length, width] instead of "units" to size it around something."""
    pc = raw["plain"]
    wall, floor = pc.get("wall", 1.6), pc.get("floor", 1.2)
    if "units" in pc:
        nx, ny = pc["units"]
    else:
        L, Wd = pc["fit_mm"]
        nx = math.ceil((L + 2 * wall + 2 + BIN_GAP) / GRID - 1e-9)
        ny = math.ceil((Wd + 2 * wall + 2 + BIN_GAP) / GRID - 1e-9)
    top = pc.get("height_units", 4) * HEIGHT_UNIT
    W, H = nx * GRID - BIN_GAP, ny * GRID - BIN_GAP
    body = bin_body(nx, ny, top) - extrude(rounded_rect(W - 2 * wall, H - 2 * wall, OUTER_R - wall),
                                           BASE_H + floor, top + 1)
    stem = safe_name(raw.get("name") or "bin")
    write_3mf(os.path.join(out, stem + ".3mf"), [("bin", body)], stem)
    write_stl(os.path.join(out, stem + "_bin.stl"), body)
    summary = {"file": os.path.join(out, stem + ".3mf"), "units": [nx, ny], "outer_mm": [round(W, 1), round(H, 1)],
               "inside_mm": [round(W - 2 * wall, 1), round(H - 2 * wall, 1), round(top - BASE_H - floor, 1)],
               "height_mm": top, "volume_cm3": round(body.volume() / 1000, 1)}
    json.dump(summary, open(os.path.join(out, stem + "_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


def balance_layout(placed, W, H, cfg, label_rot):
    """Spread the tools out evenly: nudge each one (a few mm, a degree or two) so the smallest gap
    between any two pockets, or a pocket and a wall or the label strip, is as large as possible,
    then centre each tool in the room it has left. The planners pack tightly; this undoes the
    crowded look without changing the footprint."""
    from scipy.optimize import minimize
    region = rounded_rect(W - 2 * cfg["wall"], H - 2 * cfg["wall"], 1.0)
    if cfg.get("label_on") and not cfg.get("label_free"):
        s = cfg["label_strip"]
        strip = (box(-W / 2, -H / 2, -W / 2 + cfg["wall"] + s, H / 2) if label_rot == 90
                 else box(-W / 2, H / 2 - cfg["wall"] - s, W / 2, H / 2))
        region = region.difference(strip)
    edge = region.boundary
    feet = [t["foot"] for t in placed]
    cens = [f.centroid for f in feet]

    def moved(v):
        out = []
        for i, f in enumerate(feet):
            dx, dy, r = v[3 * i: 3 * i + 3]
            out.append(affinity.translate(affinity.rotate(f, r, origin=cens[i]), dx, dy))
        return out

    def gaps(v):
        fs = moved(v)
        pen, near = 0.0, []
        for i, f in enumerate(fs):
            out_a = f.difference(region).area
            if out_a > 0.05:      # the planners pack right up to the wall; a sliver is no overlap
                pen += out_a + 10
                d = [0.0]
            else:
                d = [0.0 if out_a > 1e-6 else f.distance(edge)]
            d += [f.distance(g) for j, g in enumerate(fs) if j != i]
            pen += sum(10 for j, g in enumerate(fs) if j != i and f.distance(g) < 2.0)
            near.append(min(d))
        rot = sum(max(0.0, abs(v[3 * i + 2]) - 2.0) for i in range(len(fs)))
        return pen + 50 * rot, near

    def cost(v):
        # every tool is pushed away from every wall and neighbour (inverse-square), so each one
        # settles in the middle of its free space; max-min alone stalls when several tools touch
        fs = moved(v)
        pen, rep = 0.0, 0.0
        for i, f in enumerate(fs):
            out_a = f.difference(region).area
            if out_a > 0.05:
                pen += 10 + out_a
            dw = 0.0 if out_a > 1e-6 else f.distance(edge)
            rep += 1.0 / (dw + 1.0) ** 2
            for g in fs[i + 1:]:
                d = f.distance(g)
                if d < 2.0:              # never let the nudging push pockets into each other
                    pen += 10 + f.intersection(g).area + (2.0 - d)
                rep += 2.0 / (d + 1.0) ** 2
        rot = sum(max(0.0, abs(v[3 * i + 2]) - 2.0) for i in range(len(fs)))
        return 100 * pen + 50 * rot + rep

    v0 = np.zeros(3 * len(feet))
    base = cost(v0)
    n = len(v0)
    sim = np.vstack([v0] + [v0 + np.eye(n)[k] * (1.0 if k % 3 == 2 else 4.0) for k in range(n)])
    res = minimize(cost, v0, method="Nelder-Mead",
                   options={"maxiter": 800 * len(feet), "xatol": 0.02, "fatol": 1e-5, "adaptive": True,
                            "initial_simplex": sim})
    v = res.x if res.fun < base and gaps(res.x)[0] <= gaps(v0)[0] + 1e-9 else v0
    out = []
    for i, t in enumerate(placed):
        dx, dy, r = v[3 * i: 3 * i + 3]
        mv = lambda g, i=i, dx=dx, dy=dy, r=r: None if g is None else affinity.translate(
            affinity.rotate(g, r, origin=cens[i]), dx, dy)
        out.append({**t, "pocket": mv(t["pocket"]), "notch": mv(t["notch"]), "foot": mv(t["foot"]),
                       "steps": [(mv(g), d) for g, d in t.get("steps", [])]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fit-test", action="store_true", help="also write thin fit-check rings per tool")
    a = ap.parse_args()
    raw = json.load(open(a.config))
    cfg = {**DEFAULTS, **{k: v for k, v in raw.items() if k != "tools"}}
    base_dir = os.path.dirname(os.path.abspath(a.config))
    ensure_dir(a.out)
    notes = []

    if raw.get("plain"):
        return plain_bin(raw, a.out)
    tools = [load_tool(t, cfg, base_dir, notes) for t in raw["tools"]]
    label = raw.get("label")
    if label is None:
        label = ", ".join(t["name"] for t in tools)
    cfg["label_on"] = bool(cfg["label_text"] and label)

    label_rot = 0
    if cfg["layout"] == "manual":
        # every tool placed by hand: "place": {"rot": deg, "dx": mm, "dy": mm}, applied to the
        # tool as loaded (long axis on x, heavy end right, notch on +y); bin size from "units"
        nx, ny = cfg["units"]
        W, H = nx * GRID - BIN_GAP, ny * GRID - BIN_GAP
        placed = []
        for t, rt in zip(tools, raw["tools"]):
            pl = rt.get("place", {})
            # "mirror": true lays the tool on its other face (its outline mirrored), applied first
            mv = lambda g, pl=pl: None if g is None else affinity.translate(
                affinity.rotate(affinity.scale(g, 1, -1 if pl.get("mirror") else 1, origin=(0, 0)),
                                pl.get("rot", 0), origin=(0, 0)), pl.get("dx", 0), pl.get("dy", 0))
            placed.append({**t, "pocket": mv(t["pocket"]), "notch": mv(t["notch"]), "foot": mv(t["foot"]),
                       "steps": [(mv(g), d) for g, d in t.get("steps", [])]})
        if cfg["label_on"]:
            cfg["label_free"] = True   # hand placement reserves no strip: put the text in a gap
        inner = rounded_rect(W - 2 * cfg["wall"] + 0.01, H - 2 * cfg["wall"] + 0.01, 1.0)
        for t in placed:
            if not inner.contains(t["foot"]):
                sys.exit(f"ERROR: {t['name']} sticks out of the {nx}x{ny} bin's walls.")
        for i in range(len(placed)):
            for j in range(i + 1, len(placed)):
                d = placed[i]["foot"].distance(placed[j]["foot"])
                if d < cfg["min_gap"]:
                    sys.exit(f"ERROR: {placed[i]['name']} and {placed[j]['name']} are only {d:.1f} mm apart.")
    elif cfg["layout"] == "nest":
        nx, ny, W, H, placed, label_rot = plan_nested(tools, cfg)
    else:
        nx, ny, W, H, placed = plan_layout(tools, cfg)
    edited = apply_edits(placed, cfg["edits"])
    if cfg.get("balance") and not cfg["only_pieces"]:
        placed = balance_layout(placed, W, H, cfg, label_rot)
    floor_extra = INLAY_T if cfg["two_color"] else 0.0
    need_top = BASE_H + cfg["floor_min"] + floor_extra + max(t["depth"] for t in placed)
    if cfg["height_mm"]:
        top = float(cfg["height_mm"])
    elif cfg["height_units"]:
        top = cfg["height_units"] * HEIGHT_UNIT
    else:
        top = math.ceil(need_top / HEIGHT_UNIT - 1e-9) * HEIGHT_UNIT
    if top < need_top - 1e-6:
        sys.exit(f"ERROR: bin height {top} mm is too short for the deepest pocket (needs {need_top:.1f} mm).")

    # ---- what gets cut out of the bin and what becomes the 2nd colour (whole-bin coordinates)
    cuts, accents = [], []
    for t in placed:
        cut = unary_union([t["pocket"]] + ([t["notch"]] if t["notch"] is not None else []))
        # shallowest level first: it is cut over the whole pocket, then each deeper level over what
        # is left, inset 0.02 mm so no two cuts share a wall (shared walls leave hairline mesh flaws)
        rest = cut
        steps = sorted(((w, d) for w, d in t.get("steps", [])), key=lambda q: q[1])
        for win, d in steps + [(None, t["depth"])]:
            z = top - d
            cuts.append(extrude(rest, z, top + 1))
            if cfg["two_color"]:
                cuts.append(extrude(rest, z - INLAY_T, z + 0.01))
                floor = rest if win is None else rest.intersection(win)
                accents.append(extrude(floor, z - INLAY_T, z))
            if win is not None:
                rest = rest.difference(win).buffer(-0.02, join_style=2)
                if rest.geom_type == "MultiPolygon":
                    rest = max(rest.geoms, key=lambda g: g.area)

    # ---- pieces: one bin, or a long bin cut at grid lines into printable pieces
    bed = BED_DUAL if cfg["two_color"] else BED_SINGLE
    cap = int((bed[0] + BIN_GAP) // GRID)
    k = math.ceil(nx / cap) if cfg["split"] and not cfg["diagonal"] else 1
    sizes = [nx // k + (1 if i < nx % k else 0) for i in range(k)]
    pieces, c0 = [], 0
    for n in sizes:
        cx = ((c0 + (n - 1) / 2) - (nx - 1) / 2) * GRID
        pieces.append({"n": n, "cx": cx, "outline": rounded_rect(n * GRID - BIN_GAP, H, OUTER_R, cx, 0)})
        c0 += n

    trim = None
    if cfg["diagonal"]:
        # print a long bin in one piece, turned 45 deg on the bed: trim the four outer corners
        # just enough that the turned bin fits the (dual-nozzle) print area with a small margin
        lim = min(bed) - 2 * cfg["bed_margin"]
        for leg in np.arange(0, 41, 0.5):
            trim = box(-W / 2, -H / 2, W / 2, H / 2)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    x, y = sx * W / 2, sy * H / 2
                    trim = trim.difference(Polygon([(x + sx, y + sy), (x - sx * (leg + 1), y + sy),
                                                    (x + sx, y - sy * (leg + 1))]))
            trim = trim.intersection(pieces[0]["outline"])
            tb = affinity.rotate(trim, 45, origin=(0, 0)).bounds
            if max(tb[2] - tb[0], tb[3] - tb[1]) <= lim:
                break
        else:
            sys.exit("ERROR: too long to print diagonally, even with trimmed corners; use split.")
        gap = min(trim.exterior.distance(t["foot"]) for t in placed)
        if gap < cfg["wall"] - 0.3 or not all(trim.contains(t["foot"]) for t in placed):
            sys.exit(f"ERROR: trimming the corners {leg:g} mm for a diagonal print leaves a {gap:.1f} mm wall; use split.")
        pieces[0]["outline"] = trim
        notes.append(f"Turned 45 deg on the bed, corners trimmed {leg:g} mm: needs {max(tb[2] - tb[0], tb[3] - tb[1]):.1f} mm "
                     f"square; thinnest wall {gap:.1f} mm.")

    label_geom = None
    if cfg["label_on"]:
        p0 = max(pieces, key=lambda p: p["n"])  # the label goes on the biggest piece
        if cfg.get("label_free"):
            label_geom = free_label(label, W, H, placed, cfg,
                                    region=p0["outline"] if len(pieces) > 1 else None)
            if label_geom is None:
                notes.append("No free spot big enough for the label text; left it off.")
                label_geom = Polygon()
        elif label_rot == 90:
            # nested layout turned to run front-to-back: the strip it reserved is now on the
            # left side (-x), so the text runs along that edge
            strip_c = -W / 2 + cfg["wall"] + cfg["label_strip"] / 2
            label_geom = affinity.rotate(text_geom(label, cfg["label_height"], 0, 0,
                                                   max_width=H - 2 * cfg["wall"] - 6), 90, origin=(0, 0))
            label_geom = affinity.translate(label_geom, strip_c, 0)
        else:
            strip_cy = H / 2 - cfg["wall"] - cfg["label_strip"] / 2
            label_geom = text_geom(label, cfg["label_height"], p0["cx"], strip_cy,
                                   max_width=p0["n"] * GRID - BIN_GAP - 2 * cfg["wall"] - 6)
        depth = INLAY_T if cfg["two_color"] else 0.8
        if not label_geom.is_empty:
            cuts.append(extrude(label_geom, top - depth, top + 1))
            if cfg["two_color"]:
                accents.append(extrude(label_geom, top - INLAY_T, top))

    OpAdd = __import__("manifold3d").OpType.Add
    cut_all = Manifold.batch_boolean(cuts, OpAdd)
    acc_all = Manifold.batch_boolean(accents, OpAdd) if accents else None
    stem = safe_name(raw.get("name") or label or "bin")
    files, total_vol = [], 0.0
    if cfg["only_pieces"] and edited:
        # edits must stay clear of the pieces that are NOT being reprinted
        for i, p in enumerate(pieces):
            if (i + 1) not in cfg["only_pieces"]:
                near = [g for g in edited if g.distance(p["outline"]) < 1.0]
                if near:
                    sys.exit(f"ERROR: an edit reaches piece {i + 1}, which is not being reprinted.")
    for i, p in enumerate(pieces):
        if cfg["only_pieces"] and (i + 1) not in cfg["only_pieces"]:
            continue
        body = bin_body(p["n"], ny, top).translate((p["cx"], 0, 0)) - cut_all
        if trim is not None:
            body = body ^ extrude(trim, -1, top + 1)
        parts = [("bin", body)]
        if acc_all is not None:
            acc = acc_all ^ extrude(p["outline"], -1, top + 1)
            if not acc.is_empty():
                parts.append(("accent", acc))
        name = stem if k == 1 else f"{stem}_part{i + 1}of{k}"
        out3mf = os.path.join(a.out, name + ".3mf")
        # each piece is centred on the origin in its own file
        parts = [(pn, m.translate((-p["cx"], 0, 0))) for pn, m in parts]
        if trim is not None:
            parts = [(pn, m.rotate((0, 0, 45))) for pn, m in parts]   # already turned for the bed
        write_3mf(out3mf, parts, name)
        write_stl(os.path.join(a.out, name + "_bin.stl"), parts[0][1])
        if len(parts) > 1:
            write_stl(os.path.join(a.out, name + "_accent.stl"), parts[1][1])
        files.append({"file": out3mf, "units": [p["n"], ny]})
        total_vol += body.volume()
    out3mf = files[0]["file"]

    if a.fit_test:
        for t in placed:
            ring = t["pocket"].buffer(4.0).difference(t["pocket"])
            rb = ring.bounds
            if max(rb[2] - rb[0], rb[3] - rb[1]) > max(bed) - 5 and min(rb[2] - rb[0], rb[3] - rb[1]) > min(bed) - 5:
                notes.append(f"{t['name']}: fit-test ring is too big for the bed, skipped.")
                continue
            if max(rb[2] - rb[0], rb[3] - rb[1]) > max(bed) - 5:
                notes.append(f"{t['name']}: fit-test ring is longer than the bed, skipped (check the fit on the bin itself).")
                continue
            write_stl(os.path.join(a.out, f"fit_test_{safe_name(t['name'])}.stl"), extrude(ring, 0, 1.6))

    title = f"{label or stem}  |  {nx}x{ny} units, {top:g} mm tall ({top / HEIGHT_UNIT:g}u)"
    if k > 1:
        title += "  |  printed as " + " + ".join(f"{p['n']}x{ny}" for p in pieces)
    pv_placed, pv_label, pv_pieces, pW, pH = placed, label_geom, (pieces if k > 1 else None), W, H
    if cfg.get("orient") == "vertical" and W > H:
        r90 = lambda g: None if g is None else affinity.rotate(g, -90, origin=(0, 0))
        pv_placed = [{**t, "pocket": r90(t["pocket"]), "notch": r90(t["notch"]), "foot": r90(t["foot"]),
                      "steps": [(r90(g), d) for g, d in t.get("steps", [])]}
                     for t in placed]
        pv_label = r90(label_geom) if label_geom is not None else None
        pv_pieces = [{**pc, "outline": r90(pc["outline"])} for pc in pv_pieces] if pv_pieces else None
        pW, pH = H, W
        title = title.replace(f"{nx}x{ny} units", f"{ny}x{nx} units").replace(
            " + ".join(f"{p['n']}x{ny}" for p in pieces), " + ".join(f"{ny}x{p['n']}" for p in pieces))
    preview(os.path.join(a.out, stem + "_preview.png"), pW, pH, pv_placed, pv_label, cfg, title,
            pv_pieces or ([{"outline": trim if (pW, pH) == (W, H) else affinity.rotate(trim, -90, origin=(0, 0))}]
                          if trim is not None else None))
    summary = {"file": out3mf, "pieces": files, "units": [nx, ny], "outer_mm": [round(W, 1), round(H, 1)],
               "height_mm": top, "height_units": round(top / HEIGHT_UNIT, 2),
               "two_color": cfg["two_color"], "parts": [p[0] for p in parts],
               "volume_cm3": round(total_vol / 1000, 1),
               "tools": [{"name": t["name"], "depth": t["depth"], "traced_size_mm": t["size"],
                          "parallax_trim_pct": t["parallax_trim_pct"]} for t in placed],
               "notes": notes}
    json.dump(summary, open(os.path.join(a.out, stem + "_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
