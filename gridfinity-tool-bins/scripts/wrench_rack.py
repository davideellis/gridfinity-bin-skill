#!/usr/bin/env python3
"""Gridfinity wrench rack: combination wrenches stand on edge, leaning back at an angle,
one behind the other, each with its size printed in the second colour at the end of the bin.

Cross-section (across the wrenches, Y runs front to back):

    each wrench leans back at `theta` from horizontal, its lower back corner sitting in a small
    sawtooth notch on the floor. Each wrench rests on the one behind it and the last one rests on
    a back wall sloped at the same angle, so the stack is stable and packed as tight as the
    wrench thicknesses allow: spacing = (thickness + clearance) / sin(theta).

The angle is the steepest (capped at `max_angle`) that keeps the top of the widest wrench under
`max_top_mm` above the baseplate (the drawer clearance), so a low drawer gives a flatter stack.

Usage: wrench_rack.py rack.json --out DIR
rack.json:
  {"name": "wrenches-small", "max_top_mm": 30,
   "wrenches": [{"size": "10", "length": 142}, {"size": "10", "length": 140.5, "width": 21}, ...]}
Per wrench: size (label text, also used to estimate width/thickness when not given), length,
optional width (widest point, the open end) and thickness. Wrenches are placed front to back in
the order given; put the small ones first so the tops step up toward the back.
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
from shapely.geometry import Polygon, box
from shapely import affinity

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GRID, BIN_GAP, HEIGHT_UNIT, OUTER_R, BASE_H, INLAY_T, rounded_rect, extrude, \
    text_geom, write_3mf, write_stl, safe_name, ensure_dir, geom_patch
from manifold3d import Manifold, OpType

DEFAULTS = {
    "clearance": 1.2,        # added to each wrench's thickness, and at each end of the slots
    "max_top_mm": 30.0,      # drawer clearance above the top of the baseplate
    "top_margin": 2.0,       # keep wrench tops this far under the drawer above
    "max_angle": 65.0,       # steeper than this and wrenches are awkward to lift out
    "min_angle": 12.0,
    "min_pitch": 7.5,        # room for a readable size label per wrench
    "fins_from_deg": 48.0,   # at this lean and steeper (dividers print fine), each wrench gets its own slot
    "fin": 1.4,              # slot divider thickness
    "fin_capture": 0.5,      # dividers rise to this share of the wrench in front's height
    "grip": False,           # flexible tongues with a ridge in the dividers press each wrench
    "grip_interference": 0.3,  # how far the ridge reaches past the wrench face (estimated thickness)
    "tongue_w": 12.0,
    "overhang_mm": 0.0,
    "angle": None,           # force one lean angle (deg), e.g. to match every rack in a drawer
    "end_grips": False,      # print only a holder under each end of the wrenches (saves plastic)
    "end_grip_units": 1,
    "keeper": True,
    "stagger": False,        # end holders: far holders step out row by row under each row's wrench ends          # on end holders: a front wall with a lip that leans over the front wrench      # let the longest wrenches stick out of the open -x end this far
    "height_units": 3,       # bin body height (wrenches stand up out of it)
    "wall": 2.5,
    "end_wall": 1.6,         # walls at the ends of the slots (thinner: long wrenches)
    "label_strip": 11.0,     # strip at one end for the size numbers
    "label_height": 4.6,     # cap height of the size numbers
    "floor": 1.2,
    "two_color": True,
    "max_units_x": 5,        # two-colour width on the X2D
    "max_units_y": 6,
    "baseplate_top": 4.4,    # bin z of the baseplate's top surface (feet sit in its sockets)
}


def size_num(s):
    m = re.search(r"\d+(\.\d+)?", str(s))
    return float(m.group(0)) if m else 10.0


def est_width(s):   # open-end width of a metric combination wrench
    return 2.05 * s + 1.0


def est_thick(s):   # box-end thickness
    return 3.0 + 0.37 * s


def prepare(wrenches):
    out = []
    for w in wrenches:
        s = size_num(w["size"])
        out.append({**w, "W": max(float(w.get("width") or 0), est_width(s)),
                    "t": float(w.get("thickness") or est_thick(s)), "L": float(w["length"])})
    return out


def plan(wrenches, cfg):
    """Angle, positions and the inside size of the rack (mm), before rounding to grid units."""
    ws = prepare(wrenches)
    c = cfg["clearance"]
    z_b = BASE_H + cfg["floor"]
    z_top = cfg["height_units"] * HEIGHT_UNIT
    z_max = cfg["baseplate_top"] + cfg["max_top_mm"] - cfg["top_margin"]

    def fits(th):
        r = math.radians(th)
        return all(z_b + w["W"] * math.sin(r) + w["t"] * math.cos(r) <= z_max for w in ws)

    th = cfg["max_angle"]
    if cfg.get("angle"):
        th = float(cfg["angle"])
        if not fits(th):
            raise SystemExit(f"ERROR: at {th} deg the widest wrench stands taller than the drawer allows")
    while th > cfg["min_angle"] and not fits(th):
        th -= 0.5
    if not fits(th):
        raise SystemExit(f"ERROR: even at {cfg['min_angle']} deg the wrenches stand taller than "
                         f"{cfg['max_top_mm']} mm; split off the widest ones")
    r = math.radians(th)
    sn, cs = math.sin(r), math.cos(r)
    # y of each wrench's lower back corner, measured from the inside front wall
    ys, y = [], (ws[0]["t"] + c) * sn + 0.5
    for i, w in enumerate(ws):
        if i:
            fin = cfg["fin"] if th >= cfg["fins_from_deg"] else 0.0
            y += max((w["t"] + c + fin) / sn, cfg["min_pitch"])
        ys.append(y)
    run = (z_top - z_b) / math.tan(r)            # back wall: from the floor to the top
    back = ys[-1] + max(run, ws[-1]["W"] * cs) + 0.5
    length = max(w["L"] for w in ws) + 2 * c
    return {"theta": th, "ws": ws, "ys": ys, "depth_y": back, "length_x": length,
            "z_b": z_b, "z_top": z_top, "z_max": z_max}


def slotted_profile(ws, ys, th, c, z_b, z_top, H, y_in1, cfg):
    """Cross-section of the cavity when every wrench has its own slanted slot.

    A slot is the band one wrench (plus clearance) occupies, from its bottom edge up through the
    top. Between slots stand thin dividers at the same lean; they hold each wrench from tipping
    either way (drawer slams), and they only rise to about half the height of the wrench in front
    of them, so every wrench still sticks up well clear to grab. The block behind the last slot
    stays full height as the back wall."""
    sn, cs = math.sin(th), math.cos(th)
    u, m = np.array([cs, sn]), np.array([-sn, cs])
    top = z_top + 1
    def up(pt):                          # carry a point up the lean to above the top
        return pt + u * ((top - pt[1]) / sn)
    slabs, opens = [], []
    for i, (w, yb) in enumerate(zip(ws, ys)):
        B = np.array([yb, z_b]); F = B + (w["t"] + c) * m
        slabs.append(Polygon([tuple(B), tuple(up(B)), tuple(up(F)), tuple(F)]))
        h = min(z_top, z_b + cfg["fin_capture"] * (w["W"] * sn + w["t"] * cs))
        h = max(h, z_b + 4.0)
        if i + 1 < len(ws):
            # divider between this slot and the next: cut down to h above that height
            Bn = np.array([ys[i + 1], z_b]); Fn = Bn + (ws[i + 1]["t"] + c) * m
            fin = Polygon([tuple(B), tuple(up(B)), tuple(up(Fn)), tuple(Fn)])
            opens.append(fin.intersection(box(-H, h, H, top)))
        if i == 0:
            # the block in front of the first slot is cut down to the same height
            opens.append(box(-H / 2 - 1, h, F[0] + 0.01, top).union(
                Polygon([tuple(F), tuple(up(F)), (-H / 2 - 1, top), (-H / 2 - 1, h)]).intersection(
                    box(-H, h, H, top))))
    from shapely.ops import unary_union
    cav = unary_union(slabs + opens).buffer(0.01).buffer(-0.01)
    cav = cav.intersection(box(-H / 2 - 1, 0, y_in1, top))
    if cav.geom_type != "Polygon":
        cav = max(cav.geoms, key=lambda g: g.area)
    return cav


def grip_parts(ws, ys, th, c, z_b, z_top, x_end, cfg):
    """Spring tongues in the dividers. Two slits cut a tongue out of a divider; a small ridge on its
    back face reaches into the slot behind and presses that wrench against its own back divider,
    so it can't rattle. Wrenches sit against the +x end (the label strip), so tongues are placed
    at 30 % and 70 % of each wrench's length measured from there."""
    sn, cs = math.sin(th), math.cos(th)
    u, m, n = np.array([cs, sn]), np.array([-sn, cs]), np.array([sn, -cs])
    top = z_top + 1
    def up(pt): return pt + u * ((top - pt[1]) / sn)
    adds, cuts, count, spots = [], [], 0, []
    perm = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    for i in range(len(ws) - 1):
        w, wn = ws[i], ws[i + 1]
        B = np.array([ys[i], z_b]); Fn = np.array([ys[i + 1], z_b]) + (wn["t"] + c) * m
        h = min(z_top, z_b + cfg["fin_capture"] * (w["W"] * sn + w["t"] * cs))
        h = max(h, z_b + 4.0)
        if h - z_b < 7.0:
            continue                              # too short to flex; small wrenches barely rattle
        fin = Polygon([tuple(B), tuple(up(B)), tuple(up(Fn)), tuple(Fn)]).intersection(box(-999, 0, 999, h))
        zs = max(z_b + 2.0, Fn[1] + 0.8)          # tongue stays joined to the divider below this
        if h - zs < 5.0:
            continue
        slit = fin.buffer(0.37, join_style=2).intersection(box(-999, zs, 999, top))
        # ridge on the fin's back face (the line through Fn along u), near the top of the fin
        s_top = (h - 1.5 - Fn[1]) / sn
        P = Fn + u * s_top
        prot = c + cfg["grip_interference"]
        # base sunk into the fin, corners just off its face so the union has no coplanar edges
        ridge = Polygon([tuple(P - u * 4.0 - n * 0.6), tuple(P - u * 4.0 + n * 0.15), tuple(P + n * prot),
                         tuple(P + u * 1.0 + n * 0.15), tuple(P + u * 1.0 - n * 0.6)])
        for frac in (0.3, 0.7):
            xc = x_end - c - frac * wn["L"]
            tw = cfg["tongue_w"]
            for xa in (xc - tw / 2 - 0.6, xc + tw / 2):
                cuts.append(extrude(slit, xa, xa + 0.6).transform(perm))
            adds.append(extrude(ridge, xc - tw / 2 + 1.0, xc + tw / 2 - 1.0).transform(perm))
            count += 1
            spots.append((xc, float(P[0])))
    if not adds:
        return None, None, []
    return (Manifold.batch_boolean(adds, OpType.Add), Manifold.batch_boolean(cuts, OpType.Add), spots)


def units_for(p, cfg):
    ov = min(cfg["overhang_mm"], 0.35 * max(w["L"] for w in p["ws"]))   # keep the balance point inside
    ends = 2 * cfg["end_wall"] if not ov else cfg["end_wall"]
    nx = math.ceil((p["length_x"] - ov + cfg["label_strip"] + ends + BIN_GAP) / GRID - 1e-9)
    ny = math.ceil((p["depth_y"] + 2 * cfg["wall"] + BIN_GAP) / GRID - 1e-9)
    return nx, ny


def build(raw, out):
    cfg = {**DEFAULTS, **{k: v for k, v in raw.items() if k in DEFAULTS}}
    p = plan(raw["wrenches"], cfg)
    nx, ny = units_for(p, cfg)
    if raw.get("units"):
        nx, ny = max(nx, raw["units"][0]), max(ny, raw["units"][1])
    W, H = nx * GRID - BIN_GAP, ny * GRID - BIN_GAP
    th = math.radians(p["theta"])
    sn, cs = math.sin(th), math.cos(th)
    z_b, z_top = p["z_b"], p["z_top"]
    c = cfg["clearance"]

    # inside of the rack; spare room is shared out front and back so the stack sits centred
    y_in0, y_in1 = -H / 2 + cfg["wall"], H / 2 - cfg["wall"]
    spare = (y_in1 - y_in0) - p["depth_y"]
    y0 = y_in0 + max(0.0, spare) / 2
    x_in0, x_in1 = -W / 2 + cfg["end_wall"], W / 2 - cfg["end_wall"]
    x_lab0 = x_in1 - cfg["label_strip"]          # label strip at +x
    x_s0 = x_in0                                  # slots run from the -x end wall ...
    x_s1 = x_lab0                                 # ... to the label strip
    overhang = 0.0
    if cfg["overhang_mm"]:
        x_s0 = -W / 2 - 1                         # open end: no wall, wrenches stick out
        overhang = max(0.0, p["length_x"] - (x_s1 + W / 2))
        if overhang > 0.35 * max(w["L"] for w in p["ws"]) + 1e-6:
            raise SystemExit("ERROR: too much overhang, the wrenches would tip out")
    elif x_s1 - x_s0 < p["length_x"] - 1e-6:
        raise SystemExit("ERROR: rack too short for the longest wrench")

    # floor profile in (y, z): front ledge, a notch under each wrench, then the back wall
    ws, ys = p["ws"], [y0 + v for v in p["ys"]]
    prof = []
    t0 = ws[0]["t"] + c
    ledge = (ys[0] - t0 * sn, z_b + t0 * cs)
    # the front wall is cut down to the ledge so the small front wrenches are easy to pinch
    prof.append((-H / 2 - 1, ledge[1]))
    prof.append(ledge)
    for i, yb in enumerate(ys):
        prof.append((yb, z_b))
        if i + 1 < len(ys):
            pitch = ys[i + 1] - yb
            s = pitch * cs                        # tooth apex, where this wrench's back face
            prof.append((yb + s * cs, z_b + s * sn))  # meets the next one's bottom edge
    yb = ys[-1]
    y_wall = yb + (z_top - z_b) / math.tan(th)
    prof.append((min(y_wall, y_in1), z_b + (min(y_wall, y_in1) - yb) * math.tan(th)))
    if y_wall > y_in1:                            # wall reaches the back before the top
        prof.append((y_in1, z_top + 1))
    else:
        prof.append((y_wall, z_top + 1))
    prof.append((-H / 2 - 1, z_top + 1))
    cav_yz = Polygon(prof).buffer(0)
    if p["theta"] >= cfg["fins_from_deg"]:
        cav_yz = slotted_profile(ws, ys, th, c, z_b, z_top, H, y_in1, cfg)
        prof = list(cav_yz.exterior.coords)

    # extrude the (y, z) profile along x: draw it in the x-y plane as (y, z), extrude along z
    # over the slot length, then permute axes (y, z, x) -> (x, y, z)
    cav = extrude(cav_yz, x_s0, x_s1)
    cav = cav.transform(np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float))

    body = __import__("make_bin").bin_body(nx, ny, z_top)
    # labels: each size where that wrench comes up through the top surface
    labels = []
    # each number sits beside the middle of its wrench as seen from above, all with the same
    # offset so the numbers keep the wrench spacing and never run into each other
    d = float(np.median([(w["W"] * cs - w["t"] * sn) / 2 for w in ws]))
    for w, yb in zip(ws, ys):
        yc = min(max(yb + d, -H / 2 + 3), y_in1 - 3)
        g = text_geom(str(w["size"]), cfg["label_height"], (x_lab0 + x_in1) / 2, yc,
                      max_width=cfg["label_strip"] - 1.5)
        labels.append(g)
    from shapely.ops import unary_union
    lab = unary_union(labels)
    cuts = [cav]
    accents = []
    if not lab.is_empty:
        cuts.append(extrude(lab, z_top - INLAY_T, z_top + 1))
        if cfg["two_color"]:
            accents.append(extrude(lab, z_top - INLAY_T, z_top))
    cut_all = Manifold.batch_boolean(cuts, OpType.Add)
    acc_all = Manifold.batch_boolean(accents, OpType.Add) if accents else None
    name = raw.get("name") or "wrench-rack"
    stem = safe_name(name)
    ensure_dir(out)
    mb = __import__("make_bin")
    rotate = nx > cfg["max_units_x"] and ny <= cfg["max_units_x"] and nx <= cfg["max_units_y"]
    gap_note = None
    if cfg["end_grips"]:
        # two short holders: one under the aligned (+x, label) end, one as far out as still sits
        # fully under the shortest wrench. The wrenches bridge the empty squares between them.
        rotate = False
        ng = int(cfg["end_grip_units"])
        L_min = min(w["L"] for w in ws)
        x_far_limit = x_s1 - c - L_min + 8.0            # far holder must start inside the shortest
        j = next(j for j in range(nx) if -W / 2 + j * GRID >= x_far_limit)
        if j + ng > nx - ng:
            spans = [(0, nx)]
        else:
            spans = [(j, ng), (nx - ng, ng)]
            gap_note = (nx - ng) - (j + ng)
        L_max = max(w["L"] for w in ws)
        far_edge = -W / 2 + j * GRID
        if len(spans) > 1 and (x_s1 - c) - L_max / 2 < far_edge + 10:
            spans, gap_note = [(0, nx)], None     # too short to bridge safely: one whole rack
        if cfg["stagger"]:
            # like a wrench rail: the far holders follow the wrench ends row by row (grid rows across
            # the stack), so each row's holder sits under its own shortest wrench, and the corner past
            # the short wrenches stays free for other bins
            spans = [(nx - ng, ng, 0, ny)]
            rows = {}
            for w, yb in zip(ws, ys):
                r = min(ny - 1, max(0, int((yb + H / 2) // GRID)))
                rows.setdefault(r, []).append(w)
            far = {}
            for r, rw in rows.items():
                lmin, lmax = min(w["L"] for w in rw), max(w["L"] for w in rw)
                # farthest-out holder that still has 15 mm under the shortest wrench's far end
                lim = x_s1 - c - lmin + 15.0
                k = next((k for k in range(nx) if -W / 2 + (k + 1) * GRID - BIN_GAP - cfg["wall"] >= lim), None)
                if k is None or k > nx - ng - 1:
                    raise SystemExit("ERROR: some wrenches are too short to reach a far holder")
                if (x_s1 - c) - lmax / 2 < max(-W / 2 + k * GRID, x_s1 - c - lmax) + 10:
                    raise SystemExit(f"ERROR: row {r}: the longest wrench would tip off its far holder")
                far[r] = k
            r = 0
            for r0 in sorted(far):
                pass
            run = []
            for r_ in range(ny):
                k = far.get(r_)
                if run and (k is None or k != run[0][1] or r_ != run[-1][0] + 1):
                    spans.append((run[0][1], 1, run[0][0], len(run))); run = []
                if k is not None:
                    run.append((r_, k))
            if run:
                spans.append((run[0][1], 1, run[0][0], len(run)))
            covered = set()
            for w, yb in zip(ws, ys):
                y_lo, y_hi = yb - w["t"] * sn, yb + w["W"] * cs
                x_lo = x_s1 - c - w["L"]
                for cc in range(nx):
                    for rr in range(ny):
                        cx0, cy0 = -W / 2 + cc * GRID, -H / 2 + rr * GRID
                        if cx0 + GRID > x_lo and cy0 < y_hi and cy0 + GRID > y_lo:
                            covered.add((cc, rr))
            gap_note = nx * ny - len(covered)       # squares nothing covers: free for other bins
    elif nx <= cfg["max_units_x"] or rotate:
        spans = [(0, nx)]
    else:
        # too long for the bed: cut into pieces at grid lines (the slots run straight through)
        k = math.ceil(nx / cfg["max_units_x"])
        sizes = [nx // k + (1 if i < nx % k else 0) for i in range(k)]
        spans, c0 = [], 0
        for n_ in sizes:
            spans.append((c0, n_)); c0 += n_
    spans = [sp if len(sp) == 4 else (sp[0], sp[1], 0, ny) for sp in spans]
    sizes = [sp[1] for sp in spans]
    grip_add, grip_cut, spots = None, None, []
    if cfg["grip"] and p["theta"] >= cfg["fins_from_deg"]:
        grip_add, grip_cut, spots = grip_parts(ws, ys, th, c, z_b, z_top, x_s1, cfg)
    files = []
    for i, (c0, n, r0, mrows) in enumerate(spans):
        cx = ((c0 + (n - 1) / 2) - (nx - 1) / 2) * GRID
        cy = ((r0 + (mrows - 1) / 2) - (ny - 1) / 2) * GRID
        Hp = mrows * GRID - BIN_GAP
        piece = mb.bin_body(n, mrows, z_top).translate((cx, cy, 0)) - cut_all
        if cfg["end_grips"] and len(spans) > 1 and cfg["keeper"] and r0 == 0:
            # the front of each holder comes back up to full height with a lip that leans back over
            # the front wrench at 45 deg (or parallel to it on steep racks): a slam can't throw the
            # stack forward out of the slots. The lip never reaches into a wrench's slot, so wrenches
            # still drop straight in; between the holders the front stays open for grabbing.
            slope = min(1.0, 1.0 / math.tan(th))
            yk, z1 = ledge
            zk = max(z1 - 0.5, 5.0)            # stay above the foot (z 4.75), or the lip leaves a sliver
            kp = Polygon([(-H / 2 - 1, zk), (yk, zk), (yk, max(z1, zk + 0.1)),
                          (yk + (z_top - z1) * slope, z_top), (-H / 2 - 1, z_top)])
            xk = (n * GRID - BIN_GAP) / 2 - 0.3      # just inside the side faces: no coplanar seams
            keep = extrude(kp, cx - xk, cx + xk).transform(
                np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float))
            keep = keep ^ extrude(rounded_rect(n * GRID - BIN_GAP, Hp, OUTER_R, cx, cy), 0, z_top)
            piece = piece + keep
        if grip_add is not None:
            box3 = extrude(rounded_rect(n * GRID - BIN_GAP, Hp, OUTER_R, cx, cy), 0, z_top + 2)
            piece = (piece + (grip_add ^ box3)) - grip_cut
        parts = [("bin", piece, 1)]
        if acc_all is not None:
            clip = extrude(rounded_rect(n * GRID - BIN_GAP, Hp, OUTER_R, cx, cy), -1, z_top + 2)
            acc = acc_all ^ clip
            if not acc.is_empty():
                parts.append(("accent", acc, 2))
        if rotate:
            parts = [(nm, g.rotate((0, 0, 90)), f) for nm, g, f in parts]
        if cfg["end_grips"] and cfg["stagger"]:
            sfx = "_near-holder" if i == 0 else f"_far-holder-{i}"
        elif cfg["end_grips"] and len(spans) > 1:
            sfx = "_far-holder" if i == 0 else "_near-holder"
        else:
            sfx = f"_part{i + 1}of{len(sizes)}" if len(sizes) > 1 else ""
        write_3mf(os.path.join(out, stem + sfx + ".3mf"), parts, stem + sfx)
        write_stl(os.path.join(out, stem + sfx + "_bin.stl"), parts[0][1])
        if len(parts) > 1:
            write_stl(os.path.join(out, stem + sfx + "_accent.stl"), parts[1][1])
        files.append(stem + sfx + ".3mf")
    tops = [z_b + w["W"] * sn + w["t"] * cs - cfg["baseplate_top"] for w in ws]
    summary = {"name": name, "units": [nx, ny], "pieces": [[sp[1], sp[3]] for sp in spans], "files": files,
               "height_mm": z_top, "angle_deg": p["theta"], "grip_tongues": len(spots),
               "overhang_mm": round(overhang, 1), "empty_squares_between_holders": gap_note,
               "spans": spans,
               "tallest_above_baseplate_mm": round(max(tops), 1),
               "wrenches": [{"size": w["size"], "pitch_mm": round((ys[i] - ys[i - 1]) if i else 0, 1),
                             "top_above_baseplate_mm": round(tops[i], 1)} for i, w in enumerate(ws)]}
    json.dump(summary, open(os.path.join(out, stem + "_summary.json"), "w"), indent=1)
    preview(os.path.join(out, stem + "_preview.png"), W, H, x_s0, x_s1, ys, ws, th, z_b, z_top,
            prof, lab, f"{name}  |  {nx}x{ny} units, {z_top:g} mm tall, wrenches lean {p['theta']:g} deg"
            + (f", sticks out {overhang:.0f} mm" if overhang else "") + (f", {len(spots)} grip tongues" if spots else ""),
            grips=spots, spans=(spans if cfg["end_grips"] else None), nx=nx)
    return summary


def preview(path, W, H, x0, x1, ys, ws, th, z_b, z_top, prof, lab, title, grips=None, spans=None, nx=1):
    len_rows = int(round((H + BIN_GAP) / GRID))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    span = W / 2 - min(-W / 2, min(x1 - 1.2 - w["L"] for w in ws))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 5.5), gridspec_kw={"width_ratios": [span, H * 0.9]})
    if spans:
        a1.add_patch(geom_patch(rounded_rect(W, H, OUTER_R), fc="none", ec="#bbb", ls="--"))
        for c0, n, r0, mr in spans:
            cx = ((c0 + (n - 1) / 2) - (nx - 1) / 2) * GRID
            cy = ((r0 + (mr - 1) / 2) - (len_rows - 1) / 2) * GRID
            a1.add_patch(geom_patch(rounded_rect(n * GRID - BIN_GAP, mr * GRID - BIN_GAP, OUTER_R, cx, cy),
                                    fc="#d9d9d9", ec="#555"))
    else:
        a1.add_patch(geom_patch(rounded_rect(W, H, OUTER_R), fc="#d9d9d9", ec="#555"))
    sn, cs = math.sin(th), math.cos(th)
    for w, yb in zip(ws, ys):
        # top view: each wrench shows as the strip between its bottom edge and its top edge
        a1.add_patch(plt.Rectangle((x1 - 1.2 - w["L"], yb - w["t"] * sn), w["L"], w["W"] * cs + w["t"] * sn,
                                   fc="#b9c2c9", ec="#555", lw=0.5, alpha=0.6))
    a1.add_patch(geom_patch(lab, fc="#e8692a", ec="none"))
    lo = min(-W / 2, min(x1 - 1.2 - w["L"] for w in ws))
    if grips:
        for gx, gy in grips:
            a1.plot([gx - 6, gx + 6], [gy, gy], color="#2a7de8", lw=2)
    a1.set_xlim(lo - 3, W / 2 + 3); a1.set_ylim(-H / 2 - 3, H / 2 + 3)
    a1.set_aspect("equal"); a1.axis("off"); a1.set_title("top view (front of rack at the bottom)", fontsize=8)
    # side section
    py = [p[0] for p in prof]; pz = [p[1] for p in prof]
    solid = box(-H / 2, 0, H / 2, z_top).difference(Polygon(prof).buffer(0))
    a2.add_patch(geom_patch(solid, fc="#d9d9d9", ec="#555", lw=0.6, zorder=2))
    for w, yb in zip(ws, ys):
        u = np.array([cs, sn]); m = np.array([-sn, cs]); B = np.array([yb, z_b])
        q = np.array([B, B + w["W"] * u, B + w["W"] * u + w["t"] * m, B + w["t"] * m])
        a2.fill(q[:, 0], q[:, 1], color="#8f9aa3", ec="#333", lw=0.5, zorder=3)
    a2.axhline(z_top, color="#999", lw=0.5)
    a2.set_aspect("equal"); a2.set_xlim(-H / 2 - 3, H / 2 + 3); a2.set_ylim(-1, 40)
    a2.set_title("section across the wrenches", fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rack")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    raw = json.load(open(a.rack))
    print(json.dumps(build(raw, a.out), indent=1))


if __name__ == "__main__":
    main()
