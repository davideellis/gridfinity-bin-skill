#!/usr/bin/env python3
"""Gridfinity wrench rail: small holders that grip each wrench by its HANDLE, like a wrench rail.

    top view (front of the drawer at the bottom)

        box ends aligned          label holder            far holders step out
        |                         |  1 square wide         under each row's handles
        O===========================[14]=====================[  ]=====C
        O========================[13]=====================[  ]====C
        O=====================[12]==================[  ]====C
        ...

Each wrench leans back at `theta` in its own slot. The slots are cut only into two small holders,
both under the handle (the thin part), never under the heads:

  * a label holder, one square wide, just past the box ends. Each wrench's size is printed on its
    top, in front of that wrench's slot, where it stays visible.
  * far holders, one per grid row, as far out along the handles as that row's shortest wrench
    allows. They step out row by row, so the corner past the short wrenches stays free.

The heads hang in the air between and beyond the holders, clear of the baseplate, so the holders
only need to be as tall as the handle slot. The heads are wider and thicker than the handle, so
the stack spacing is set by the heads, and each wrench needs a strip of holder top in front of
its slot for its label.

Usage: wrench_rail.py rail.json --out DIR
rail.json: {"name": "wrenches-6-14", "max_top_mm": 35,
            "wrenches": [{"size": "6", "length": 101.5, "width": 14.2}, ...]}
Per wrench: size (label; also used to estimate width and thickness), length, optional width
(open end), thickness (box end), handle_width, handle_thickness. Smallest first (front).

Offset (bent) wrenches, whose heads kick out to the front at one end and to the back at the other,
also take: profile (side-view outline as [x, m] points: x along the wrench from its left end, m
from the handle's back face towards the front), straight ([x0, x1] of the straight handle),
end_widths ([left, right] head widths) or overhangs ([[below, above], [below, above]]: how far each
head sticks out past the handle edges, for lopsided heads such as adjustable wrenches) and shift (x offset of the left end). Neighbours are then
spaced by their real side profiles and the holders stay entirely under the straight handles.
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GRID, BIN_GAP, OUTER_R, BASE_H, INLAY_T, rounded_rect, extrude, text_geom, \
    write_3mf, write_stl, safe_name, ensure_dir, geom_patch
from manifold3d import Manifold, OpType

DEFAULTS = {
    "clearance": 1.2,          # around the handle in its slot, and between heads
    "max_top_mm": 35.0,        # drawer clearance above the top of the baseplate
    "top_margin": 2.0,
    "head_clear": 0.8,         # heads hang at least this far above the baseplate
    "min_angle": 20.0,
    "max_angle": 70.0,
    "angle": None,             # force a lean angle (deg)
    "handle_w_frac": 0.5,      # handle width as a share of the open-end width (if not measured)
    "handle_t_frac": 0.7,      # handle thickness as a share of the box-end thickness
    "box_len_frac": 0.9,       # box head length along the wrench, as a share of the width
    "open_len_frac": 1.0,      # open head length (jaws + neck)
    "zone_margin": 3.0,        # handle zone starts/ends this far from the heads
    "min_support": 15.0,       # each holder grips at least this much handle (heads get pockets)
    "slot_capture": 0.6,       # holder top: this share of the handle's height in its slot
    "min_slot_depth": 5.0,
    "single_holder": False,    # short wrenches: only the label holder, under every balance point
    "profile_margin": 3.0,     # extra room between bent heads (profiles are read off a photo)
    "label_height": 4.0,       # cap height of the size numbers
    "label_gap": 0.9,          # solid between a label and the slots next to it
    "wall": 2.0,
    "floor": 1.2,
    "two_color": True,
    "max_units_y": 6,          # longest holder piece (two-colour depth on the X2D)
    "baseplate_top": 4.4,
}


def size_num(s):
    m = re.search(r"\d+(\.\d+)?", str(s))
    return float(m.group(0)) if m else 10.0


def prepare(wrenches, cfg):
    out = []
    for w in wrenches:
        s = size_num(w["size"])
        W = max(float(w.get("width") or 0), 2.05 * s + 1.0)
        t = float(w.get("thickness") or 3.0 + 0.37 * s)
        Wh = float(w.get("handle_width") or cfg["handle_w_frac"] * W)
        th = float(w.get("handle_thickness") or cfg["handle_t_frac"] * t)
        out.append({**w, "W": W, "t": t, "L": float(w["length"]), "Wh": Wh, "th": th,
                    "g": (W - Wh) / 2, "e": (t - th) / 2, "x0": float(w.get("shift") or 0)})
        q = out[-1]
        q["heads"] = [(q["g"], q["g"], -q["e"], th + q["e"])]   # (overhang below, above, back, front)
        if w.get("profile"):
            pf, (s0, s1) = Polygon(w["profile"]).buffer(0), w["straight"]
            q["heads"] = []
            ov = w.get("overhangs") or [[(we - Wh) / 2] * 2 for we in w["end_widths"]]
            for x0, x1, (lo, hi) in ((-5, s0, ov[0]), (s1, q["L"] + 5, ov[1])):
                b = pf.intersection(box(x0, -200, x1, 200)).bounds
                q["heads"].append((lo, hi, b[1], b[3]))
            q["prof"] = {}
            for x in range(0, int(q["L"]) + 1):            # back and front face at each mm
                b = pf.intersection(box(x, -200, x + 1, 200)).bounds
                if b:
                    q["prof"][x + int(round(q["x0"]))] = (b[1], b[3])
    return out


def layout(ws, th_deg, cfg):
    """Slot positions for one lean angle, measured from y = 0 at the front of the grid area.
    Returns None if the heads don't fit under the drawer."""
    r = math.radians(th_deg)
    sn, cs, tn = math.sin(r), math.cos(r), math.tan(r)
    u, m = np.array([cs, sn]), np.array([-sn, cs])
    c, bp = cfg["clearance"], cfg["baseplate_top"]
    z_max = bp + cfg["max_top_mm"] - cfg["top_margin"]
    # slot floor: heads (wider and thicker than the handle, same centre line) hang below the
    # handle, so the handles are raised until every head clears the baseplate
    z_b = max([BASE_H + cfg["floor"]] + [bp + cfg["head_clear"] + g * sn - m0 * cs for w in ws for g, _, m0, _ in w["heads"]])
    for w in ws:
        if any(z_b + (w["Wh"] + g) * sn + m1 * cs > z_max for _, g, _, m1 in w["heads"]):
            return None
    hh = max(w["Wh"] * sn + (w["th"] + c) * cs for w in ws)
    z_h = z_b + max(cfg["min_slot_depth"], min(cfg["slot_capture"] * hh, z_max - 3 - z_b))

    def geo(w, yb):
        B = np.array([yb, z_b]); F = B + (w["th"] + c) * m
        yf = F[0] + (z_h - F[1]) / tn if z_h >= F[1] else yb - (z_h - z_b) * tn
        yk = yb + (z_h - z_b) / tn
        vis = yk
        if z_b + w["Wh"] * sn > z_h:                # handle pokes up out of the slot
            vis = max(vis, yb + w["Wh"] * cs)
        return {"B": B, "F": F, "yf": yf, "yk": yk, "vis": vis,
                "hy0": min(yb - g * cs - m1 * sn for g, _, _, m1 in w["heads"]),   # head footprint in y
                "hy1": max(yb + (w["Wh"] + g) * cs - m0 * sn for _, g, m0, _ in w["heads"])}

    lab = cfg["label_height"] + 0.8
    gap = cfg["label_gap"]
    ys, gs = [], []
    for i, w in enumerate(ws):
        d = geo(w, 0.0)
        # first wrench: wall + its label in front of its slot, and its head inside the grid
        lo = max(cfg["wall"] + lab + gap - d["yf"], 0.5 - d["hy0"])
        if i:
            p, gp = ws[i - 1], gs[-1]
            if "prof" in p and "prof" in w:                # nest the real side profiles
                near = max(w["prof"][x][1] - p["prof"][x][0] for x in w["prof"] if x in p["prof"]) + c + cfg["profile_margin"]
            else:
                near = (p["t"] + w["t"]) / 2 + c - (p["th"] - w["th"]) / 2
            lo = max(lo,
                     gp["vis"] + gap + lab + gap - d["yf"],                         # label shows
                     ys[-1] + near / sn)  # heads clear
        ys.append(lo); gs.append(geo(w, lo))
    depth = max(gs[-1]["yk"] + cfg["wall"], max(g["hy1"] for g in gs) + 0.5)
    return {"theta": th_deg, "z_b": z_b, "z_h": z_h, "ys": ys, "geo": gs, "depth": depth,
            "sn": sn, "cs": cs, "u": u, "m": m}


def plan(ws, cfg):
    if cfg.get("angle"):
        L = layout(ws, float(cfg["angle"]), cfg)
        if L is None:
            raise SystemExit(f"ERROR: at {cfg['angle']} deg the widest wrench is taller than the drawer allows")
        return L
    best = None
    a = cfg["min_angle"]
    while a <= cfg["max_angle"] + 1e-9:
        L = layout(ws, a, cfg)
        if L is not None:
            ny = math.ceil((L["depth"] + BIN_GAP) / GRID)
            key = (ny, -a)                            # fewest rows, then the steepest lean
            if best is None or key < best[0]:
                best = (key, L)
        a += 0.5
    if best is None:
        raise SystemExit("ERROR: the widest wrench doesn't fit under the drawer at any angle")
    return best[1]


def build(raw, out):
    cfg = {**DEFAULTS, **{k: v for k, v in raw.items() if k in DEFAULTS}}
    ws = prepare(raw["wrenches"], cfg)
    P = plan(ws, cfg)
    c, sn, cs, u, m = cfg["clearance"], P["sn"], P["cs"], P["u"], P["m"]
    z_b, z_h = P["z_b"], P["z_h"]
    Lmax = max(w["L"] + w["x0"] for w in ws)
    ny = math.ceil((P["depth"] + BIN_GAP) / GRID)
    Hg = ny * GRID - BIN_GAP
    dy = -Hg / 2 + max(0.0, Hg - P["depth"]) / 2          # centre the stack front to back
    ys = [y + dy for y in P["ys"]]
    G = []
    for g in P["geo"]:
        G.append({k: (v + np.array([dy, 0]) if isinstance(v, np.ndarray) else v + dy) for k, v in g.items()})
    # which wrenches cross each grid row (slot extent inside the holder)
    rows = {}
    for i, (w, g) in enumerate(zip(ws, G)):
        y0, y1 = min(g["F"][0], g["yf"], g["B"][0]), g["yk"]
        for r in range(ny):
            r0 = -Hg / 2 + r * GRID
            if y1 > r0 + 0.3 and y0 < r0 + GRID - BIN_GAP - 0.3:
                rows.setdefault(r, []).append(i)
    mg, sup = cfg["zone_margin"], cfg["min_support"]
    if any("prof" in w for w in ws):
        sup = GRID - BIN_GAP - 0.01                        # bent heads: never over a holder

    def xplan(off):
        """Place the box ends `off` mm into the first square; pick the label holder column and
        each row's far holder column. The grid is fixed, so sliding the wrenches along it decides
        how well the holders land on the handles."""
        nx = math.ceil((off + Lmax + 1.0 + BIN_GAP) / GRID)
        Wg = nx * GRID - BIN_GAP
        x_al = -Wg / 2 + off
        hz = [(x_al + w["x0"] + w["straight"][0], x_al + w["x0"] + w["straight"][1]) if "prof" in w else
              (x_al + cfg["box_len_frac"] * w["W"] + mg, x_al + w["L"] - cfg["open_len_frac"] * w["W"] - mg)
              for w in ws]

        def col(k):
            return -Wg / 2 + k * GRID, -Wg / 2 + k * GRID + GRID - BIN_GAP

        def ov(k, i):                                      # handle length over column k
            a, b = col(k)
            return min(b, hz[i][1]) - max(a, hz[i][0])

        def mid(k, i):
            a, b = col(k)
            return (max(a, hz[i][0]) + min(b, hz[i][1])) / 2

        every = list(range(len(ws)))
        def balance(k):                                    # worst distance from mid-wrench to a holder edge
            a, b = col(k)
            return min(min(x_al + ws[i]["x0"] + ws[i]["L"] / 2 - max(a, hz[i][0]),
                           min(b, hz[i][1]) - x_al - ws[i]["x0"] - ws[i]["L"] / 2) for i in every)
        if cfg["single_holder"]:
            kn = max(range(nx), key=balance)
            if balance(kn) < 6:
                return "one holder can't sit under the balance point of every wrench; split the set"
            return {"off": off, "nx": nx, "Wg": Wg, "x_al": x_al, "hz": hz, "col": col, "kn": kn,
                    "far": {}, "notes": [], "balance": balance(kn)}
        kn = next((k for k in range(nx) if all(ov(k, i) >= sup for i in every)), None)
        if kn is None:
            return "no one-square spot is under every handle; split off the shortest wrenches"

        def fits(k, idx):
            return all(ov(k, i) >= sup and mid(kn, i) + 5 < x_al + ws[i]["x0"] + ws[i]["L"] / 2 < mid(k, i) - 5
                       for i in idx)
        far, notes = {}, []
        for r in range(ny):
            idx = rows.get(r, [])
            if not idx:
                continue
            k = next((k for k in range(nx - 1, kn, -1) if fits(k, idx)), None)
            if k is None:
                # no room for a second holder: the wrench must balance on the label holder alone
                for i in idx:
                    xm = x_al + ws[i]["x0"] + ws[i]["L"] / 2
                    a, b = col(kn)
                    if not (max(a, hz[i][0]) + 6 <= xm <= min(b, hz[i][1]) - 6):
                        return (f"the {ws[i]['size']} wrench has no room for a far holder and would "
                                "tip off the label holder; split it off")
                notes.append(f"row {r}: its wrenches rest on the label holder alone")
                continue
            far[r] = k
        return {"off": off, "nx": nx, "Wg": Wg, "x_al": x_al, "hz": hz, "col": col, "kn": kn,
                "far": far, "notes": notes}

    tries = [xplan(o) for o in np.arange(1.0, GRID + 1.0, 1.0)]
    good = [t for t in tries if isinstance(t, dict)]
    if not good:
        raise SystemExit("ERROR: " + next(t for t in tries if isinstance(t, str)))
    # every row with its own far holder first, then the smallest area, then holders spread wide
    X = min(good, key=lambda t: (len(t["notes"]), t["nx"], -round(t.get("balance", 0), 1),
                                 -sum(t["far"].values()) + t["kn"] * len(t["far"]), t["off"]))
    nx, Wg, x_al, hz, col, kn, far, notes = (X[k] for k in ("nx", "Wg", "x_al", "hz", "col", "kn", "far", "notes"))
    hz_raw = ([h[0] for h in hz], [h[1] for h in hz]) if any("prof" in w for w in ws) else ([x_al + cfg["box_len_frac"] * w["W"] + 1 for w in ws],          # head pockets end here
              [x_al + w["L"] - cfg["open_len_frac"] * w["W"] - 1 for w in ws])
    pieces = []                                            # (col, row0, rows, kind)
    mx = cfg["max_units_y"]
    n_chunks = math.ceil(ny / mx)
    sizes = [ny // n_chunks + (1 if i < ny % n_chunks else 0) for i in range(n_chunks)]
    r0 = 0
    for s in sizes:
        pieces.append((kn, r0, s, "label")); r0 += s
    run = []
    for r in range(ny + 1):
        k = far.get(r)
        if run and (k != run[0][1] or len(run) >= mx):
            pieces.append((run[0][1], run[0][0], len(run), "far")); run = []
        if k is not None:
            run.append((r, k))
    span = {i: 1 for i in range(len(pieces))}
    if len(pieces) == 2 and pieces[1][0] == kn + 1 and pieces[0][1:3] == pieces[1][1:3] and any("prof" in w for w in ws):
        pieces, span = pieces[:1], {0: 2}                  # side by side: print them as one piece

    # cavity: one slanted handle slot per wrench, the full length of the rail
    top = z_h + 1.0
    def up(pt):
        return pt + u * ((top - pt[1]) / sn)
    slabs = []
    for w, g in zip(ws, G):
        B, F = g["B"], g["F"]
        slabs.append(Polygon([tuple(B), tuple(up(B)), tuple(up(F)), tuple(F)]))
    cav_yz = unary_union(slabs)
    perm = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    cavs = [extrude(cav_yz, -Wg / 2 - 2, Wg / 2 + 2).transform(perm)]
    # where a head passes over a holder it gets a pocket of its own (heads are wider and thicker)
    for w, g in zip(ws, G):
        if "prof" in w:
            continue
        B = g["B"]
        H0 = B - (w["g"] + 0.5) * u - (w["e"] + 0.5) * m
        H1 = B - (w["g"] + 0.5) * u + (w["th"] + w["e"] + c) * m
        hp = Polygon([tuple(H0), tuple(up(H0)), tuple(up(H1)), tuple(H1)])
        for x0, x1 in ((x_al - 2, hz_raw[0][ws.index(w)]), (hz_raw[1][ws.index(w)], x_al + w["L"] + 2)):
            if x1 > x0:
                cavs.append(extrude(hp, x0, x1).transform(perm))
    cav = Manifold.batch_boolean(cavs, OpType.Add)

    # labels on the label holder, in front of each slot
    a, b = col(kn)
    xc = (a + b) / 2
    labs = []
    for i, (w, g) in enumerate(zip(ws, G)):
        yc = g["yf"] - cfg["label_gap"] - (cfg["label_height"] + 0.8) / 2
        # a stretch of holder top under this wrench's handle and the one in front (no head pockets)
        lo = max(a + 3, hz_raw[0][i] + 1.5, hz_raw[0][i - 1] + 1.5 if i else a)
        hi = min(b - 3, hz_raw[1][i] - 1.5, hz_raw[1][i - 1] - 1.5 if i else b)
        t0 = text_geom(str(w["size"]), cfg["label_height"], 0, 0)
        tw = t0.bounds[2] - t0.bounds[0]
        if hi - lo < tw:
            raise SystemExit(f"ERROR: no room for the {w['size']} label on the holder top")
        labs.append(text_geom(str(w["size"]), cfg["label_height"], (lo + hi) / 2, yc))
    lab = unary_union(labs)
    cuts = [cav, extrude(lab, z_h - INLAY_T, z_h + 1)]
    cut_all = Manifold.batch_boolean(cuts, OpType.Add)
    acc_all = extrude(lab, z_h - INLAY_T, z_h) if cfg["two_color"] else None

    import make_bin as mb
    name = raw.get("name") or "wrench-rail"
    stem = safe_name(name)
    ensure_dir(out)
    files, vols, fi = [], [], 0
    for ip, (k, rr, nr, kind) in enumerate(pieces):
        nk = span[ip]
        cx = ((k + nk / 2) - nx / 2) * GRID
        cy = ((rr + (nr - 1) / 2) - (ny - 1) / 2) * GRID
        piece = mb.bin_body(nk, nr, z_h).translate((cx, cy, 0)) - cut_all
        parts = [("bin", piece, 1)]
        if acc_all is not None and kind == "label":
            clip = extrude(rounded_rect(nk * GRID - BIN_GAP, nr * GRID - BIN_GAP, OUTER_R, cx, cy), -1, z_h + 2)
            acc = acc_all ^ clip
            if not acc.is_empty():
                parts.append(("accent", acc, 2))
        if kind == "label":
            sfx = ("_holder" if nk == 2 else "_label-holder") + (f"-{len([p for p in files if 'label' in p]) + 1}" if len(sizes) > 1 else "")
        else:
            fi += 1
            sfx = f"_far-holder-{fi}"
        write_3mf(os.path.join(out, stem + sfx + ".3mf"), parts, stem + sfx)
        write_stl(os.path.join(out, stem + sfx + "_bin.stl"), piece)
        if len(parts) > 1:
            write_stl(os.path.join(out, stem + sfx + "_accent.stl"), parts[1][1])
        files.append(stem + sfx + ".3mf")
        vols.append(piece.volume())
    # squares nothing sits on or over (free for other bins)
    covered = set()
    for ip, (k, rr, nr, _) in enumerate(pieces):
        for r in range(rr, rr + nr):
            covered.update((k + q, r) for q in range(span[ip]))
    for w, g in zip(ws, G):
        for k in range(nx):
            a_, b_ = col(k)
            if b_ <= x_al + w["x0"] or a_ >= x_al + w["x0"] + w["L"]:
                continue
            y0_, y1_ = g["hy0"], g["hy1"]
            if "prof" in w:
                q = [w["prof"][x] for x in w["prof"] if a_ < x + x_al < b_]
                if not q:
                    continue
                y0_, y1_ = (g["B"][0] - max(v[1] for v in q) * sn - 1, g["B"][0] - min(v[0] for v in q) * sn + 3)
            for r in range(ny):
                y0 = -Hg / 2 + r * GRID
                if y1_ > y0 and y0_ < y0 + GRID - BIN_GAP:
                    covered.add((k, r))
    free = nx * ny - len(covered)
    tops = [z_b + (w["Wh"] + g) * sn + m1 * cs - cfg["baseplate_top"] for w in ws for _, g, _, m1 in w["heads"]]
    summary = {"name": name, "area_units": [nx, ny], "angle_deg": P["theta"],
               "holder_height_mm": round(z_h, 1), "slot_floor_mm": round(z_b, 1),
               "pieces": [{"file": f, "col": k, "row": rr, "rows": nr, "cols": span[ip], "kind": kind}
                          for ip, (f, (k, rr, nr, kind)) in enumerate(zip(files, pieces))],
               "plastic_cm3": round(sum(vols) / 1000, 1), "free_squares": free,
               "balance_margin_mm": round(X["balance"], 1) if "balance" in X else None,
               "tallest_above_baseplate_mm": round(max(tops), 1), "notes": notes,
               "placement": [{"size": w["size"], "L": w["L"], "W": w["W"], "t": w["t"], "Wh": w["Wh"],
                              "th": w["th"], "x_box_end": x_al + w["x0"], "yb": float(g["B"][0]), "z_b": z_b}
                             for w, g in zip(ws, G)],
               "wrenches": [{"size": w["size"], "pitch_mm": round(ys[i] - ys[i - 1], 1) if i else 0}
                            for i, w in enumerate(ws)]}
    json.dump(summary, open(os.path.join(out, stem + "_summary.json"), "w"), indent=1)
    preview(os.path.join(out, stem + "_preview.png"), summary, ws, G, pieces, nx, ny, Wg, Hg, x_al,
            P, lab, cav_yz, kn)
    return summary


def preview(path, S, ws, G, pieces, nx, ny, Wg, Hg, x_al, P, lab, cav_yz, kn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 7.5), gridspec_kw={"width_ratios": [1.5, 1]})
    for k in range(nx):
        for r in range(ny):
            x0, y0 = -Wg / 2 + k * GRID, -Hg / 2 + r * GRID
            a1.add_patch(plt.Rectangle((x0, y0), GRID - BIN_GAP, GRID - BIN_GAP, fc="#f4f4f4", ec="#ccc"))
    for w, g in zip(ws, G):
        yb, cs = g["B"][0], P["cs"]
        hy0, hy1 = g["hy0"], g["hy1"]
        lo = yb - w["th"] * P["sn"]; hi = yb + w["Wh"] * cs
        bl, ol = 0.9 * w["W"], w["W"]
        if "prof" in w:
            a1.add_patch(plt.Polygon([(x_al + w["x0"] + x, yb - v * P["sn"]) for x, v in w["profile"]],
                                     fc="#b8c2cc", ec="#556", lw=0.6, alpha=0.9))
            continue
        for x0, x1, y0, y1 in ((x_al, x_al + bl, hy0, hy1), (x_al + bl, x_al + w["L"] - ol, lo, hi),
                               (x_al + w["L"] - ol, x_al + w["L"], hy0, hy1)):
            a1.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#b8c2cc", ec="#556", lw=0.6, alpha=0.8))
    for q, (k, rr, nr, kind) in zip(S["pieces"], pieces):
        x0, y0 = -Wg / 2 + k * GRID, -Hg / 2 + rr * GRID
        wx = q["cols"] * GRID - BIN_GAP
        a1.add_patch(geom_patch(rounded_rect(wx, nr * GRID - BIN_GAP, OUTER_R, x0 + wx / 2, y0 + (nr * GRID - BIN_GAP) / 2),
                                fc="#3a3a3a" if kind == "label" else "#555", ec="k", alpha=0.85))
    a1.add_patch(geom_patch(lab, fc="#f07020", ec="none"))
    a1.set_xlim(-Wg / 2 - 4, Wg / 2 + 4); a1.set_ylim(-Hg / 2 - 4, Hg / 2 + 4); a1.set_aspect("equal")
    a1.set_title(f"top view, front at the bottom: {nx}x{ny} squares, {S['free_squares']} left free")
    # section through the label holder
    zb, zh = P["z_b"], P["z_h"]
    solid = box(-Hg / 2, 0, Hg / 2, zh).difference(cav_yz)
    a2.add_patch(geom_patch(solid, fc="#555", ec="k"))
    u, m = P["u"], P["m"]
    for w, g in zip(ws, G):
        B = g["B"]
        hand = Polygon([tuple(B), tuple(B + w["Wh"] * u), tuple(B + w["Wh"] * u + w["th"] * m), tuple(B + w["th"] * m)])
        for gh, gt, m0, m1 in w["heads"]:
            H0, wd = B - gh * u + m0 * m, w["Wh"] + gh + gt
            head = Polygon([tuple(H0), tuple(H0 + wd * u), tuple(H0 + wd * u + (m1 - m0) * m), tuple(H0 + (m1 - m0) * m)])
            a2.add_patch(geom_patch(head, fc="none", ec="#889", ls="--", lw=0.7))
        a2.add_patch(geom_patch(hand, fc="#9fb0c0", ec="#334"))
    bp = DEFAULTS["baseplate_top"]
    a2.axhline(bp, color="#999", lw=0.8); a2.axhline(bp + 35, color="#c33", lw=0.8, ls=":")
    a2.set_xlim(-Hg / 2 - 3, Hg / 2 + 3); a2.set_ylim(0, bp + 38); a2.set_aspect("equal")
    a2.set_title(f"section through the label holder (lean {P['theta']:g} deg)\nsolid: handles in slots, dashed: heads")
    fig.suptitle(f"{S['name']}: holders {S['holder_height_mm']} mm tall, {S['plastic_cm3']} cm3 of plastic")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rail")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    s = build(json.load(open(a.rail)), a.out)
    print(json.dumps({k: s[k] for k in ("name", "area_units", "angle_deg", "holder_height_mm", "plastic_cm3",
                                        "free_squares", "notes")}))
    for p in s["pieces"]:
        print(" ", p)


if __name__ == "__main__":
    main()
