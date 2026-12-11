#!/usr/bin/env python3
"""Generate the two-colour photo reference plate (and its clip-on extension).

    python make_plate.py --out DIR [--variant light|dark|both] [--no-extension]

light: white plate, black markers  -> for dark / painted / black-oxide tools
dark:  black plate, white marker pads -> for chrome, bright or light-coloured tools
In the slicer, give the "plate" part the base colour and the "markers" part the other.
"""
import argparse
import os
import sys
import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely import affinity

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (PLATE_W, PLATE_H, PLATE_T, INLAY_T, MARKERS_A, MARKERS_B, DOVETAIL_Y,
                    DOVETAIL_NECK, DOVETAIL_HEAD, DOVETAIL_LEN, DOVETAIL_CLEAR,
                    marker_black_cells, marker_zone, extrude, write_3mf, write_stl, ensure_dir,
                    geom_patch)


def dovetail(y0, grow=0.0):
    n, h, x = DOVETAIL_NECK / 2, DOVETAIL_HEAD / 2, PLATE_W
    p = Polygon([(x - 1.0, y0 - n), (x, y0 - n), (x + DOVETAIL_LEN, y0 - h),
                 (x + DOVETAIL_LEN, y0 + h), (x, y0 + n), (x - 1.0, y0 + n)])
    return p.buffer(grow, join_style="mitre") if grow else p


def plate_outline(piece):
    if piece == "A":
        return unary_union([box(0, 0, PLATE_W, PLATE_H)] + [dovetail(y) for y in DOVETAIL_Y])
    sockets = unary_union([dovetail(y, DOVETAIL_CLEAR) for y in DOVETAIL_Y])
    return box(PLATE_W, 0, 2 * PLATE_W, PLATE_H).difference(sockets)


def inlay(piece, variant):
    ids = MARKERS_A if piece == "A" else MARKERS_B
    if variant == "light":
        return unary_union([marker_black_cells(i) for i in ids])
    return unary_union([marker_zone(i).difference(marker_black_cells(i)) for i in ids])


def build(piece, variant):
    outline = plate_outline(piece)
    acc = inlay(piece, variant).intersection(outline)
    body = extrude(outline, 0, PLATE_T) - extrude(acc, PLATE_T - INLAY_T, PLATE_T + 0.01)
    accent = extrude(acc, PLATE_T - INLAY_T, PLATE_T)
    shift = -PLATE_W if piece == "B" else 0.0  # put each piece at the origin for printing
    return outline, acc, body.translate((shift, 0, 0)), accent.translate((shift, 0, 0))


def preview(path, items):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(items), figsize=(4.2 * len(items), 4.4))
    axes = np.atleast_1d(axes)
    for ax, (title, outline, acc, base_c, acc_c) in zip(axes, items):
        ax.add_patch(geom_patch(outline, fc=base_c, ec="#888", lw=0.4))
        ax.add_patch(geom_patch(acc, fc=acc_c, ec="none"))
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal"); ax.autoscale_view(); ax.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", choices=["light", "dark", "both"], default="light")
    ap.add_argument("--no-extension", action="store_true")
    a = ap.parse_args()
    ensure_dir(a.out)
    variants = ["light", "dark"] if a.variant == "both" else [a.variant]
    pieces = ["A"] if a.no_extension else ["A", "B"]
    prev = []
    for v in variants:
        base_c, acc_c = ("#f2f2f2", "#111") if v == "light" else ("#1a1a1a", "#f5f5f5")
        for pc in pieces:
            outline, acc, body, accent = build(pc, v)
            label = "main" if pc == "A" else "extension"
            stem = os.path.join(a.out, f"reference_plate_{label}_{v}")
            write_3mf(stem + ".3mf", [("plate", body), ("markers", accent)], f"plate_{label}_{v}")
            write_stl(stem + "_plate.stl", body)
            write_stl(stem + "_markers.stl", accent)
            prev.append((f"{label} ({v})", outline, acc, base_c, acc_c))
            print(f"wrote {stem}.3mf  volume plate={body.volume()/1000:.1f} cm3 markers={accent.volume()/1000:.1f} cm3")
    preview(os.path.join(a.out, "reference_plate_preview.png"), prev)


if __name__ == "__main__":
    main()
