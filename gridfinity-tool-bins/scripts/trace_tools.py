#!/usr/bin/env python3
"""Trace tool outlines from a phone photo taken on the reference plate.

    python trace_tools.py PHOTO --out DIR [--f35 MM] [--px-per-mm 6] [--min-area 150]

Writes DIR/trace.json (outlines in plate millimetres + camera position) and
DIR/trace_preview.png (rectified photo with numbered outlines) for checking.
Outlines are the raw silhouettes: parallax for the tool's thickness is corrected
later in make_bin.py, once the thickness is known.
"""
import argparse
import json
import os
import sys
import numpy as np
import cv2
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ARUCO_DICT, ALL_MARKERS, MARKERS_A, MARKERS_B, PLATE_W, PLATE_H, MARKER_MM,
                    QUIET_MM, marker_corners, ensure_dir, smooth_outline)

FULL_FRAME_DIAG = 43.267  # mm, diagonal of a 36 x 24 mm frame


def load_photo(path):
    im = Image.open(path)
    exif = im.getexif()
    f35 = None
    try:
        sub = exif.get_ifd(0x8769)
        f35 = sub.get(41989) or exif.get(41989)  # FocalLengthIn35mmFilm
    except Exception:
        pass
    im = ImageOps.exif_transpose(im).convert("RGB")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR), (float(f35) if f35 else None)


def detect_markers(img):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICT))
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(d, p)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found = {}
    # try full size and a downscaled copy (helps with very large or noisy photos)
    for scale in (1.0, 0.5):
        g = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        corners, ids, _ = det.detectMarkers(g)
        if ids is None:
            continue
        for c, i in zip(corners, ids.ravel()):
            i = int(i)
            if i in ALL_MARKERS and i not in found:
                found[i] = c.reshape(4, 2) / scale
    return found


def camera_from_homography(Hm, img_shape, f35):
    """Camera centre in plate mm (x, y, height) from the plate->image homography."""
    h, w = img_shape[:2]
    f_px = f35 / FULL_FRAME_DIAG * np.hypot(w, h)
    K = np.array([[f_px, 0, w / 2], [0, f_px, h / 2], [0, 0, 1]])
    A = np.linalg.inv(K) @ Hm
    n1, n2 = np.linalg.norm(A[:, 0]), np.linalg.norm(A[:, 1])
    lam = 2.0 / (n1 + n2)
    r1, r2, t = A[:, 0] * lam, A[:, 1] * lam, A[:, 2] * lam
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    C = -R.T @ t
    tilt = float(np.degrees(np.arccos(min(1.0, abs(R[2, 2])))))
    return {"x": float(C[0]), "y": float(C[1]), "height_mm": float(abs(C[2])),
            "tilt_deg": tilt, "f35_mm": f35, "axis_ratio": float(min(n1, n2) / max(n1, n2))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--f35", type=float, help="35 mm-equivalent focal length if the photo has no EXIF "
                    "(phone main camera ~24-26, 2x ~48-52, 3x ~77, 5x ~120)")
    ap.add_argument("--px-per-mm", type=float, default=6.0)
    ap.add_argument("--min-area", type=float, default=150.0, help="ignore blobs smaller than this (mm^2)")
    ap.add_argument("--threshold", type=float, help="override the automatic colour-distance threshold")
    ap.add_argument("--shadow-ratio", type=float, default=None,
                    help="light plate: grey pixels count as tool only if darker than this fraction of the "
                         "local plate brightness (default: automatic, 0.5-0.8)")
    ap.add_argument("--chroma-min", type=float, default=18.0,
                    help="light plate: pixels this far from the plate's colour count as tool even if not dark")
    ap.add_argument("--no-shadow-filter", action="store_true")
    ap.add_argument("--min-feature", type=float, default=0.8,
                    help="thinnest part kept, mm (wire hooks and pick tips are ~1 mm; raise to 1.5 to drop specks)")
    ap.add_argument("--edges", action="store_true",
                    help="also use outlines: for clear/transparent handles that barely differ from the plate")
    ap.add_argument("--edge-low", type=float, default=25.0)
    ap.add_argument("--wires", action="store_true", help="also follow thin dark wire: pick hooks, needle tips")
    ap.add_argument("--wire-contrast", type=float, default=18.0)
    ap.add_argument("--tip-contrast", type=float, default=14.0)
    ap.add_argument("--tip-reach", type=float, default=10.0, help="how far (mm) a tip may be grown out")
    ap.add_argument("--wire-keep", type=float, default=50.0,
                    help="wire bits must be at least this dark at their core (keeps out printed plate lines)")
    ap.add_argument("--edge-high", type=float, default=60.0)
    ap.add_argument("--smooth", type=float, default=1.0,
                    help="light outline smoothing in mm for the trace (the bin builder smooths more)")
    a = ap.parse_args()
    ensure_dir(a.out)
    warnings = []

    img, f35_exif = load_photo(a.photo)
    found = detect_markers(img)
    if len(found) < 2:
        sys.exit(f"ERROR: found {len(found)} reference markers (need at least 2, ideally 4+). "
                 "Make sure the whole plate is in frame, in focus and not glared.")
    def fit(ids):
        s_ = np.vstack([marker_corners(i) for i in ids])
        d_ = np.vstack([found[i] for i in ids])
        H_, _ = cv2.findHomography(s_, d_, cv2.RANSAC if len(ids) > 2 else 0, 4.0)
        e_ = np.linalg.norm(cv2.perspectiveTransform(s_.reshape(-1, 1, 2), H_).reshape(-1, 2) - d_, axis=1)
        cx_ = np.mean([ALL_MARKERS[i][0] for i in ids])
        c_ = cv2.perspectiveTransform(np.array([[[cx_, PLATE_H / 2]], [[cx_ + 1, PLATE_H / 2]]]), H_).reshape(2, 2)
        return H_, e_, float(np.linalg.norm(c_[1] - c_[0]))

    def robust_fit(ids, label):
        H_, e_, pxmm = fit(ids)
        # drop markers that disagree with the rest (partly covered, glare) and refit
        per = e_.reshape(-1, 4).mean(axis=1)
        bad = [i for i, e in zip(ids, per) if e > max(3.0, 0.5 * pxmm)]
        if bad and len(ids) - len(bad) >= 2:
            ids = [i for i in ids if i not in bad]
            H_, e_, pxmm = fit(ids)
            warnings.append(f"Ignored marker(s) {bad} on the {label}: they don't line up with the others "
                            "(partly covered by a tool, glare, or a warped spot).")
        return H_, e_, pxmm

    a_ids = sorted(i for i in found if i in MARKERS_A)
    b_ids = sorted(i for i in found if i in MARKERS_B)
    ext_pose = None
    B2A = None  # rigid transform: extension's own coordinates -> main plate coordinates
    if len(a_ids) >= 3 and len(b_ids) >= 3:
        # Two pieces: the joint has a little play, and the two plates rarely lie perfectly in
        # one plane, so a single fit over both is off by ~0.5 mm. Fit each plate on its own,
        # then find where the extension sits by matching the two plates along the seam.
        Hm, eA, img_px_mm = robust_fit(a_ids, "main plate")
        HB, eB, _ = robust_fit(b_ids, "extension")
        ys = np.linspace(8, PLATE_H - 8, 24)
        seam_b = np.column_stack([np.full_like(ys, PLATE_W), ys])
        seam_a = cv2.perspectiveTransform(
            cv2.perspectiveTransform(seam_b.reshape(-1, 1, 2), HB), np.linalg.inv(Hm)).reshape(-1, 2)
        mb, ma = seam_b.mean(0), seam_a.mean(0)
        da = seam_a[-1] - seam_a[0]
        ang = np.arctan2(-da[0], da[1])  # rotation that takes the vertical seam to the measured one
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        t = ma - R @ mb
        B2A = (R, t)
        ext_pose = {"gap_mm": round(float(t[0] + (R @ mb)[0] - PLATE_W), 2),
                    "slide_mm": round(float(ma[1] - mb[1]), 2), "angle_deg": round(float(np.degrees(ang)), 3)}
        if abs(ext_pose["gap_mm"]) > 3 or abs(ext_pose["angle_deg"]) > 1.5:
            warnings.append(f"The extension seems to sit {ext_pose['gap_mm']} mm off the main plate "
                            f"(angle {ext_pose['angle_deg']} deg). Push the dovetails fully together.")
        err_px = np.concatenate([eA, eB])
    else:
        Hm, err_px, img_px_mm = robust_fit(sorted(found), "plate")
    rms_mm = float(np.sqrt(np.mean(err_px ** 2)) / img_px_mm)
    if rms_mm > 0.3:
        warnings.append(f"Marker fit error is {rms_mm:.2f} mm (expected < 0.3). The plate may not be flat, "
                        "or the photo is blurry or heavily distorted.")
    if img_px_mm < 4:
        warnings.append(f"Low resolution: {img_px_mm:.1f} px/mm on the plate. Send the full-resolution "
                        "photo or move closer / zoom in so the plate fills the frame.")
    if len(found) < 4:
        warnings.append(f"Only {len(found)} markers found; accuracy is lower. Keep tools off the markers.")

    with_ext = any(i in MARKERS_B for i in found)
    width = 2 * PLATE_W if with_ext else PLATE_W

    f35 = a.f35 or f35_exif
    f_src = "user" if a.f35 else ("exif" if f35_exif else "assumed")
    if not f35:
        f35 = 26.0
    cam = camera_from_homography(Hm, img.shape, f35)
    cam["f35_source"] = f_src
    if f_src == "assumed":
        warnings.append("Photo has no lens info (EXIF), so a 1x main camera was assumed for the parallax "
                        "correction. If you zoomed, tell me the zoom (2x, 3x, 5x).")
    if cam["height_mm"] < 500:
        warnings.append(f"Camera was only ~{cam['height_mm']:.0f} mm above the plate. Shoot from farther "
                        "(about 1 m) with zoom to reduce parallax on thick tools.")
    if cam["tilt_deg"] > 15:
        warnings.append(f"Camera was tilted ~{cam['tilt_deg']:.0f} deg. Straighter top-down shots trace better.")

    # ---- rectify into plate coordinates
    s = a.px_per_mm
    W, H = int(round(width * s)), int(round(PLATE_H * s))
    T = np.array([[1 / s, 0, 0], [0, -1 / s, PLATE_H], [0, 0, 1]])  # rect px -> plate mm
    M = Hm @ T                                                      # rect px -> image px
    if B2A is None:
        rect = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        valid = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), M, (W, H),
                                    flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    else:
        # each side of the seam is looked up through its own plate's fit
        R, t = B2A
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        X, Y = uu / s, PLATE_H - vv / s
        seam_x = (R @ np.array([PLATE_W, PLATE_H / 2]) + t)[0]
        Pa = np.stack([X, Y], -1).reshape(-1, 2)
        Pb = (Pa - t) @ R  # inverse rotation: main-plate coords -> extension's own coords
        ia = cv2.perspectiveTransform(Pa.reshape(-1, 1, 2).astype(np.float64), Hm).reshape(H, W, 2)
        ib = cv2.perspectiveTransform(Pb.reshape(-1, 1, 2).astype(np.float64), HB).reshape(H, W, 2)
        use_b = (X > seam_x)[..., None]
        mp = np.where(use_b, ib, ia).astype(np.float32)
        rect = cv2.remap(img, mp[..., 0], mp[..., 1], cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        valid = cv2.remap(np.full(img.shape[:2], 255, np.uint8), mp[..., 0], mp[..., 1],
                          cv2.INTER_NEAREST, borderValue=0)

    def mm2px(pts):
        pts = np.asarray(pts, float)
        return np.column_stack([pts[:, 0] * s, (PLATE_H - pts[:, 1]) * s])

    mask = (valid > 0).astype(np.uint8) * 255
    edge = int(round(2.5 * s))
    mask[:edge, :] = 0; mask[-edge:, :] = 0; mask[:, :edge] = 0; mask[:, -edge:] = 0
    zones = np.zeros_like(mask)
    for i, (cx, cy) in ALL_MARKERS.items():
        if cx > width:
            continue
        h = MARKER_MM / 2 + QUIET_MM
        if B2A is not None and i in MARKERS_B:
            cx, cy = B2A[0] @ np.array([cx, cy]) + B2A[1]
        p0, p1 = mm2px([[cx - h, cy + h]])[0], mm2px([[cx + h, cy - h]])[0]
        cv2.rectangle(zones, tuple(int(v) for v in p0), tuple(int(v) for v in p1), 255, -1)
    work = cv2.bitwise_and(mask, cv2.bitwise_not(zones))

    # ---- segment tools as "different from the plate colour"
    lab = cv2.cvtColor(cv2.GaussianBlur(rect, (0, 0), 0.6 * s / 6 + 0.4), cv2.COLOR_BGR2LAB).astype(np.float32)
    plate_px = lab[work > 0]
    plate_col = np.median(plate_px, axis=0)
    dist = np.sqrt(((lab - plate_col) ** 2 * np.array([1.0, 1.6, 1.6])).sum(axis=2))
    d8 = np.clip(dist, 0, 255).astype(np.uint8)
    if a.threshold:
        thr = a.threshold
    else:
        thr, _ = cv2.threshold(d8[work > 0].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = max(float(thr), 28.0)
    fg0 = ((d8 > thr) & (work > 0)).astype(np.uint8) * 255
    k = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(mm * s) | 1),) * 2)

    def clean(m):
        # closing with a 3 mm disc fills narrow bites where glare on steel matches the plate
        # (tools must still be a few mm apart, which the photo guide asks for anyway)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k(3.0))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k(a.min_feature))
        # smooth pixel stair-steps and JPEG ragging (~0.4 mm) before contouring
        return (cv2.GaussianBlur(m, (0, 0), min(0.4, a.min_feature / 3) * s) > 127).astype(np.uint8) * 255

    def blobs(m):
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        return int(np.sum(st[1:, cv2.CC_STAT_AREA] >= a.min_area * s * s))

    fg = clean(fg0)
    shadow_ratio_used = None
    shadow_mode = plate_col[0] > 150 and not a.threshold and not a.no_shadow_filter
    if shadow_mode:
        # Light plate: soft shadows are darker but keep the plate's colour, so they pass a
        # plain colour-distance test. Keep a pixel only if it is clearly coloured (red grips,
        # painted tools) or much darker than the plate around it. "Around it" comes from a
        # max-filter of brightness, so uneven lighting and vignetting across the plate don't matter.
        L = lab[:, :, 0]
        L8 = np.clip(L, 0, 255).astype(np.uint8)
        bg = cv2.dilate(L8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(40 * s) | 1,) * 2))
        bg = cv2.GaussianBlur(bg, (0, 0), 10 * s).astype(np.float32)
        chroma = np.sqrt(((lab[:, :, 1:] - plate_col[1:]) ** 2).sum(axis=2))
        coloured = chroma > a.chroma_min
        # The strict test eats into the blurred edge of the tool, so grow the result back by
        # 0.3 mm, limited to pixels the colour-distance test accepted. Shadows wider than
        # that stay out.
        grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(0.6 * s) | 1),) * 2)

        def filtered(r):
            core = ((fg0 > 0) & ((L < r * bg) | coloured)).astype(np.uint8) * 255
            return clean(cv2.bitwise_and(fg0, cv2.dilate(core, grow)))

        # Without a shadow (flash, diffuse light) lit steel can be nearly as bright as a shadow,
        # and a strict setting breaks the tool into pieces. Use the strictest setting that keeps
        # the same number of tools as the plain test.
        ratios = [a.shadow_ratio] if a.shadow_ratio else [0.5, 0.6, 0.7, 0.8]
        want = blobs(fg)
        for r in ratios:
            cand = filtered(r)
            if a.shadow_ratio or blobs(cand) == want:
                fg, shadow_ratio_used = cand, r
                break
    if a.edges:
        # Clear plastic handles hardly change the plate's colour, but their outline shows as a
        # thin line. Close the outlines into shapes, fill them, keep only shapes that touch a
        # tool found by colour (a shaft, a ferrule), then drop leftover thin lines.
        Lb = cv2.GaussianBlur(np.clip(lab[:, :, 0], 0, 255).astype(np.uint8), (0, 0), 0.5 * s / 6 + 0.5)
        ed = cv2.Canny(Lb, a.edge_low, a.edge_high)
        ed = cv2.bitwise_and(ed, work)
        cand = cv2.bitwise_or(cv2.dilate(ed, k(0.8)), fg)
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, k(2.5))
        cs, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(fg)
        cv2.drawContours(filled, cs, -1, 255, -1)
        filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, k(3.0))  # thin edge lines go, solid shapes stay
        n_, lbl, _, _ = cv2.connectedComponentsWithStats(filled)
        keep = np.unique(lbl[(fg > 0) & (filled > 0)])
        grown = np.isin(lbl, keep[keep > 0]).astype(np.uint8) * 255
        fg = cv2.bitwise_and(cv2.bitwise_or(fg, grown), work)
    if a.wires:
        # Thin wire (pick hooks, needle tips, springs) is only a few pixels wide and catches the
        # light, so it barely passes the colour test. A black-hat filter picks out anything darker
        # than its surroundings and narrower than ~3 mm; keep only bits joined to a found tool.
        Lw = np.clip(lab[:, :, 0], 0, 255).astype(np.uint8)
        bh = cv2.morphologyEx(Lw, cv2.MORPH_BLACKHAT, k(3.0))
        wire = ((bh > a.wire_contrast) & (work > 0)).astype(np.uint8) * 255
        wire = cv2.morphologyEx(wire, cv2.MORPH_CLOSE, k(0.8))
        # faint printed lines on the plate also pass; real wire is much darker at its core
        wire_only = cv2.bitwise_and(wire, cv2.bitwise_not(cv2.dilate(fg, k(0.6))))
        n_, lbl, _, _ = cv2.connectedComponentsWithStats(wire_only)
        if n_ > 1:
            med = np.zeros(n_)
            for ci in range(1, n_):
                vals = bh[lbl == ci]
                med[ci] = np.percentile(vals, 75)
            weak = np.isin(lbl, np.where(med < a.wire_keep)[0][1:] if (med < a.wire_keep).any() else [])
            weak &= lbl > 0
            wire[weak] = 0
        for _ in range(3):  # grow along connected wire from the tool outward
            n_, lbl, st, _ = cv2.connectedComponentsWithStats(cv2.bitwise_or(wire, fg))
            keep = np.unique(lbl[fg > 0])
            joined = np.isin(lbl, keep[keep > 0]).astype(np.uint8) * 255
        fg = cv2.bitwise_or(fg, cv2.bitwise_and(joined, wire))
        # Polished tips flash brighter than the plate and dull ones go grey, so a tip can still
        # stop short. Grow outward from each tool through anything thin that differs from the
        # local plate brightness either way, for at most `--tip-reach` mm. Wide areas (shadows)
        # are excluded by keeping only parts thinner than 3 mm.
        bgL = cv2.medianBlur(Lw, min(255, int(15 * s) | 1)).astype(np.int16)
        diff = np.abs(Lw.astype(np.int16) - bgL) > a.tip_contrast
        cand = (diff & (work > 0)).astype(np.uint8) * 255
        thin = cv2.bitwise_and(cand, cv2.bitwise_not(cv2.morphologyEx(cand, cv2.MORPH_OPEN, k(3.0))))
        allow = cv2.bitwise_or(thin, fg)
        g_ = fg.copy()
        cross = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        for _ in range(int(a.tip_reach * s)):
            g_ = cv2.bitwise_and(cv2.dilate(g_, cross), allow)
        fg = cv2.bitwise_or(fg, g_)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    blocked = cv2.dilate(cv2.bitwise_not(work), k(1.0))
    tools = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        area_mm2 = cv2.contourArea(c) / s ** 2
        if area_mm2 < a.min_area:
            continue
        c = c.reshape(-1, 2).astype(float)
        raw_mm = np.column_stack([c[:, 0] / s, PLATE_H - c[:, 1] / s])
        if a.smooth > 0:
            mm = np.asarray(smooth_outline(raw_mm, sigma=a.smooth, guard=0).exterior.coords)[:-1]
        else:
            mm = cv2.approxPolyDP(raw_mm.astype(np.float32), 0.12, True).reshape(-1, 2).astype(float)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(mm.astype(np.float32))
        touching = int(np.count_nonzero(blocked[np.clip(c[:, 1].astype(int), 0, H - 1),
                                                np.clip(c[:, 0].astype(int), 0, W - 1)]))
        t = {"id": len(tools), "outline_mm": np.round(mm, 3).tolist(), "area_mm2": round(area_mm2, 1),
             "length_mm": round(max(rw, rh), 1), "width_mm": round(min(rw, rh), 1),
             "center_mm": [round(cx, 1), round(cy, 1)], "touches_marker_or_edge": touching > 3}
        if t["touches_marker_or_edge"]:
            warnings.append(f"Tool {t['id']} touches a marker area or the plate edge, so its outline is "
                            "probably cut off. Move it fully onto the open plate (or add the extension) and retake.")
        tools.append(t)
    if not tools:
        warnings.append("No tools found. Check contrast: use the dark plate for shiny or light tools.")

    # contrast check: how separated are tool and plate colours
    if tools:
        tool_d = float(np.median(dist[fg > 0]))
        if tool_d < 1.8 * thr:
            warnings.append("Low contrast between tool and plate; shadows or reflections may be traced. "
                            "Try the other plate colour and soft, even light.")

    # ---- preview
    prev = rect.copy()
    prev[valid == 0] = (60, 60, 60)
    for t in tools:
        p = mm2px(t["outline_mm"]).astype(np.int32)
        cv2.polylines(prev, [p], True, (0, 200, 0), max(2, int(s / 2)), cv2.LINE_AA)
        cx, cy = mm2px([t["center_mm"]])[0]
        label = f"{t['id']}: {t['length_mm']:.0f}x{t['width_mm']:.0f}"
        for col, th in (((255, 255, 255), 7), ((200, 0, 200), 2)):
            cv2.putText(prev, label, (int(cx) - 60, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, s / 5, col, th, cv2.LINE_AA)
    cv2.imwrite(os.path.join(a.out, "trace_preview.png"), prev)

    result = {"photo": os.path.abspath(a.photo), "plate_width_mm": width, "markers_found": sorted(found),
              "marker_fit_rms_mm": round(rms_mm, 3), "extension_pose": ext_pose, "photo_px_per_mm": round(img_px_mm, 2),
              "camera": {k2: (round(v, 2) if isinstance(v, float) else v) for k2, v in cam.items()},
              "threshold": round(float(thr), 1), "shadow_filter": bool(shadow_mode), "shadow_ratio": shadow_ratio_used, "tools": tools, "warnings": warnings}
    with open(os.path.join(a.out, "trace.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps({k2: v for k2, v in result.items() if k2 != "tools"}, indent=1))
    for t in tools:
        print(f"tool {t['id']}: {t['length_mm']} x {t['width_mm']} mm, area {t['area_mm2']} mm2"
              + ("  [TOUCHES MARKER/EDGE]" if t["touches_marker_or_edge"] else ""))


if __name__ == "__main__":
    main()
