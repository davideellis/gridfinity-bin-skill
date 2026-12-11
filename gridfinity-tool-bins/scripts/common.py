"""Shared constants and helpers for the gridfinity-tool-bins scripts.

Units are millimetres everywhere. Plate coordinates: origin at the bottom-left
corner of the main plate (A), x to the right, y away from you (up in a top view).
"""
import os
import zipfile
import numpy as np
from shapely.geometry import Polygon, MultiPolygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from manifold3d import Manifold, CrossSection, FillRule

# ---------------------------------------------------------------- Gridfinity spec
GRID = 42.0            # grid pitch
BIN_GAP = 0.5          # bins are 0.5 mm smaller than n * 42
HEIGHT_UNIT = 7.0
OUTER_R = 3.75         # top corner radius of a bin
BASE_H = 4.75          # height of the foot profile
# foot profile, bottom to top: 0.8 mm 45deg chamfer, 1.8 mm vertical, 2.15 mm 45deg chamfer
FOOT_STEPS = [(0.0, 35.6, 0.8), (0.8, 37.2, 1.6), (2.6, 37.2, 1.6), (4.75, 41.5, 3.75)]

# ---------------------------------------------------------------- reference plate
ARUCO_DICT = "DICT_4X4_50"
MARKER_MM = 30.0       # outer size of the black marker square (6 x 6 cells incl. border)
MARKER_CELLS = 6
CELL_MM = MARKER_MM / MARKER_CELLS
QUIET_MM = CELL_MM     # light margin required around each marker
PLATE_W = 200.0        # each plate piece is 200 x 200 (206 x 200 with its tabs), which leaves
PLATE_H = 200.0        # room for the purge tower inside the X2D's 235.5 mm dual-nozzle area
PLATE_T = 2.0
INLAY_T = 0.6          # thickness of two-colour inlays (3 layers at 0.2 mm)

# marker id -> centre (mm). Plate A spans x 0..200, extension B spans x 200..400.
# Markers sit only along the front and back edges, so a 115 mm band across the middle
# is clear end to end (tools up to ~190 mm on A alone, ~390 mm with B attached).
# Ids start at 16 so photos of the earlier 240 mm test plate can't be mistaken for this one.
MARKERS_A = {16: (20, 20), 17: (100, 20), 18: (180, 20),
             19: (20, 180), 20: (100, 180), 21: (180, 180)}
MARKERS_B = {24: (225, 20), 25: (300, 20), 26: (380, 20),
             27: (225, 180), 28: (300, 180), 29: (380, 180)}
ALL_MARKERS = {**MARKERS_A, **MARKERS_B}

# dovetail joint along x = PLATE_W (male on A, female socket on B)
DOVETAIL_Y = (60.0, 140.0)
DOVETAIL_NECK = 14.0
DOVETAIL_HEAD = 20.0
DOVETAIL_LEN = 6.0
DOVETAIL_CLEAR = 0.15


def marker_corners(mid):
    """Plate-mm corners of marker `mid` in OpenCV ArUco order (TL, TR, BR, BL)."""
    cx, cy = ALL_MARKERS[mid]
    h = MARKER_MM / 2
    return np.array([[cx - h, cy + h], [cx + h, cy + h], [cx + h, cy - h], [cx - h, cy - h]], float)


def marker_bits(mid):
    """6x6 array, 1 = black cell, row 0 = top (high y)."""
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICT))
    img = cv2.aruco.generateImageMarker(d, mid, MARKER_CELLS)
    return (img < 128).astype(np.uint8)


def marker_black_cells(mid):
    """Shapely geometry of the black cells of marker `mid` in plate mm."""
    cx, cy = ALL_MARKERS[mid]
    x0, ytop = cx - MARKER_MM / 2, cy + MARKER_MM / 2
    bits = marker_bits(mid)
    cells = []
    for r in range(MARKER_CELLS):
        for c in range(MARKER_CELLS):
            if bits[r, c]:
                cells.append(box(x0 + c * CELL_MM, ytop - (r + 1) * CELL_MM,
                                 x0 + (c + 1) * CELL_MM, ytop - r * CELL_MM))
    # grow a hair so diagonal neighbours overlap instead of touching at a point
    # (corner-only contact makes non-manifold meshes)
    return unary_union(cells).buffer(0.02, join_style="mitre")


def correct_parallax(pts, cam, edge_height):
    """Remove the parallax growth of a traced silhouette (returns a shapely Polygon).

    Seen from the camera, a tool edge `edge_height` above the plate lands on the
    plate pushed away from the point under the camera by H / (H - h). Sides facing
    away from the camera therefore trace too big, while sides facing the camera
    trace the true bottom edge. Shrinking the silhouette toward the camera's foot
    point fixes the far sides; intersecting with the original keeps the near sides
    where they were. For a straight-walled part this recovers the true outline.
    """
    poly = Polygon(np.asarray(pts, float)).buffer(0)
    H = float(cam["height_mm"])
    if edge_height <= 0 or H <= edge_height:
        return poly
    from shapely import affinity
    f = (H - edge_height) / H
    shrunk = affinity.scale(poly, f, f, origin=(cam["x"], cam["y"]))
    out = poly.intersection(shrunk)
    if isinstance(out, MultiPolygon):
        out = max(out.geoms, key=lambda g: g.area)
    return out


def smooth_outline(pts, sigma=2.0, corner_deg=70.0, guard=0.4, step=0.25):
    """Take the photo noise out of a traced outline while keeping real corners.

    Photo edges wobble by a few tenths of a millimetre (steel texture, JPEG blocks,
    patchy shadow). Real tool edges are straight lines and smooth arcs. The outline is
    resampled every `step` mm and each point is averaged with its neighbours along the
    curve (Gaussian, `sigma` mm). Near a corner, such as a jaw tip or a handle end, the
    averaging is narrowed so the corner isn't rounded off.
    Finally the result is offset outward evenly (by at most `guard` mm) so it still
    contains the raw outline almost everywhere. Returns a shapely Polygon.
    """
    from shapely.geometry import LinearRing
    raw = Polygon(np.asarray(pts, float)).buffer(0)
    if isinstance(raw, MultiPolygon):
        raw = max(raw.geoms, key=lambda g: g.area)
    ring = LinearRing(raw.exterior.coords)
    n = max(16, int(ring.length / step))
    P = np.array([ring.interpolate(i * ring.length / n).coords[0] for i in range(n)])
    # turning angle over +-2 mm tells corners from gentle curves
    w = max(2, int(2.0 / step))
    a = P - np.roll(P, w, axis=0)
    b = np.roll(P, -w, axis=0) - P
    ang = np.degrees(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))))
    # spread the corner flag a little so the narrowing starts before the corner
    ang = np.maximum.reduce([np.roll(ang, k) for k in range(-w, w + 1)])
    sig = sigma * np.clip(1.0 - ang / corner_deg, 0.12, 1.0) / step  # in samples
    K = int(np.ceil(3 * sig.max()))
    offs = np.arange(-K, K + 1)
    idx = (np.arange(n)[:, None] + offs[None, :]) % n
    wts = np.exp(-0.5 * (offs[None, :] / sig[:, None]) ** 2)
    wts /= wts.sum(axis=1, keepdims=True)
    S = np.einsum("nk,nkd->nd", wts, P[idx])
    sm = Polygon(S).buffer(0)
    if isinstance(sm, MultiPolygon):
        sm = max(sm.geoms, key=lambda g: g.area)
    out = sm
    if guard > 0:
        # Push the whole smoothed outline out evenly by how far the raw outline still sticks
        # out of it (95th percentile, capped at `guard`). An even offset keeps the curve smooth,
        # where a union with the raw outline would bring the bumps back.
        from shapely.geometry import Point
        d = np.array([max(0.0, sm.exterior.distance(Point(q))) if not sm.contains(Point(q)) else 0.0
                      for q in P[::4]])
        push = float(min(guard, np.quantile(d, 0.95))) if len(d) else 0.0
        if push > 0.01:
            out = sm.buffer(push, quad_segs=12)
    if isinstance(out, MultiPolygon):
        out = max(out.geoms, key=lambda g: g.area)
    return Polygon(out.exterior.coords).simplify(0.03)


def local_radius(pts, px_per_mm=4.0, r_max=40.0):
    """For each outline point, the radius of the largest circle that fits inside the
    outline and touches that point: the local half-width of the tool there.

    For a round part lying flat (a handle, a shaft) that is also how high above the plate
    its silhouette edge sits, which is what the parallax correction needs.
    """
    import cv2
    pts = np.asarray(pts, float)
    x0, y0 = pts.min(0) - 2
    s = px_per_mm
    w, h = (np.ceil((pts.max(0) - pts.min(0) + 4) * s)).astype(int) + 1
    poly = ((pts - [x0, y0]) * s).round().astype(np.int32)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [poly], 255)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5) / s
    thick = np.zeros((h, w), np.float32)
    # thickness map: largest r such that the pixel lies in a disc of radius r inside the shape
    for r in np.arange(0.5, min(r_max, float(dt.max())) + 0.5, 0.5):
        centres = (dt >= r).astype(np.uint8)
        if not centres.any():
            break
        k = int(2 * r * s) | 1
        cover = cv2.dilate(centres, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k + 2, k + 2)))
        thick[cover > 0] = r
    ij = np.clip(((pts - [x0, y0]) * s).round().astype(int), 0, [w - 1, h - 1])
    # sample just inside the edge, where the map is defined
    big = cv2.dilate(thick, np.ones((5, 5), np.uint8))
    return big[ij[:, 1], ij[:, 0]]


def correct_parallax_variable(pts, cam, heights):
    """Like correct_parallax, but with a separate edge height for every outline point."""
    pts = np.asarray(pts, float)
    H = float(cam["height_mm"])
    hgt = np.clip(np.asarray(heights, float), 0, 0.9 * H)
    c = np.array([cam["x"], cam["y"]])
    moved = c + (pts - c) * ((H - hgt) / H)[:, None]
    poly = Polygon(pts).buffer(0)
    out = poly.intersection(Polygon(moved).buffer(0))
    if isinstance(out, MultiPolygon):
        out = max(out.geoms, key=lambda g: g.area)
    return out


def marker_zone(mid, pad=QUIET_MM):
    cx, cy = ALL_MARKERS[mid]
    h = MARKER_MM / 2 + pad
    return box(cx - h, cy - h, cx + h, cy + h)


# ---------------------------------------------------------------- geometry helpers
def rounded_rect(w, h, r, cx=0.0, cy=0.0):
    r = min(r, w / 2 - 1e-3, h / 2 - 1e-3)
    return box(cx - w / 2 + r, cy - h / 2 + r, cx + w / 2 - r, cy + h / 2 - r).buffer(r, quad_segs=16)


def polys_of(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]


def to_cross_section(geom):
    rings = []
    for p in polys_of(geom):
        p = orient(p, 1.0)  # CCW exterior, CW holes -> Positive fill rule
        rings.append(np.asarray(p.exterior.coords)[:-1])
        for hole in p.interiors:
            rings.append(np.asarray(hole.coords)[:-1])
    if not rings:
        return CrossSection()
    return CrossSection(rings, FillRule.Positive)


def extrude(geom, z0, z1):
    cs = to_cross_section(geom)
    if cs.is_empty():
        return Manifold()
    return cs.extrude(z1 - z0).translate((0, 0, z0))


def frustum(rr0, z0, rr1, z1):
    """Convex hull between two (shapely) convex outlines at heights z0 and z1."""
    pts = [(x, y, z0) for x, y in rr0.exterior.coords] + [(x, y, z1) for x, y in rr1.exterior.coords]
    return Manifold.hull_points(pts)


def text_geom(text, height, cx=0.0, cy=0.0, max_width=None, bold=True):
    """Shapely geometry of `text` with cap height ~`height`, centred at (cx, cy)."""
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    prop = FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    size = height / 0.73  # DejaVu cap height is ~0.73 em
    tp = TextPath((0, 0), text, size=size, prop=prop)
    polys = [np.asarray(p) for p in tp.to_polygons() if len(p) >= 3]
    if not polys:
        return Polygon()
    geom = None
    # even-odd composition handles glyph holes
    for p in polys:
        g = Polygon(p).buffer(0)
        geom = g if geom is None else geom.symmetric_difference(g)
    minx, miny, maxx, maxy = geom.bounds
    scale = 1.0
    if max_width and (maxx - minx) > max_width:
        scale = max_width / (maxx - minx)
    from shapely import affinity
    geom = affinity.translate(geom, -(minx + maxx) / 2, -(miny + maxy) / 2)
    geom = affinity.scale(geom, scale, scale, origin=(0, 0))
    return affinity.translate(geom, cx, cy)


def geom_patch(geom, **kw):
    """Matplotlib PathPatch for a shapely (multi)polygon, holes left transparent."""
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch
    verts, codes = [], []
    for p in polys_of(geom):
        for ring in [p.exterior, *p.interiors]:
            c = np.asarray(ring.coords)
            verts += c.tolist()
            codes += [Path.MOVETO] + [Path.LINETO] * (len(c) - 2) + [Path.CLOSEPOLY]
    if not verts:
        verts, codes = [(0, 0)], [Path.MOVETO]
    return PathPatch(Path(verts, codes), **kw)


# ---------------------------------------------------------------- output
def manifold_mesh(m):
    mesh = m.to_mesh()
    return np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts)


def write_stl(path, m):
    v, f = manifold_mesh(m)
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec = np.zeros(len(f), dt)
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as fh:
        fh.write(b"gridfinity-tool-bins".ljust(80, b" "))
        fh.write(np.uint32(len(f)).tobytes())
        fh.write(rec.tobytes())


def write_3mf(path, parts, object_name="bin"):
    """Write one object made of several parts, each pre-assigned to a filament.

    parts = [(name, manifold), ...] or [(name, manifold, filament), ...]; without a
    filament the first part gets filament 1 and every other part filament 2.

    The geometry is plain 3MF (one object whose components are the parts), which
    Bambu Studio, OrcaSlicer and PrusaSlicer load as one object with several parts.
    Metadata/model_settings.config carries the part names and filament numbers in
    the format Bambu Studio and OrcaSlicer read, so the second colour is already
    assigned when the file opens. Other slicers ignore that file.
    """
    objs, comps, cfg_parts = [], [], []
    oid = 0
    for k, part in enumerate(parts):
        name, m = part[0], part[1]
        filament = part[2] if len(part) > 2 else (1 if k == 0 else 2)
        if m.is_empty():
            continue
        oid += 1
        v, f = manifold_mesh(m)
        vs = "".join(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in v)
        ts = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in f)
        objs.append(f'<object id="{oid}" name="{name}" type="model"><mesh><vertices>{vs}</vertices>'
                    f'<triangles>{ts}</triangles></mesh></object>')
        comps.append(f'<component objectid="{oid}"/>')
        cfg_parts.append(f'  <part id="{oid}" subtype="normal_part">\n'
                         f'   <metadata key="name" value="{name}"/>\n'
                         f'   <metadata key="extruder" value="{int(filament)}"/>\n  </part>\n')
    aid = oid + 1
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n'
             '<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<resources>{"".join(objs)}<object id="{aid}" name="{object_name}" type="model">'
             f'<components>{"".join(comps)}</components></object></resources>'
             f'<build><item objectid="{aid}"/></build></model>')
    settings = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>\n'
                f' <object id="{aid}">\n  <metadata key="name" value="{object_name}"/>\n'
                '  <metadata key="extruder" value="1"/>\n'
                f'{"".join(cfg_parts)} </object>\n</config>\n')
    ct = ('<?xml version="1.0" encoding="UTF-8"?>\n'
          '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
          '<Default Extension="config" ContentType="text/xml"/>'
          '</Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)
        z.writestr("Metadata/model_settings.config", settings)


def safe_name(s):
    keep = "".join(ch if ch.isalnum() or ch in "-_ ." else "_" for ch in s).strip()
    return "_".join(keep.split()) or "part"


def ensure_dir(d):
    os.makedirs(d, exist_ok=True)
    return d
