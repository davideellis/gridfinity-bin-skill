---
name: gridfinity-tool-bins
description: Turn phone photos of hand tools into 3D-printable Gridfinity bins with tool-shaped pockets (shadow-board / foam-cutout style), two-colour for a Bambu X2D. Use whenever the user sends a photo of tools on their reference plate, asks for a Gridfinity bin, insert or holder for a specific tool, wants to organize a toolbox drawer with printed bins, or asks to (re)print the photo reference plate, even if they don't say "Gridfinity".
---

# Gridfinity tool bins from phone photos

The user photographs tools lying on a 3D-printed reference plate. You trace the
outlines at true scale, then generate a Gridfinity bin with a pocket for each tool
and send back a print-ready 3MF.

Pipeline: `make_plate.py` (one-time) → photo → `trace_tools.py` → `make_bin.py` → send files.

## The user's setup (their defaults)

- Printer: **Bambu Lab X2D** (256 × 256 mm bed, two nozzles; 235.5 mm usable width when a print uses both).
- Already has Gridfinity baseplates: make bins only, no baseplates.
- Bin defaults: **finger notch on**, **label text in the 2nd colour**, **pocket floor in the 2nd colour**,
  no stacking lip, no magnet holes. Clearance **1.0 mm** around each outline.
- Even spacing: on (`"balance": true`, the default). After the layout is packed, each tool is
  nudged (a few mm, up to 2°) so the gaps to the walls, the label strip and its neighbours come out
  even instead of crammed. The footprint never changes. Set `"balance": false` for the tight packing.
- Pocket depth: **ask per tool**. Layout: one tool per bin or several in one bin, as they ask.

Honour any change they ask for in a given request; these are only the defaults.

## Install (each new session)

```bash
pip install --break-system-packages -q opencv-python-headless shapely manifold3d numpy matplotlib pillow
```
(ArUco detection is in standard OpenCV ≥ 4.7.)

Scripts live in this skill's `scripts/` folder; call them by absolute path. Work in a
folder such as `./gridfinity/<bin-name>/` and send the user the results with your
file-sending tool.

## One-time: the reference plate

```bash
python scripts/make_plate.py --out plate --variant both
```
Produces, for each colour variant, `reference_plate_main_*.3mf` (200 × 200 × 2 mm, 206 mm with its dovetail tabs, leaving room for the X2D purge tower)
and `reference_plate_extension_*.3mf` (clips onto the right edge, for tools over ~190 mm; up to ~390 mm with it), plus STLs and a preview.

- **light**: white plate, black markers. Use for dark, painted or black-oxide tools.
- **dark**: black plate, white marker pads. Use for chrome, bright or light-coloured tools.

Printing tips to give the user: each 3MF opens in Bambu Studio as one object with two parts, `plate`
(filament 1) and `markers` (filament 2, pre-assigned), so the user only needs their base colour
in slot 1 and the contrast colour in slot 2. The markers are 0.6 mm flush inlays, so use 0.2 mm
layers or finer. Print the plate flat with no supports, and let it cool on the bed so it stays flat
(flatness matters more than anything else for accuracy).
Markers 16–21 are on the main plate and 24–29 on the extension. With both pieces in a photo, the
tracer fits each plate separately and joins them along the seam, because the two pieces rarely lie
in exactly one plane; `extension_pose` in trace.json reports how the extension sat, so the script knows which pieces are in a photo.

## Photo guide (send this to the user when needed, in your own words)

- Put the plate on a flat surface and lay the tools flat in the **open band between the front and back
  rows of marker squares**, at least 5 mm from every marker and the plate edge. If a tool touches a marker zone, its outline is cut off.
- Several tools per photo is fine, but keep them about 10 mm apart.
- Shoot **straight down from about 1 m with 2x–3x zoom**, so the plate fills most of the frame.
  Distance plus zoom keeps thick tools from looking bigger at the edges.
- Use soft, even light from above. Shadows that change width around the tool make the outline wavy.
  Two easy fixes: diffuse daylight, or the phone's flash, which throws the tool's shadow straight
  down behind the tool where the camera can't see it.
- Send the **original photo** (not a screenshot). The lens info in the file improves the parallax correction.

## Hard-to-see tools

- **Clear / transparent handles** (Xcelite-style acrylic): add `--edges` to the trace. It closes the
  handle's faint outline into a shape and keeps it only if it joins a part found by colour (shaft,
  ferrule). Check the preview: occasional small bumps from the plate's printed lines just make the
  pocket a touch roomier.
- **Thin wire** (pick hooks, needle tips): add `--wires --min-feature 0.6`. It follows dark wire out
  from the tool, ignores the plate's faint printed lines, and then grows each tip outward (up to
  `--tip-reach`, 10 mm) through thin bits that are brighter or greyer than the plate, which catches
  polished tips that flash in the light. Very glary hooks can still be missed. Check that every hook tip is inside the green line, because a pocket without room for a
  bent hook won't let the tool sit down.
- **Best fix for shiny steel on the white plate:** lay a sheet of thin black paper or card on the
  plate's open area (markers uncovered), put the tools on it, and retake. The script measures the
  background from the plate area, so steel then shows up bright against black. The dark plate
  works the same way.

## Per-request workflow

1. **Get the photo(s) and the tool facts.** For each tool you need: a name (used for the label),
   the **pocket depth**, the tool's **thickness** (calipers, at its thickest point while lying flat), and
   whether its sides are **flat** (wrenches, flat bars, hex keys, chisels) or **round**
   (screwdriver handles, pliers grips, punches). Ask for all of it in one short message.
   Suggest a depth if they're unsure: about the tool's thickness puts its top flush with the bin.
   The finger notch is cut full-depth, so a deep pocket is still easy to get the tool out of.
   Infer flat or round from the tool type yourself and only ask when it's unclear.
2. **Trace.**
   ```bash
   python scripts/trace_tools.py PHOTO.jpg --out trace_1
   ```
   Open `trace_1/trace_preview.png` and look at it. Check that every tool has exactly one green
   outline that hugs the tool, with no shadow or reflection included and no tool merged with another.
   Then read the warnings in `trace.json`:
   - *touches a marker area or the plate edge*: ask for a retake with the tool moved, or with the extension attached.
   - *no lens info*: phone apps often strip it when a photo is sent in chat, so expect this. Ask which zoom they used and rerun with `--f35` (1x ≈ 24–26, 2x ≈ 48–52,
     3x ≈ 77, 5x ≈ 120). Until then, `make_bin.py` halves the parallax correction, which errs loose.
   - *low resolution*, *low contrast*, *marker fit error*: explain the fix (full-res photo, other
     plate colour, flatter plate or less glare).
   Tool ids are numbered largest-area first. Match them to the user's tool names from the preview
   (lengths are printed beside each id), and confirm with the user if the mapping isn't obvious.
   Send the preview to the user when something looks off, or on their first few runs, so they learn what a good photo looks like.
3. **Configure the bin.** Write `bin.json` next to the trace folder:
   ```json
   {"name": "wrenches-10-14", "label": "Wrenches 10-14",
    "tools": [
      {"trace": "trace_1/trace.json", "id": 0, "name": "14 mm", "depth": 6, "thickness": 6, "shape": "flat"},
      {"trace": "trace_1/trace.json", "id": 1, "name": "13 mm", "depth": 6, "thickness": 6, "shape": "flat"}
    ]}
   ```
   Optional keys: `"clearance"` (default 1.0), `"two_color"` (true), `"label_text"` (true; or
   `"label": ""` for no text), `"finger_notch"` (true; or per tool `"notch": false`),
   `"units": [x, y]` to force a footprint, `"height_units"` or `"height_mm"` to force a height,
   `"rotate"` per tool (degrees, added after auto-orientation), `"diagonal": true` with `"split": true` (one-piece print for a
   7-unit-long bin: turned 45° on the bed, outer corners trimmed to fit), `"true_length_mm"` per tool (measured length: scales the
   outline, best fix for thick tools), `"edge_height"` per tool (about half the thickness, same idea without a length),
   `"steps": [{"side": "-x", "length": 60, "depth": 14}]` per tool (raised floor under a thinner end that is centred
   in the body: depth = pocket depth - (body - end thickness)/2, plus ~0.5), `"flip": true` per tool (mirror the pocket, to store the tool
   other side up from the photo, e.g. logo showing), `"max_units"`,
   `"split": true` for tools longer than one printable bin (about 245 mm): the bin is laid out as
   one long bin, then cut at grid lines into pieces that each fit the bed (`<name>_partNofM.3mf`).
   The pieces sit side by side on the baseplate and the pockets run straight across the joint.
   `"layout": "nest"` for sets with a fat end and a thin end (screwdrivers, files, punches): tools
   alternate end for end and slide together so each handle sits beside a neighbour's shaft. It tries
   every order and keeps the narrowest. In nest mode the finger notch moves to the handle end
   (`"notch_position": "end"`), and with `"label_place": "auto"` the label moves into a free spot
   when a label strip would cost a whole extra unit. Screwdriver handles usually stand well above the
   bin top, so `"finger_notch": false` is fine for them and nests tighter.
   Nest and split combine: a nested set too long for the bed is cut into pieces like any split bin
   (the free-spot label stays on one piece). `"orient": "vertical"` only turns the preview so the long
   axis runs top to bottom, the way the user will lay it in the drawer.
   `"smooth"` (default 4.0 mm; also per tool). Smoothing removes the photo's waviness after the
   parallax step while keeping jaw tips and handle ends sharp. At 4 the tool sticks out of the smoothed
   outline by at most about 0.2 mm, well inside the clearance. Use 5–6 for smoother but looser curves,
   or 2–3 when fine detail matters.
   Shiny pliers and cutters often trace with bites, holes or pinched necks at the jaws and pivot.
   Two per-tool clean-ups fix that without retaking the photo: `"fill_head_mm": N` closes dents
   and gaps narrower than about 10 mm (`"fill_radius"`, default 5) along the first N mm of the
   solid end (the jaws, up to just past the pivot), keeping the taper; `"open_mm": 4` trims thin
   spurs (glare, stamped lettering) but never cuts the tool apart. `"mirror_head_mm": N` rebuilds the
   first N mm of a symmetric head (smooth long-nose jaws, through the joint) from its cleaner half,
   mirrored, when glare put bumps on one side only (`"mirror_keep": "+y"/"-y"` to pick the half). In nest mode an end scoop that
   would float between two plier handles moves to the tip of the longer handle.
   Tools from different photos can share one bin: point each at its own trace file.
4. **Build.**
   ```bash
   python scripts/make_bin.py bin.json --out out [--fit-test]
   ```
   Tools are laid lengthwise with their heavier end (handle, head) to the right, so sets line up,
   and straightened on their centreline (not the box around them, which a lopsided handle skews by
   a few degrees).
   The script picks the smallest footprint that fits (trying both orientations) and the shortest
   whole 7 mm height that leaves 1.2 mm of floor under the deepest pocket. It writes:
   - `<name>.3mf`: one object made of two parts, `bin` and `accent` (pocket floors plus label text)
   - `<name>_bin.stl` and `<name>_accent.stl` (fallback)
   - `<name>_preview.png` (top view) and `<name>_summary.json`
   - with `--fit-test`: `fit_test_<tool>.stl`, a 1.6 mm-thick ring around each pocket
     outline that prints in minutes for checking fit before printing the full bin

   Offer `--fit-test` the first time a tool type is done, or whenever the user worries about fit.
   Look at the preview before sending: check that labels fit and pockets don't crowd the walls.
5. **Send** the 3MF and the preview, with a one-line summary: footprint (e.g. 2×5 units), height,
   and which part is which colour. Mention any notes from the summary.

### Bambu Studio notes for the user
- The 3MF opens as one object with two parts: `bin` on filament 1 and `accent` on filament 2.
  The 3MF already assigns these, so normally nothing needs changing. The accent is a flush inlay, so
  if both parts show the same colour, the second filament simply wasn't applied.
- If the parts come in unassigned (an older Studio, or another slicer): expand the object in the
  object list, right-click the `accent` (or `markers`) part, and choose Change filament → 2.
- Fallback: drag both STLs (`_bin` and `_accent`) in together and answer **Yes** to "load as a
  single object with multiple parts", then set the accent part to filament 2.
- No supports needed. A sparse infill of about 10–15 % is fine: bins are mostly solid, so the infill saves a lot of filament.
- The bin's base plugs into their existing baseplates. With no stacking lip, the top is flat.

## Plain bins

For things that should just sit loose in an open bin (blades, small parts), skip the pockets:
`{"name": ..., "plain": {"fit_mm": [length, width], "height_units": 4}}` sizes an open bin around
the given footprint (use `"units": [x, y]` to set it directly). It has 1.6 mm walls and a 1.2 mm floor
above the base. Measure the footprint from a trace (`length_mm` and `width_mm` in trace.json).

A plain well can also sit inside a shadow bin next to the shaped pockets. Add it as a tool entry
with no trace: `{"name": "Snap-off knives", "box_mm": [length, width], "depth": 14}`. It's a
rounded rectangle with no clearance added (include your own margin in box_mm), and it gets a
finger scoop like the other pockets.

## Wrench racks (wrenches on edge, leaning, with size labels)

For combination wrenches, a rack packs far tighter than shadow pockets and is quicker to grab
from: `scripts/wrench_rack.py rack.json --out DIR`. Each wrench stands on its edge leaning back
at one angle, resting on the one behind it; the floor has a small sawtooth notch under each
bottom edge and the back wall slopes at the same angle. Spacing is (thickness + clearance) /
sin(angle), so steep is tight. The angle is the steepest (65 deg max) that keeps the widest
wrench under the drawer clearance, so ask for the drawer height (top of baseplate to the
drawer above) and pass it as `"max_top_mm"`. Size numbers print in the second colour on a strip
at one end, beside each wrench. The front wall is cut down so the front wrenches are easy to pinch.

At 48 deg and steeper each wrench gets its own slot: thin dividers at the same lean, rising to about
half the height of the wrench in front, stop wrenches tipping when the drawer slams (a free-leaning
wrench at 65 deg tips at about 0.5 g). Flatter racks lean freely; they need well over 1 g to tip.
`"angle": deg` forces one lean for every rack in a drawer (the widest wrench sets the limit).
`"end_grips": true` prints only two short holders, one under the aligned end (with the labels)
and one as far out as still sits under the shortest wrench; the wrenches bridge the squares
between them. About a third less plastic, same footprint. A group whose longest wrench would
not balance on the two holders (lengths too spread, or all short) stays one whole rack.
End holders get a keeper by default (`"keeper": false` to drop it): the front comes back to full
height with a lip that leans back over the front wrench at 45 deg (parallel on steep racks), so a
slam can't throw the stack out; wrenches still drop straight in, and the front stays open
between the holders for grabbing.
Tell the user to set racks in the drawer with the wrenches running front to back, so drawer
movement pushes them along their length against the end walls, never over.
Draft options: `"grip": true` cuts a spring tongue (two slits) into each divider tall enough to flex,
with a ridge that reaches 0.3 mm past the wrench behind it (needs real thicknesses to be right;
PETG springs better than PLA). `"overhang_mm": N` opens the -x end so the longest wrenches stick
out up to N mm (never more than 35 % of their length): a shorter rack, but the overhang needs free
space, like the leftover gap at a drawer wall; set an overhang rack with the wrenches running side
to side so drawer movement can't slide them out of the open end.

```json
{"name": "wrenches-4-12", "max_top_mm": 30,
 "wrenches": [{"size": "4", "length": 80}, {"size": "10", "length": 142, "width": 21, "thickness": 7}]}
```
List wrenches front to back, small first. Length comes from a trace (`length_mm`); width (open
end) and thickness are estimated from the size when not given (width 2.05 x size + 1, thickness
3 + 0.37 x size, generous for Craftsman-style combination wrenches). Thickness matters most:
the spacing adds up, so ask for caliper readings of the box end on a few sizes when the user can,
and offer a small rack as a test print first. Group by size so one wide wrench doesn't flatten a
whole rack; try groupings and keep the one with the fewest squares. Racks longer than the bed
are cut into pieces at grid lines like split bins. Defaults: clearance 1.2, 3 units tall.

**Handle rail (the user's preferred wrench style).** `scripts/wrench_rail.py rail.json --out DIR`
holds each wrench by its handle, like a wrench rail in a tool chest: a 1-square label holder just
past the aligned box ends, with each size printed on top in front of its own slot, and far holders
that step out row by row under each row's handles, as far out as the shortest wrench in that row
allows. Heads hang clear of the baseplate between and beyond the holders (they get pockets where
they pass over one). The angle is the one that needs the fewest rows; slots are spaced for the
heads plus a visible label strip. Handle size is estimated (half the open-end width, 0.7 of the
box thickness) unless `handle_width` / `handle_thickness` are given per wrench. The script slides
the wrenches along the grid to land both holders on every handle; if a wrench is too short for a
second holder it must balance on the label holder, otherwise it says to split it off. Pieces:
`_label-holder` (two-colour) and `_far-holder-N`. For short wrenches whose handles don't reach across
two squares, set `"single_holder": true`: one holder, one square wide, under every wrench's balance
point (summary: `balance_margin_mm`). The user wants this for full-length 9 mm and smaller.
Offset (bent) wrenches: ask for a second photo of them standing on edge, trace the side outline
(chrome breaks the auto trace: read the points off the rectified image) and give `profile`,
`straight`, `end_widths` and `shift` per wrench (see the script header); allow `max_angle` 86.
Neighbours nest by their real profiles, and adjacent holders merge into one 2-wide piece.
Wrenches with very wide heads (adjustables, over ~40 mm) don't gain from the rail in a 35 mm drawer:
lay them flat in a normal pocket bin, and fill the jaw gap in the outline so any jaw setting fits.
Don't use one holder for long, heavy wrenches: the user's 11/16-7/8 (217-259 mm) fell out of a single
holder despite a 20 mm balance margin on paper. Give anything over about 200 mm two holders. An already printed single
holder can stay: its slots run straight through, so add a far holder built with the same positions.
One very big tool lying flat (a 375 mm adjustable, a pry bar): `scripts/tool_cradle.py cradle.json --out DIR`
makes two small blocks cut to the traced outline, one at the head flare and one closed around the
handle end, instead of a full-length tray (needs handle and head thickness, e.g. from an edge photo).
User's measured handle thickness: full-length 12-20 = 6.5, 10-11 = 5.5, 4-9 = 4; stubbies 10-14 = 5,
8-9 = 4, 7 and smaller = 3.5.

**Slot style (stepped end blocks).** With `"end_grips": true, "stagger": true` the rack becomes a
1-square label column under the aligned ends plus small end blocks that step out row by row,
each sitting under its own row's shortest wrench (like a wrench rail). Blocks in neighbouring rows
that land in the same column merge into one bin; the keeper lip goes on the front-row pieces.
The corner past the short wrenches stays empty for other bins, and the summary reports how many
squares nothing covers. Use it whenever a group's lengths spread too far for one far holder
(the plain end-holder mode falls back to a full rack then). Files: `_near-holder` and `_far-holder-N`.

## Arranging tools by hand

When the user describes a specific arrangement ("knives below the other three"), use
`"layout": "manual"` with `"units": [x, y]`, and give each tool `"place": {"rot": deg, "dx": mm, "dy": mm}`.
The place applies to the tool as loaded: long axis along x, heavy end to the right, side notch on +y,
centred on the origin. Add `"mirror": true` to lay a tool on its other face (its outline mirrored);
flipping one of two tools over often lets their wide parts dodge each other and saves a unit. A
manual layout has no label strip: the text goes in the largest free gap. The bin centre is (0, 0),
the walls sit 2.5 mm inside the outer edge. Get each tool's foot bounds from `load_tool` first and do the
arithmetic. The script refuses tools that cross a wall or sit closer than 2 mm to each other.
Combine this with `"edits"` to move a finger hole, for example to the end of a compartment.

## Fixing a bin after a test print

When the user reports a fit problem ("2 mm too narrow by the bolster", "slot 3 mm short at the tip",
"add finger holes"), rebuild from the same `bin.json` and add `"edits"` rather than re-tracing.
The layout is deterministic, so the rebuilt bin matches the printed one apart from the edits.
Edits use the layout's own coordinates (mm, origin at the bin centre, x along the layout's length
before any preview turn). To find positions, load the tools with `make_bin.load_tool` and
`plan_nested`/`plan_layout`, then read off pocket widths along x:

- `{"op": "add", "tool": name, "polygon": [[x, y], ...], "hull": true, "round": 0.5}` adds area to a
  pocket. Use it to widen a section (keep it centred on the tool's axis) and to fill a stray plastic tab.
- `{"op": "extend", "tool": name, "end": "-x" | "+x", "by": 3}` lengthens a tip by sweeping its last 12 mm.
- `{"op": "finger_hole", "tool": name, "at": [x, y], "r": 10}` adds a round scoop at pocket depth.

For a split bin, `"only_pieces": [1]` writes only the pieces being reprinted. The script stops if
an edit comes within 1 mm of a piece that isn't being reprinted, so the joint still matches the
old half. Before sending, check that the seam end of the new piece matches the old one: slice both
meshes 0.5 mm in from the seam face and compare the areas.

Save each bin's `bin.json` and its trace files in the repo under `bins/<name>/`, so later fixes start
from the exact layout that was printed.

## Size limits and splitting

- Single colour: up to 6 × 6 units. Two colour: 5 units in X (dual-nozzle width) × 6 in Y.
  The planner tries both orientations before giving up.
- If tools don't fit, the script stops with an error. Suggest splitting the tools into two bins, making
  that bin single-colour (`"two_color": false`), or for one over-long tool, `"split": true`.

## How accurate is it (if the user asks)

The plate's printed markers give true scale. Marker fit is typically about 0.1 mm, and the script
corrects perspective and camera tilt. The main remaining error is parallax: the top of a thick tool
looks bigger than its base.
`make_bin.py` removes it using the camera height worked out from the photo and the tool's
thickness. `shape: flat` corrects every edge for the full thickness. `round` corrects each edge for the
local half-width of the tool at that spot (capped at half the stated thickness), so a fat handle gets a
big correction and its thin shaft almost none. That makes `round` right for screwdrivers, punches and grips. It only ever
shrinks the sides facing away from the camera, so an outline errs loose, never tight. In synthetic tests the
corrected outlines came out 0.2 mm larger than true on average (1.0 mm clearance is added on top).
Real photos add some error from lighting and lens. Hence the fit test.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "found 0/1 markers" | Plate not fully in frame, motion blur, glare on markers, or the photo is a heavily compressed screenshot |
| Pocket edges look wavy | Raise `"smooth"` in bin.json (5–6), and retake with flash or diffuse light |
| Outline includes a shadow | On the light plate a shadow filter runs by default and picks its own strength (`shadow_ratio` in trace.json: 0.5 strict … 0.8 loose; it loosens automatically when a strict setting would break a flash-lit steel tool into pieces). If a grey band still hugs one side, rerun with `--shadow-ratio 0.42`; if bright steel edges get cut off, use 0.7. A flash photo avoids the problem. |
| Bright steel jaws cut off on the light plate (outline stops at the pivot) | Rerun trace with `--shadow-ratio 0.9`; the automatic shadow filter can mistake light steel for shadow. Check the length against the tool |
| Shiny tool partly missing | Use the dark plate; avoid direct light reflecting off the chrome |
| Pocket too tight | Increase `"clearance"` (1.3–1.5) or switch the tool to `"shape": "round"` |
| Pocket too loose | Decrease clearance (0.6–0.8); check the photo was from ~1 m with zoom |
| Wrong tool matched | Tool ids are by area; re-check `trace_preview.png` labels |
