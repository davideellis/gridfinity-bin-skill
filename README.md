# gridfinity-tool-bins

A Claude skill that turns phone photos of hand tools into 3D-printable
[Gridfinity](https://gridfinity.xyz) bins with tool-shaped pockets, the foam-cutout or shadow-board look.
It's set up for a Bambu Lab X2D: two-color bins with the pocket floors and label in the second filament.

## How it works

1. **Print the reference plate once** (`plates/`). It's a 200 × 200 mm plate with 3D-printed ArUco
   markers inlaid in a second color, plus an optional clip-on extension for tools up to about 390 mm.
   Use the light plate for dark tools and the dark plate for chrome or light tools.
2. **Photograph tools on it**, straight down. Flash helps: it hides shadows behind the tool.
3. **Send the photo to Claude** with the skill installed. Claude:
   - finds the markers and maps the photo to true millimetres, fitting each plate piece on its own and
     stitching them at the seam;
   - traces each tool (shadow filter on the light plate; optional modes for clear handles and thin wire hooks);
   - corrects parallax for thick tools using the camera position worked out from the photo;
   - smooths the outline while keeping corners sharp, straightens the tool on its centreline, and adds clearance;
   - lays the tools out, either in rows or nested end for end, splitting a bin that's too long for the bed
     into pieces;
   - writes a two-part 3MF (`bin` + `accent`) with the filaments already assigned, plus STLs, a preview and
     optional fit-test rings.

## Layout

```
gridfinity-tool-bins/      the skill (SKILL.md + scripts/); this folder is what gets packaged
  scripts/make_plate.py    reference plate generator
  scripts/trace_tools.py   photo -> outlines (trace.json + trace_preview.png)
  scripts/make_bin.py      outlines -> Gridfinity bin (3MF/STL/preview)
  scripts/common.py        shared geometry, Gridfinity constants, 3MF writer
plates/                    prebuilt reference plates (light/dark, main/extension)
tests/                     synthetic photo renderer + accuracy check
tools/package_skill.py     builds dist/gridfinity-tool-bins.skill
```

## Use without Claude

```bash
pip install opencv-python-headless shapely manifold3d numpy matplotlib pillow
python gridfinity-tool-bins/scripts/trace_tools.py photo.jpg --out trace_1
# write bin.json (see SKILL.md for the format), then:
python gridfinity-tool-bins/scripts/make_bin.py bin.json --out out --fit-test
```

## Development

```bash
pip install trimesh            # used by the tests only
tests/run_tests.sh             # synthetic accuracy + watertight mesh checks
python tools/package_skill.py  # -> dist/gridfinity-tool-bins.skill to upload as a Claude skill
```
