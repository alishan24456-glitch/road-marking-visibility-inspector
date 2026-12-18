# Road Marking Visibility Inspector

Lane-marking condition scoring from one forward road view —
coverage, continuity and edge density per marking zone, with
a CLEAR / FADED / POOR board. Pure OpenCV/NumPy pixels, no
model file.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)

## What it does

- **Marking zones** — configurable polygons over the lane
  lines (`--zones "LEFT:x,y;x,y;...|CENTRE:...|RIGHT:..."`
  in the 1280×720 working frame; the defaults suit the demo
  footage: yellow left edge line, white centre dashes, white
  right edge line).
- **Marking pixels are found relative to the road surface**,
  not by fixed brightness: inside each zone the median value
  is the asphalt level, and a pixel counts as marking when
  it is clearly brighter than that median with low
  saturation (white paint) or carries the warm hue and
  saturation of yellow paint. On the demo footage the paint
  reads value ~110–127 against asphalt ~55–70, which a fixed
  "bright white" threshold would miss entirely.
- **Per zone**, smoothed over ~2.5 s: **coverage** (% of zone
  pixels reading as marking), **continuity** (% of
  horizontal far-to-near bands containing marking — a worn
  line breaks into empty bands) and Canny **edge density**.
- **Grade** per zone (2 s persistence; first grade after a
  2 s warm-up): **CLEAR** coverage ≥ 3% and continuity
  ≥ 40%; **FADED** coverage ≥ 1.2%; **POOR** below that.
  The road grade is the worst zone. Marking pixels are
  tinted on the video, with a live board, a timestamped
  event log and an end-of-run summary.

Typical use: a dashcam or survey-vehicle camera that flags
"this stretch of line looks faded — inspect it" for a road
maintenance crew, between formal surveys.

## Demo (honest note)

The demo video is this code running in **real mode** on
fresh free-licence stock footage (Mixkit 44655, "Speedy
point-of-view tour of a highway" — 19.6 s looped to 30 s,
downloaded for this build and never used by any earlier
project). Result: 900 frames, 300 analysis rounds. LEFT
(yellow edge) **CLEAR** the whole run (final coverage 6.2%,
continuity 86%); RIGHT (white edge) **CLEAR** the whole run
(9.5%, 99%); CENTRE (dashes) **FADED ↔ CLEAR** — FADED
16.7 s, CLEAR 11.3 s, coverage swinging 0.2–5.9% as dash
gaps pass and the road bends the dashes out of the straight
zone. Road grade **CLEAR** at the end, no POOR zone — the
honest result on a well-marked highway. Frames were
inspected at 6 s and 20 s.

Degradation was verified in **simulation mode only**
(rendered road, same relative-brightness logic judged from
pixels): 42 s — the right edge line fades → FADED at
22.3 s → POOR at 26.8 s (coverage 0.5%) → repainted →
CLEAR at 34.6 s; left and centre stayed CLEAR throughout.
The simulation is an internal logic check, never presented
as the demo.

## Honest limits

- This is **relative visibility in one view, not a
  retroreflectivity measurement** and not a road-safety
  certification. It cannot tell worn paint from dirt, wet
  asphalt, shadow, or a line hidden by a vehicle.
- Zones must sit on the lines for the camera in use; a
  different mounting angle needs new polygons, and on a
  bending road the lines drift out of straight zones (that
  is part of why CENTRE reads FADED in the demo).
- Bright non-marking pixels inside a zone count as marking
  — in the demo the orange road cones inside the LEFT zone
  tint as marking. Keep zones tight on the lines.
- Centre dashes are intermittent by design; their coverage
  rises and falls as dashes pass. The smoothing and band
  continuity keep that from reading as damage, but a dashed
  line will always score lower than a solid one.

## Run it

```bat
pip install -r requirements.txt
python road_marking_visibility_inspector.py --source pick
python road_marking_visibility_inspector.py
python road_marking_visibility_inspector.py --source 0
python road_marking_visibility_inspector.py --source road.mp4 --loop --out demo.mp4
python road_marking_visibility_inspector.py --simulate --duration 42 --out sim.mp4
```

Running with no arguments (or `--source pick`) opens a
file-picker dialog. Press **Q** to quit. Output video plus
`<output>_events.log` and `<output>_summary.txt` are written
next to the chosen output path.

## Author

Abdul Hanan — Computer Vision developer (Python, OpenCV, YOLO).
