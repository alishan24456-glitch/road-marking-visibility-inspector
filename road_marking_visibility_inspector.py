#!/usr/bin/env python3
"""
Road marking visibility inspector -- lane-marking condition
scoring from one forward road view, with a CLEAR / FADED /
POOR board per marking zone.

What it does (pure OpenCV/NumPy pixels, no model file):
    * Marking zones -- configurable polygons over the lane
      lines (--zones "LEFT:x,y;x,y;...|CENTRE:...|RIGHT:..."
      in the 1280x720 working frame; the defaults suit the
      demo footage: yellow left edge line, white centre
      dashes, white right edge line).
    * Marking pixels are found RELATIVE to the road surface,
      not by a fixed brightness: inside each zone the median
      value is the asphalt level, and a pixel counts as
      marking when it is clearly brighter than that median
      with low saturation (white paint) or carries the warm
      hue + saturation of yellow paint. That keeps the score
      usable as daylight changes, within limits below.
    * Per zone, smoothed over time:
          coverage    % of zone pixels that read as marking
          continuity  % of horizontal bands (far to near)
                      containing marking -- a worn line breaks
                      into bands with nothing in them
          edge        Canny edge density % (paint borders)
    * Grade per zone (2 s persistence on changes):
          CLEAR  coverage >= 3.0% and continuity >= 40%
          FADED  coverage >= 1.2%
          POOR   below that
      The road grade is the worst zone. Live board, marking
      overlay tinted on the video, timestamped event log and
      an end-of-run summary next to the output video.

Honest limits -- read before trusting a grade:
    * This is RELATIVE VISIBILITY IN ONE VIEW, not a
      retroreflectivity measurement and not a road-safety
      certification. It cannot tell worn paint from dirt,
      wet asphalt, shadow or a line hidden by a vehicle.
    * Zones must sit on the lines for the camera in use; a
      different mounting angle needs new polygons. Centre
      dashes are intermittent by design, so their coverage
      rises and falls as dashes pass -- the smoothing and
      the continuity band test are what keep that honest.
    * Bright non-marking pixels inside a zone (signs, vehicle
      bodies, pale concrete) count as marking. Keep zones
      tight on the lines.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (rendered road: the right edge
                line fades out and later is repainted, the
                left line stays, centre dashes scroll -- fed
                through the SAME relative-brightness logic,
                judged only from rendered pixels; it never
                reads the simulation's ground truth. Internal
                logic check only, never a demo.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python road_marking_visibility_inspector.py --source pick
    python road_marking_visibility_inspector.py
    python road_marking_visibility_inspector.py --source 0
    python road_marking_visibility_inspector.py --source road.mp4 --loop --out demo.mp4
    python road_marking_visibility_inspector.py --simulate --duration 42 --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.

Author: Abdul Hanan
"""

import argparse
import os
import sys

import cv2
import numpy as np

WORK_W, WORK_H = 1280, 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
CANVAS_H = VIDEO_H + STRIP_H
GRADE_COLOURS = {"CLEAR": (60, 200, 60), "FADED": (0, 180, 255),
                 "POOR": (40, 40, 230)}
GRADE_ORDER = {"CLEAR": 0, "FADED": 1, "POOR": 2}
# demo footage: yellow left edge, white centre dashes, white
# right edge, vanishing point near (640, 470)
DEFAULT_ZONES = (
    "LEFT:0,600;540,460;580,472;70,700"
    "|CENTRE:590,720;620,470;665,470;695,720"
    "|RIGHT:1050,720;690,470;760,470;1280,720")


def parse_zones(text):
    zones = {}
    for part in text.split("|"):
        name, coords = part.split(":", 1)
        pts = [tuple(int(v) for v in p.split(","))
               for p in coords.split(";")]
        zones[name.strip()] = np.array(pts, np.int32)
    return zones


def zone_signals(frame, zones):
    """Per-zone (coverage %, continuity %, edge %, mask)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(grey, 60, 160) > 0
    h = hsv[:, :, 0].astype(int)
    s = hsv[:, :, 1].astype(int)
    v = hsv[:, :, 2].astype(int)
    out = {}
    for name, poly in zones.items():
        mask = np.zeros((WORK_H, WORK_W), np.uint8)
        cv2.fillPoly(mask, [poly], 1)
        m = mask > 0
        med = float(np.median(v[m])) if m.any() else 0.0
        white = (s < 85) & (v > max(90.0, med + 30.0))
        yellow = ((h >= 14) & (h <= 36) & (s > 75)
                  & (v > max(75.0, med + 15.0)))
        mark = (white | yellow) & m
        coverage = 100.0 * float(mark.sum()) / max(1, int(m.sum()))
        bands = hit = 0
        for y0 in range(480, WORK_H, 40):
            bm = m[y0:y0 + 40]
            if bm.sum() < 200:
                continue
            bands += 1
            if 100.0 * float(mark[y0:y0 + 40].sum()) / bm.sum() > 1.0:
                hit += 1
        continuity = 100.0 * hit / bands if bands else 0.0
        edge = 100.0 * float(edges[m].mean()) if m.any() else 0.0
        out[name] = (coverage, continuity, edge, mark)
    return out


class ZoneState:
    def __init__(self):
        self.ema = None            # (coverage, continuity, edge)
        self.grade = None
        self.pending = None
        self.pending_since = 0.0
        self.time_in_grade = {g: 0.0 for g in GRADE_COLOURS}
        self.min_coverage = None
        self.max_coverage = 0.0

    @staticmethod
    def raw_grade(cov, cont):
        if cov >= 3.0 and cont >= 40.0:
            return "CLEAR"
        if cov >= 1.2:
            return "FADED"
        return "POOR"

    def update(self, name, signals, t, dt, events):
        cov, cont, edge, _ = signals
        if self.ema is None:
            self.ema = (cov, cont, edge)
        else:
            a = 0.04               # ~2.5 s smoothing at 10 rounds/s;
            # centre dashes are intermittent, so a short
            # window would grade every dash gap POOR
            self.ema = tuple((1 - a) * e + a * x
                             for e, x in zip(self.ema,
                                             (cov, cont, edge)))
        ec, ect, _ = self.ema
        self.min_coverage = (ec if self.min_coverage is None
                             else min(self.min_coverage, ec))
        self.max_coverage = max(self.max_coverage, ec)
        g = self.raw_grade(ec, ect)
        if self.grade is None and t < 2.0:
            return          # warm-up: let the smoothing settle
                            # before the first grade is shown
        if self.grade is None:
            self.grade = g
            events.append((t, f"zone {name} initial grade {g} "
                              f"(coverage {ec:.1f}%, continuity "
                              f"{ect:.0f}%)"))
        elif g != self.grade:
            if self.pending != g:
                self.pending, self.pending_since = g, t
            elif t - self.pending_since >= 2.0:
                events.append((t, f"zone {name} {self.grade} -> {g} "
                                  f"(coverage {ec:.1f}%, "
                                  f"continuity {ect:.0f}%)"))
                self.grade, self.pending = g, None
        else:
            self.pending = None
        self.time_in_grade[self.grade] += dt


def render_sim(t):
    """Rendered road; RIGHT line fades, then is repainted.
    Pixels only -- the inspector reads the same image."""
    img = np.zeros((WORK_H, WORK_W, 3), np.uint8)
    img[:470] = (200, 170, 120)                    # sky
    img[470:] = (70, 120, 70)                      # verges
    road = np.array([(0, 720), (540, 470), (760, 470),
                     (1280, 720)], np.int32)
    cv2.fillPoly(img, [road], (58, 56, 54))        # asphalt

    def ramp(t, t0, t1, a, b):
        if t <= t0:
            return a
        if t >= t1:
            return b
        return a + (b - a) * (t - t0) / (t1 - t0)

    # right-line paint strength: full -> worn -> repainted
    strength = ramp(t, 30, 38, ramp(t, 8, 20, 1.0, 0.04), 1.0)
    asphalt = np.array([58, 56, 54], float)
    paint = np.array([225, 228, 230], float)
    right_col = tuple(int(c) for c in
                      asphalt + strength * (paint - asphalt))
    # left yellow edge (always maintained)
    cv2.line(img, (20, 700), (552, 472), (30, 190, 220), 16)
    # right white edge (fades)
    cv2.line(img, (1260, 700), (712, 472), right_col, 16)
    # centre dashes scrolling toward the camera
    for k in range(9):
        frac = ((k / 9.0) + (t * 0.22)) % 1.0
        y = int(472 + frac * frac * 248)
        half = int(3 + frac * 14)
        length = int(6 + frac * 46)
        cv2.rectangle(img, (640 - half, y - length),
                      (640 + half, y), (225, 228, 230), -1)
    cv2.putText(img, "SIMULATION - internal logic check only",
                (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (40, 40, 40), 2)
    cv2.putText(img, "LEFT maintained   CENTRE dashes   "
                     "RIGHT fades then repainted",
                (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (40, 40, 40), 1)
    return img


def draw_canvas(frame, zones, states, marks, t, title):
    canvas = np.full((CANVAS_H, WORK_W, 3), (28, 28, 28), np.uint8)
    view = frame.copy()
    for name, mark in marks.items():
        col = GRADE_COLOURS.get(states[name].grade, (200, 200, 200))
        view[mark] = (0.45 * view[mark]
                      + 0.55 * np.array(col)).astype(np.uint8)
    small = cv2.resize(view, (VIDEO_W, VIDEO_H))
    sx, sy = VIDEO_W / WORK_W, VIDEO_H / WORK_H
    for name, poly in zones.items():
        st = states[name]
        col = GRADE_COLOURS.get(st.grade, (200, 200, 200))
        pts = (poly * np.array([sx, sy])).astype(np.int32)
        cv2.polylines(small, [pts], True, col, 2)
        cx, cy = pts.mean(axis=0).astype(int)
        label = f"{name} {st.grade or '...'}"
        lx = int(min(max(cx - 70, 4), VIDEO_W - 230))
        ly = int(min(max(cy - 14, 30), VIDEO_H - 40))
        cv2.rectangle(small, (lx, ly), (lx + 16 + 10 * len(label), ly + 28),
                      (20, 20, 20), -1)
        cv2.putText(small, label, (lx + 6, ly + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, col, 2)
    canvas[:VIDEO_H, :VIDEO_W] = small
    px = VIDEO_W + 14
    cv2.putText(canvas, "ROAD MARKINGS", (px, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    cv2.putText(canvas, f"t = {t:5.1f} s", (px, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
    y = 104
    worst = "CLEAR"
    for name in zones:
        st = states[name]
        if GRADE_ORDER.get(st.grade, 0) > GRADE_ORDER[worst]:
            worst = st.grade
        col = GRADE_COLOURS.get(st.grade, (200, 200, 200))
        cv2.putText(canvas, f"{name}  {st.grade or '...'}",
                    (px, y), cv2.FONT_HERSHEY_SIMPLEX, 0.64, col, 2)
        cov, cont, edge = st.ema or (0.0, 0.0, 0.0)
        cv2.putText(canvas,
                    f"cover {cov:.1f}%  cont {cont:.0f}%  "
                    f"edge {edge:.1f}%",
                    (px, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (220, 220, 220), 1)
        w = int(260 * min(cov, 12.0) / 12.0)
        cv2.rectangle(canvas, (px, y + 36), (px + 260, y + 50),
                      (70, 70, 70), -1)
        if w > 0:
            cv2.rectangle(canvas, (px, y + 36), (px + w, y + 50),
                          col, -1)
        y += 84
    cv2.putText(canvas, f"ROAD {worst}", (px, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                GRADE_COLOURS[worst], 2)
    by = VIDEO_H + 34
    cv2.putText(canvas, title[:95], (16, by),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(canvas, "Relative visibility in one view - not a "
                        "retroreflectivity measurement or safety "
                        "certification.",
                (16, by + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    cv2.putText(canvas, "CLEAR cover>=3% + continuity>=40% | "
                        "FADED cover>=1.2% | POOR below",
                (16, by + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    if worst == "POOR":
        cv2.rectangle(canvas, (0, 0), (VIDEO_W, 44), (30, 30, 200), -1)
        cv2.putText(canvas, "POOR MARKING ZONE - INSPECT",
                    (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2)
    return canvas


def pick_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Choose a video",
        filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"),
                   ("All", "*.*")])
    root.destroy()
    return path or None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--source", default=None,
                    help="video path, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--zones", default=DEFAULT_ZONES,
                    help="'LEFT:x,y;x,y;...|CENTRE:...' polygons "
                         "in the 1280x720 frame")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()
    zones = parse_zones(args.zones)

    cap = None
    title = "Simulation (internal logic check only)"
    if not args.simulate:
        src = args.source
        if src is None or src == "pick":
            src = pick_file()
            if not src:
                print("No file chosen."); return 1
        cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
        if not cap.isOpened():
            print(f"Cannot open source: {src}"); return 1
        title = ("Road marking visibility inspector - "
                 f"{os.path.basename(str(src))}")

    states = {name: ZoneState() for name in zones}
    marks = {name: np.zeros((WORK_H, WORK_W), bool) for name in zones}
    events = []
    writer = cv2.VideoWriter(args.out,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (WORK_W, CANVAS_H))
    total_frames = int(args.duration * FPS)
    rounds = loops = 0
    i = -1
    for i in range(total_frames):
        t = i / FPS
        if args.simulate:
            frame = render_sim(t)
        else:
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loops += 1
                    events.append((t, f"video loop {loops} (source "
                                      f"restarted)"))
                    ok, frame = cap.read()
                if not ok:
                    break
            frame = cv2.resize(frame, (WORK_W, WORK_H))
        if i % 3 == 0:
            rounds += 1
            signals = zone_signals(frame, zones)
            for name in zones:
                states[name].update(name, signals[name], t,
                                    3.0 / FPS, events)
                marks[name] = signals[name][3]
        canvas = draw_canvas(frame, zones, states, marks, t, title)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Road Marking Visibility Inspector", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    writer.release()
    if cap:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    base = os.path.splitext(args.out)[0]
    with open(base + "_events.log", "w") as f:
        for t, msg in events:
            f.write(f"[{t:7.2f}s] {msg}\n")
    lines = [f"frames written: {i + 1}",
             f"analysis rounds: {rounds}",
             f"video loops: {loops}"]
    worst = "CLEAR"
    for name in zones:
        st = states[name]
        if GRADE_ORDER.get(st.grade, 0) > GRADE_ORDER[worst]:
            worst = st.grade
        cov, cont, edge = st.ema or (0.0, 0.0, 0.0)
        lines.append(
            f"zone {name}: final {st.grade} coverage {cov:.1f}% "
            f"(min {st.min_coverage or 0:.1f}%, max "
            f"{st.max_coverage:.1f}%) continuity {cont:.0f}% "
            f"edge {edge:.1f}%, time " + ", ".join(
                f"{k} {v:.1f}s"
                for k, v in st.time_in_grade.items()))
    lines.append(f"road grade (worst zone): {worst}")
    summary = "\n".join(lines) + "\n"
    with open(base + "_summary.txt", "w") as f:
        f.write(summary)
    print(summary)
    print(f"events: {len(events)} -> {base}_events.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
