#!/usr/bin/env python3
"""showcase/videos/demo.mp4 from the real terminal recording showcase/work/demo_raw.webm.

The recording is 1920x960. This script adds what the terminal cannot: a caption strip under
it and zooms that make the output fill the frame. Shots, captions and zooms come from the
"# @" lines of demo.tape, so the tape stays the single description of the run. Zoom targets
are measured on the recording itself (where the text is), not typed in as pixels."""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, features

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import ACCENT, FG, FPS, H, LINE, PANEL, ROOT, W, ease, font, mix  # noqa: E402

TAPE = Path(__file__).with_name("demo.tape")
RAW = ROOT / "showcase" / "work" / "demo_raw.webm"
OUT = ROOT / "showcase" / "videos" / "demo.mp4"
TERM_H = 960
SCAN, SCAN_FPS = 2, 5          # the recording is scanned at half size, 5 frames per second
MARGIN, MAX_ZOOM = 36, 2.4
DIM = 0.28                     # brightness of the lines outside a focus
NO_LIGATURES = ["-liga", "-calt"] if features.check("raqm") else None


def seconds(s: str) -> float:
    return float(s[:-2]) / 1000 if s.endswith("ms") else float(s.rstrip("s"))


def read_tape():
    """Events of the tape as (typed seconds, slept seconds, kind, value), counted from Show,
    the points where a "clear" command is entered, the totals and the tape settings."""
    typed, slept, shown, events, clears, sets = 0.0, 0.0, False, [], [], {}
    for line in TAPE.read_text().splitlines():
        line = line.strip()
        if m := re.match(r"Set (\w+) (\S+)", line):
            sets[m.group(1)] = m.group(2)
        elif line == "Show":
            shown = True
        elif m := re.match(r"# @(shot|zoom|focus) (.+)", line):
            events.append((typed, slept, m.group(1), m.group(2)))
        elif shown and (m := re.match(r'Type (["`])(.*)\1( Enter)?$', line)):
            typed += len(m.group(2)) * seconds(sets["TypingSpeed"])
            if m.group(2).startswith("clear"):
                clears.append((typed, slept))
        elif shown and (m := re.match(r"Sleep (\S+)", line)):
            slept += seconds(m.group(1))
    return events, clears, (typed, slept), sets


def probe(path) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                                capture_output=True, text=True, check=True).stdout)


class Scan:
    """Half-size grey frames of the recording, to find where the text is."""

    def __init__(self):
        w, h = W // SCAN, TERM_H // SCAN
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(RAW), "-vf", f"fps={SCAN_FPS},scale={w}:{h}",
                              "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        self.frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w)
        self.bg = int(np.bincount(self.frames[0].ravel()).argmax())

    def ink(self, t: float) -> np.ndarray:
        i = min(len(self.frames) - 1, max(0, round(t * SCAN_FPS)))
        return np.abs(self.frames[i].astype(np.int16) - self.bg) > 24

    def blank_starts(self):
        """Times at which the terminal becomes empty: the moment each "clear" runs."""
        starts, was_blank = [], True
        for i in range(len(self.frames)):
            blank = self.ink(i / SCAN_FPS).sum() < 400      # nothing but the cursor
            if blank and not was_blank:
                starts.append(i / SCAN_FPS)
            was_blank = blank
        return starts

    def box(self, t: float, rows=None):
        """Bounding box of the text at time t, in recording pixels; rows limits it to a y range."""
        ink = self.ink(t)
        if rows is not None:
            ink = ink.copy()
            ink[:rows[0] // SCAN] = False
            ink[rows[1] // SCAN:] = False
        ys, xs = np.nonzero(ink)
        if len(xs) == 0:
            return None
        return xs.min() * SCAN, ys.min() * SCAN, (xs.max() + 1) * SCAN, (ys.max() + 1) * SCAN

    def line_pitch(self, t: float, font_size: float) -> float:
        """Height of a terminal line in pixels, from the row profile of a frame full of text."""
        profile = self.ink(t).sum(axis=1).astype(float)
        profile -= profile.mean()
        lo, hi = int(font_size / SCAN), int(1.7 * font_size / SCAN)
        score = [float((profile[:-lag] * profile[lag:]).sum()) for lag in range(lo, hi)]
        return (lo + int(np.argmax(score))) * SCAN


def fit(box):
    """Crop rectangle (x, y, w, h) with the frame's 2:1 shape that shows ``box`` with a margin."""
    if box is None:
        return (0.0, 0.0, float(W), float(TERM_H))
    x0, y0, x1, y1 = box
    w = max(x1 - x0 + 2 * MARGIN, 2 * (y1 - y0 + 2 * MARGIN), W / MAX_ZOOM)
    w = min(w, W)
    h = w / 2
    x = min(max((x0 + x1) / 2 - w / 2, 0), W - w)
    y = min(max((y0 + y1) / 2 - h / 2, 0), TERM_H - h)
    return (x, y, w, h)


def time_map(scan, clears, end, real):
    """(typed, slept) -> recording time. Sleeps last what the tape says; the recorder types
    slower by a factor k measured from the length of the recording. Every "clear" seen in the
    recording then pins the map, which absorbs uneven typing."""
    k = max(1.0, (real - end[1]) / end[0])
    xs, ys = [0.0], [0.0]
    for seen in scan.blank_starts():
        near = min(clears, key=lambda c: abs(c[0] * k + c[1] - seen))
        guess = near[0] * k + near[1]
        if abs(guess - seen) < 1.5 and guess > xs[-1]:
            xs.append(guess)
            ys.append(seen - guess)
    xs.append(real + 1.0)
    ys.append(0.0)

    def to_real(typed, slept):
        t = typed * k + slept
        n = next(n for n in range(1, len(xs)) if t <= xs[n] or n == len(xs) - 1)
        return t + ys[n - 1] + (t - xs[n - 1]) * (ys[n] - ys[n - 1]) / (xs[n] - xs[n - 1])
    return to_real


def plan(scan, real):
    """[(time, caption)] for the shots, [(time, crop rectangle)] for the zooms and
    [(time, brightness per row)] for the focus changes."""
    events, clears, end, sets = read_tape()
    to_real = time_map(scan, clears, end, real)
    timed = [(to_real(ty, sl), kind, value) for ty, sl, kind, value in events]
    shots = [(t - 0.15, value) for t, kind, value in timed if kind == "shot"]
    zooms, focus = [], [(0.0, np.ones(TERM_H, dtype=np.float32))]
    pad, size = float(sets["Padding"]), float(sets["FontSize"])
    for i, (t, kind, value) in enumerate(timed):
        if kind == "focus":   # dim every terminal line but the named ones
            rows = np.ones(TERM_H, dtype=np.float32)
            if m := re.match(r"lines=(\d+)-(\d+)$", value):
                pitch = scan.line_pitch(t + 0.2, size)
                rows[:] = DIM
                rows[int(pad + (int(m.group(1)) - 1) * pitch) - 2:int(pad + int(m.group(2)) * pitch) + 2] = 1.0
            focus.append((t, rows))
        if kind != "zoom":
            continue
        until = next((u for u, k, _ in timed[i + 1:] if k == "zoom"), real)   # this zoom lasts until the next one
        if value == "auto":
            rect = fit(scan.box(until - 0.3))
        elif m := re.match(r"lines=(\d+)-(\d+)$", value):
            pitch = scan.line_pitch(t + 0.2, size)
            a, b = int(m.group(1)), int(m.group(2))
            rect = fit(scan.box(t + 0.2, rows=(int(pad + (a - 1) * pitch) - 4, int(pad + b * pitch) + 4)))
        else:
            z = float(value)
            rect = (0.0, 0.0, W / z, TERM_H / z)
        zooms.append((t, rect))
    return shots, zooms, focus


def main():
    real = probe(RAW)
    shots, zooms, focus = plan(Scan(), real)
    n_frames = int(real * FPS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    dec = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", str(RAW), "-vf", f"fps={FPS},scale={W}:{TERM_H}",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         str(OUT)], stdin=subprocess.PIPE)
    size = W * TERM_H * 3
    i = 0
    while i < n_frames:
        buf = dec.stdout.read(size)
        if len(buf) < size:
            break
        t = i / FPS
        zi = max((j for j, z in enumerate(zooms) if z[0] <= t), default=0)
        rect = zooms[zi][1]
        if zi > 0:  # ease from the previous rectangle over 0.8 s
            e = ease((t - zooms[zi][0]) / 0.8)
            rect = tuple(p + (q - p) * e for p, q in zip(zooms[zi - 1][1], rect))
        fi = max(j for j, f in enumerate(focus) if f[0] <= t)
        if fi > 0:
            e = ease((t - focus[fi][0]) / 0.5)
            rows = focus[fi - 1][1] + (focus[fi][1] - focus[fi - 1][1]) * e
            if rows.min() < 0.999:   # blend the dimmed rows towards the terminal background
                px = np.frombuffer(buf, dtype=np.uint8).reshape(TERM_H, W, 3).astype(np.float32)
                bg = px[4, 4]
                buf = (bg + (px - bg) * rows[:, None, None]).astype(np.uint8).tobytes()
        term = Image.frombuffer("RGB", (W, TERM_H), buf)
        if rect[2] < W - 2:
            x, y, w, h = rect
            term = term.resize((W, TERM_H), Image.BICUBIC, box=(x, y, x + w, y + h))
        frame = Image.new("RGB", (W, H), PANEL)
        frame.paste(term, (0, 0))
        d = ImageDraw.Draw(frame)
        d.line([(0, TERM_H), (W, TERM_H)], fill=LINE, width=2)
        cur = max((j for j, s in enumerate(shots) if s[0] <= t), default=0)
        a = ease((t - shots[cur][0]) / 0.35)   # the caption fades in when the shot starts
        label = f"{cur + 1}/{len(shots)}"
        d.rounded_rectangle((40, TERM_H + 28, 150, TERM_H + 92), radius=14, fill=mix(ACCENT, PANEL, 0.18))
        d.text((95, TERM_H + 60), label, font=font(32, True), fill=ACCENT, anchor="mm")
        d.text((184, TERM_H + 60), shots[cur][1], font=font(34), fill=mix(FG, PANEL, a), anchor="lm", features=NO_LIGATURES)
        enc.stdin.write(frame.tobytes())
        i += 1
    dec.kill()
    enc.stdin.close()
    if enc.wait() != 0 or i == 0:
        raise SystemExit("ffmpeg failed")
    print(f"wrote {OUT.relative_to(ROOT)} ({i / FPS:.1f} s, {len(shots)} shots, {OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
