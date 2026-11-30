#!/usr/bin/env python3
"""showcase/videos/demo.mp4 from the real terminal recording showcase/work/demo_raw.webm.

The recording is 1920x960. This script adds what the terminal cannot: a caption strip under
it and slow zooms on the lines that matter. Captions, zoom factors and their times come from
the "# @scene" lines of demo.tape, so the tape stays the single description of the run."""
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, features

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import ACCENT, FG, FPS, H, LINE, PANEL, ROOT, W, ease, font, mix  # noqa: E402

TAPE = Path(__file__).with_name("demo.tape")
RAW = ROOT / "showcase" / "work" / "demo_raw.webm"
OUT = ROOT / "showcase" / "videos" / "demo.mp4"
TERM_H = 960
NO_LIGATURES = ["-liga", "-calt"] if features.check("raqm") else None


def seconds(s: str) -> float:
    return float(s[:-2]) / 1000 if s.endswith("ms") else float(s.rstrip("s"))


def scenes():
    """Tape timeline counted from the Show command, as (seconds typed, seconds slept) pairs:
    [(typed, slept, zoom, caption)], the points at which a "clear" command is entered, the end."""
    typed, slept, speed, shown, out, clears = 0.0, 0.0, 0.05, False, [], []
    for line in TAPE.read_text().splitlines():
        line = line.strip()
        if m := re.match(r"Set TypingSpeed (\S+)", line):
            speed = seconds(m.group(1))
        elif line == "Show":
            shown = True
        elif m := re.match(r"# @scene zoom=(\S+) delay=(\S+) \| (.+)", line):
            out.append((typed, slept + float(m.group(2)), float(m.group(1)), m.group(3)))
        elif shown and (m := re.match(r'Type "(.*)"( Enter)?$', line)):
            typed += len(m.group(1).replace('\\"', '"')) * speed
            if m.group(1).startswith("clear"):
                clears.append((typed, slept))
        elif shown and (m := re.match(r"Sleep (\S+)", line)):
            slept += seconds(m.group(1))
    return out, clears, (typed, slept)


def blank_starts(real: float):
    """Times at which the recorded terminal becomes empty: the moment each "clear" runs."""
    w, h = 192, 96
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(RAW), "-vf", f"fps=10,scale={w}:{h}", "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    starts, was_blank = [], True
    for i in range(len(raw) // (w * h)):
        f = raw[i * w * h:(i + 1) * w * h]
        bg = max(set(f[:w]), key=f[:w].count)
        blank = sum(abs(v - bg) > 24 for v in f) < 40  # nothing but the cursor
        if blank and not was_blank:
            starts.append(i / 10)
        was_blank = blank
    return starts


def time_map(clears, end, real):
    """(typed, slept) -> recording time. Sleeps last what the tape says; the recorder types
    slower by a factor k measured from the length of the recording. Every "clear" seen in the
    recording then pins the map, which absorbs uneven typing."""
    k = max(1.0, (real - end[1]) / end[0])
    xs, ys = [0.0], [0.0]
    for seen in blank_starts(real):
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


def probe(path) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                                capture_output=True, text=True, check=True).stdout)


def main():
    sc, clears, end = scenes()
    real = probe(RAW)
    to_real = time_map(clears, end, real)
    sc = [(to_real(ty, sl) - 0.15, z, c) for ty, sl, z, c in sc]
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
        cur = max((j for j, s in enumerate(sc) if s[0] <= t), default=0)
        z = sc[cur][1]
        if cur > 0:  # ease from the previous zoom over 0.8 s
            z = sc[cur - 1][1] + (z - sc[cur - 1][1]) * ease((t - sc[cur][0]) / 0.8)
        term = Image.frombuffer("RGB", (W, TERM_H), buf)
        if z > 1.002:  # zoom on the top left corner, where the output starts
            term = term.crop((0, 0, round(W / z), round(TERM_H / z))).resize((W, TERM_H), Image.BICUBIC)
        frame = Image.new("RGB", (W, H), PANEL)
        frame.paste(term, (0, 0))
        d = ImageDraw.Draw(frame)
        d.line([(0, TERM_H), (W, TERM_H)], fill=LINE, width=2)
        step, _, caption = sc[cur][2].partition("  ")
        # fade the text when the caption changes
        changed = cur == 0 or sc[cur - 1][2] != sc[cur][2]
        a = ease((t - sc[cur][0]) / 0.35) if changed else 1.0
        d.rounded_rectangle((40, TERM_H + 28, 150, TERM_H + 92), radius=14, fill=mix(ACCENT, PANEL, 0.18))
        d.text((95, TERM_H + 60), step, font=font(32, True), fill=ACCENT, anchor="mm")
        d.text((184, TERM_H + 60), caption, font=font(34), fill=mix(FG, PANEL, a), anchor="lm", features=NO_LIGATURES)
        enc.stdin.write(frame.tobytes())
        i += 1
    dec.kill()
    enc.stdin.close()
    if enc.wait() != 0 or i == 0:
        raise SystemExit("ffmpeg failed")
    print(f"wrote {OUT.relative_to(ROOT)} ({i / FPS:.1f} s, {OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
