#!/usr/bin/env python3
"""Still frames of the two videos (1280x720 PNG with a play mark), linked from the README."""
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import ACCENT, BG, FG, ROOT, font, mix  # noqa: E402

VIDEOS = ROOT / "showcase" / "videos"
# video, time of the frame in seconds, label
STILLS = [("demo", 34.0, "demo: a real terminal run"), ("explainer", 23.5, "explainer: tree to integer compares")]


def main():
    for name, at, label in STILLS:
        png = VIDEOS / f"{name}_still.png"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(at), "-i", str(VIDEOS / f"{name}.mp4"),
                        "-frames:v", "1", "-vf", "scale=1280:720:flags=lanczos", str(png)], check=True)
        img = Image.open(png).convert("RGB")
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((880, 24, 1250, 92), radius=34, fill=mix(BG, "#000000", 0.92), outline=ACCENT, width=3)
        d.polygon([(908, 40), (908, 76), (938, 58)], fill=ACCENT)
        d.text((956, 58), label.split(":")[0] + ".mp4", font=font(26, True), fill=FG, anchor="lm")
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                    str(VIDEOS / f"{name}.mp4")], capture_output=True, text=True, check=True).stdout)
        d.text((1226, 58), f"{dur:.0f} s", font=font(24), fill=ACCENT, anchor="rm")
        img.save(png, optimize=True)
        print(f"wrote {png.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
