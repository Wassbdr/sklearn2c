#!/usr/bin/env python3
"""Write showcase/media.json: every media asset with its measured size, duration and source,
and fail when one is outside its limit."""
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import FONT_NAME, PALETTE, ROOT, THEME  # noqa: E402

MB = 1_000_000
ASSETS = [
    # path, kind, source, description, limits
    ("showcase/demo.gif", "hero_gif", ["showcase/video/hero.tape"],
     "README first screen. Real terminal run: export a tree to C, verify it against predict(), "
     "run a forest as Cortex-M0+ firmware in QEMU.", {"max_bytes": 8 * MB, "seconds": (10, 20)}),
    ("showcase/videos/demo.mp4", "demo_video", ["showcase/video/demo.tape", "showcase/video/demo.py"],
     "Real terminal run with captions and zooms: train, export, verify, firmware labels in QEMU next to the "
     "scikit-learn labels, comparison with the two claims in focus, flash and RAM bars per core.",
     {"max_bytes": 10 * MB, "seconds": (45, 90), "size": (1920, 1080), "codec": "h264"}),
    ("showcase/videos/explainer.mp4", "explainer_video", ["showcase/video/explainer.py"],
     "Motion design: a decision tree becomes integer compares in C, the packed forest vote, flash and RAM "
     "against the references from benchmarks/results/compare_summary.json.",
     {"max_bytes": 10 * MB, "seconds": (45, 90), "size": (1920, 1080), "codec": "h264"}),
    ("showcase/videos/demo_still.png", "still", ["showcase/video/stills.py"],
     "Frame of demo.mp4, links to it from the README.", {"size": (1280, 720)}),
    ("showcase/videos/explainer_still.png", "still", ["showcase/video/stills.py"],
     "Frame of explainer.mp4, links to it from the README.", {"size": (1280, 720)}),
    ("showcase/poster.png", "poster", ["showcase/make_poster.py"],
     "Python model, generated C and the comparison table.", {"size": (1280, 720)}),
]


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=codec_name,width,height:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    s = d["streams"][0]
    return s["codec_name"], s["width"], s["height"], float(d["format"]["duration"])


def main():
    items, errors = [], []
    for rel, kind, source, text, lim in ASSETS:
        path = ROOT / rel
        item = {"path": rel, "kind": kind, "bytes": path.stat().st_size, "generated_by": source, "description": text}
        if path.suffix == ".png":
            item["width"], item["height"] = Image.open(path).size
        else:
            item["codec"], item["width"], item["height"], item["seconds"] = probe(path)
            item["seconds"] = round(item["seconds"], 1)
        if "max_bytes" in lim and item["bytes"] >= lim["max_bytes"]:
            errors.append(f"{rel}: {item['bytes']} bytes, limit {lim['max_bytes']}")
        if "seconds" in lim and not lim["seconds"][0] <= item["seconds"] <= lim["seconds"][1]:
            errors.append(f"{rel}: {item['seconds']} s, expected {lim['seconds']}")
        if "size" in lim and (item["width"], item["height"]) != lim["size"]:
            errors.append(f"{rel}: {item['width']}x{item['height']}, expected {lim['size']}")
        if "codec" in lim and item["codec"] != lim["codec"]:
            errors.append(f"{rel}: codec {item['codec']}, expected {lim['codec']}")
        items.append(item)
    doc = {
        "rebuild": "bash showcase/make_showcase.sh --video",
        "font": {"family": FONT_NAME, "license": "SIL Open Font License 1.1", "files": "showcase/video/fonts/"},
        "palette": {"name": THEME, **PALETTE},
        "imagery": "terminal recordings and code-drawn graphics only; no stock or generated imagery",
        "assets": items,
    }
    (ROOT / "showcase" / "media.json").write_text(json.dumps(doc, indent=2) + "\n")
    for it in items:
        extra = f", {it['seconds']} s" if "seconds" in it else ""
        print(f"  {it['path']}: {it['width']}x{it['height']}, {it['bytes'] / MB:.2f} MB{extra}")
    if errors:
        raise SystemExit("media outside limits:\n  " + "\n  ".join(errors))
    print("wrote showcase/media.json")


if __name__ == "__main__":
    main()
