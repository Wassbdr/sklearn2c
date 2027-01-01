#!/usr/bin/env python3
"""showcase/videos/explainer.mp4: how a decision tree becomes integer compares in C.

Motion design drawn frame by frame with Pillow and encoded with ffmpeg (H.264, 1920x1080).
Nothing is typed by hand: the tree, its split values and bit patterns, the C lines and the
votes come from a model trained here (wine, seed 0) and from sklearn2c.transpile; the bars
and the parity counts are read from benchmarks/results/compare_summary.json, the same medians
that `python benchmarks/report.py --bars` prints in demo.mp4."""
import json
import math
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, features
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from style import ACCENT, BAD, BG, DIM, FG, FPS, H, LINE, OK, PANEL, ROOT, W, WARM, clamp, ease, font, mix  # noqa: E402

sys.path.insert(0, str(ROOT))
import sklearn2c  # noqa: E402

OUT = ROOT / "showcase" / "videos" / "explainer.mp4"
RES = ROOT / "benchmarks" / "results"

# ---- data ------------------------------------------------------------------
X, y = load_wine(return_X_y=True)
tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
tree_src = sklearn2c.transpile(tree).splitlines()
start = next(i for i, l in enumerate(tree_src) if "model_index(const float *x) {" in l)
C_LINES = [l.split(" /* ")[0][4:].replace("model_le", "le") for l in tree_src[start + 1:start + 14]]
assert max(map(len, C_LINES)) <= 40
SPLITS = [(int(f), float(t), b) for f, b, t in
          (re.search(r"x, (\d+)u, (0x[0-9a-f]+)\)\) \{ /\* x\[\d+\] <= ([-0-9.e]+)", l).groups()
           for l in tree_src if "model_le(x," in l and "/* x[" in l)]
LEAVES = [int(l.split("return ")[1].rstrip(";")) for l in C_LINES if "return" in l]
assert len(SPLITS) == 3 and len(LEAVES) == 4, (SPLITS, LEAVES)
ROOT_BITS = f"{int(SPLITS[0][2], 16):032b}"

forest = RandomForestClassifier(10, random_state=0).fit(X, y)
assert "votes += model_tree_9(x);" in sklearn2c.transpile(forest)
SAMPLE = 70
TREE_VOTES = [int(e.predict(X[SAMPLE:SAMPLE + 1])[0]) for e in forest.estimators_]
FOREST_LABEL = int(forest.predict(X[SAMPLE:SAMPLE + 1])[0])
assert FOREST_LABEL == int(np.argmax(np.bincount(TREE_VOTES, minlength=3)))

summ = json.loads((RES / "compare_summary.json").read_text())
RF = summ["rf_medians"]
TOOLS = ["sklearn2c", "emlearn", "micromlgen", "m2cgen", "tl2cgen"]
CORES = [(c, info["name"]) for c, info in summ["meta"]["cores"].items()]
BARS = {(k, c): [(t, RF["cores"][c][t][k]) for t in TOOLS] for k in ("flash", "ram") for c, _ in CORES}
RUNS = f"median of {RF['runs']} runs ({len(RF['datasets'])} datasets x {len(summ['meta']['seeds'])} seeds)"
# one log scale per metric, shared by the three cores, so 32 and 1,224 bytes are both readable
SCALE = {k: (min(v for (kk, _), b in BARS.items() if kk == k for _, v in b) / 2.0,
             max(v for (kk, _), b in BARS.items() if kk == k for _, v in b)) for k in ("flash", "ram")}
PAR = summ["parity"]

# ---- drawing helpers -------------------------------------------------------
NO_LIGATURES = ["-liga", "-calt"] if features.check("raqm") else None  # keep <= and << as typed


def text(d, xy, s, size=34, color=FG, a=1.0, base=BG, bold=False, anchor="la"):
    if a > 0.01:
        d.text(xy, s, font=font(size, bold), fill=mix(color, base, a), anchor=anchor, features=NO_LIGATURES)


def box(d, xyxy, a=1.0, fill=PANEL, outline=LINE, base=BG, width=3, radius=18):
    if a > 0.01:
        d.rounded_rectangle(xyxy, radius=radius, fill=mix(fill, base, a), outline=mix(outline, base, a), width=width)


def caption(d, s, t, t0, t1):
    """Bottom caption, visible between t0 and t1 with a short fade."""
    a = ease((t - t0) / 0.4) * ease((t1 - t) / 0.4)
    text(d, (W // 2, H - 92), s, 36, FG, a, anchor="ma")


def heading(d, s, a):
    text(d, (110, 78), s, 46, ACCENT, a, bold=True)
    if a > 0.01:
        d.line([(110, 150), (110 + 240 * a, 150)], fill=mix(ACCENT, BG, a), width=4)


# ---- scenes (t is seconds since the scene started) -------------------------


def scene_title(d, t, dur):
    out = ease((dur - t) / 0.5)
    a = ease(t / 0.8) * out
    text(d, (W // 2, 360), "sklearn2c", 150, ACCENT, a, bold=True, anchor="ma")
    text(d, (W // 2, 560), "a fitted scikit-learn model becomes one C99 file", 46, FG, ease((t - 0.8) / 0.8) * out, anchor="ma")
    text(d, (W // 2, 650), "same predictions as predict(), on a microcontroller", 38, DIM, ease((t - 1.6) / 0.8) * out, anchor="ma")
    text(d, (W // 2, 840), "what happens to a decision tree", 36, WARM, ease((t - 2.6) / 0.8) * out, anchor="ma")


NODES = {  # centre x, y of the tree diagram
    "root": (520, 300), "l": (290, 520), "r": (750, 520),
    "ll": (170, 740), "lr": (410, 740), "rl": (630, 740), "rr": (870, 740),
}
EDGES = [("root", "l"), ("root", "r"), ("l", "ll"), ("l", "lr"), ("r", "rl"), ("r", "rr")]
# C line index that each node turns into
NODE_LINE = {"root": 0, "l": 1, "ll": 2, "lr": 4, "r": 7, "rl": 8, "rr": 10}
LINE_ORDER = ["root", "l", "ll", "lr", "r", "rl", "rr"]


def scene_tree(d, t, dur):
    out = ease((dur - t) / 0.5)
    heading(d, "1  a split is an integer compare", ease(t / 0.5) * out)
    as_bits = ease((t - 6.5) / 1.0)           # node labels switch from float to bit pattern
    code_t0 = 10.0
    appear = {k: ease((t - 0.4 - 0.35 * i) / 0.5) * out for i, k in enumerate(["root", "l", "r", "ll", "lr", "rl", "rr"])}
    for a_, b_ in EDGES:
        a = min(appear[a_], appear[b_])
        if a > 0.01:
            d.line([NODES[a_][0], NODES[a_][1] + 44, NODES[b_][0], NODES[b_][1] - 44], fill=mix(DIM, BG, a), width=4)
            mx, my = (NODES[a_][0] + NODES[b_][0]) / 2, (NODES[a_][1] + NODES[b_][1]) / 2
            left = NODES[b_][0] < NODES[a_][0]
            text(d, (mx + (-70 if left else 70), my - 16), "yes" if left else "no", 26, DIM, a, anchor="ma")
    split_nodes = dict(zip(["root", "l", "r"], SPLITS))
    for i, k in enumerate(LINE_ORDER):
        active = clamp(1 - abs((t - code_t0 - 0.9 * i) - 0.45) / 0.6) if t >= code_t0 else 0.0
        x, yy = NODES[k]
        a = appear[k]
        edge = mix(OK, LINE, active) if active > 0 else LINE
        edge = "#%02x%02x%02x" % edge if isinstance(edge, tuple) else edge
        if k in split_nodes:
            f, thr, bits = split_nodes[k]
            box(d, (x - 190, yy - 44, x + 190, yy + 44), a, outline=edge, width=3 + round(3 * active))
            text(d, (x, yy - 2), f"x[{f}] <= {thr:g}", 32, FG, a * clamp(1 - 2 * as_bits), PANEL, anchor="mm")
            text(d, (x, yy - 2), f"x[{f}] <= {bits}", 30, ACCENT, a * clamp(2 * as_bits - 1), PANEL, anchor="mm")
        else:
            cls = LEAVES[["ll", "lr", "rl", "rr"].index(k)]
            box(d, (x - 92, yy - 40, x + 92, yy + 40), a, outline=edge, width=3 + round(3 * active), radius=40)
            text(d, (x, yy - 2), f"class {cls}", 30, OK, a, PANEL, anchor="mm")

    # right panel, first the bit pattern card, then the C code
    f0, thr0, bits0 = SPLITS[0]
    card = ease((t - 3.4) / 0.6) * ease((code_t0 - 0.3 - t) / 0.5) * out
    if card > 0.01:
        box(d, (1010, 230, 1820, 800), card)
        text(d, (1050, 262), "the split value as float32", 30, DIM, card, PANEL)
        text(d, (1050, 322), f"{thr0:g}", 76, FG, card, PANEL, bold=True)
        b = ease((t - 4.4) / 0.6) * card
        text(d, (1050, 452), "its 32 bits", 30, DIM, b, PANEL)
        n = int(32 * clamp((t - 4.6) / 1.4))
        shown = ROOT_BITS[:n]
        text(d, (1050, 502), " ".join([shown[0:1], shown[1:9], shown[9:32]]).strip(), 34, WARM, b, PANEL)
        text(d, (1050, 552), "sign  exponent  mantissa", 24, DIM, b, PANEL)
        h = ease((t - 6.3) / 0.6) * card
        text(d, (1050, 632), "read as an integer", 30, DIM, h, PANEL)
        text(d, (1050, 682), bits0, 64, ACCENT, h, PANEL, bold=True)
    code = ease((t - code_t0 + 0.2) / 0.5) * out
    if code > 0.01:
        box(d, (1010, 230, 1820, 800), code)
        text(d, (1050, 262), "generated C (model.c)", 30, DIM, code, PANEL)
        for j, line in enumerate(C_LINES):
            owner = max((i for i, k in enumerate(LINE_ORDER) if NODE_LINE[k] <= j), default=0)
            a = ease((t - code_t0 - 0.9 * owner) / 0.4) * code
            hot = any(NODE_LINE[k] == j and clamp(1 - abs((t - code_t0 - 0.9 * i) - 0.45) / 0.6) > 0.2
                      for i, k in enumerate(LINE_ORDER))
            col = OK if hot else (ACCENT if "0x" in line else FG)
            text(d, (1050, 318 + 36 * j), line, 30, col, a, PANEL)
    caption(d, "a fitted tree: compare one feature with a split value, go left or right", t, 0.6, 3.6)
    caption(d, "non-negative float32 values sort like their bit patterns", t, 3.9, 9.4)
    caption(d, "each node becomes one integer compare: no FPU, no soft-float call", t, 10.0, 16.4)
    caption(d, "every float32 input takes the scikit-learn branch, also on a split value", t, 16.7, dur - 0.3)


def scene_vote(d, t, dur):
    out = ease((dur - t) / 0.5)
    heading(d, "2  a forest votes in one word", ease(t / 0.5) * out)
    counts = [0, 0, 0]
    xs = [200 + i * 168 for i in range(10)]
    for i, (x, c) in enumerate(zip(xs, TREE_VOTES)):
        a = ease((t - 0.4 - 0.12 * i) / 0.4) * out
        box(d, (x - 66, 230, x + 66, 330), a)
        text(d, (x, 278), f"tree {i}", 26, FG, a, PANEL, anchor="mm")
        go = (t - 3.0 - 0.75 * i) / 0.7           # token drops into the register
        if go > 0 and out > 0.01:
            target_x = 560 + (2 - c) * 400 + 190
            p = ease(go)
            tx, ty = x + (target_x - x) * p, 392 + (500 - 392) * p
            ta = out * (1.0 if go < 1 else ease(1 - (go - 1) / 0.25))
            text(d, (tx, ty), f"1 << {4 * c}" if c else "1", 28, WARM, ta, anchor="mm")
            text(d, (x, 356), f"class {c}", 24, DIM, out, anchor="mm")
        if go >= 1:
            counts[c] += 1
    reg = ease((t - 1.8) / 0.6) * out
    text(d, (200, 596), "uint32_t", 30, DIM, reg)
    text(d, (200, 640), "votes", 44, FG, reg, bold=True)
    done = t > 3.0 + 0.75 * 10 + 0.4
    win = int(np.argmax(counts))
    for c in (2, 1, 0):
        x0 = 560 + (2 - c) * 400
        hot = done and c == win
        box(d, (x0, 580, x0 + 380, 720), reg, outline=OK if hot else LINE, width=6 if hot else 3)
        text(d, (x0 + 190, 548), f"bits {4 * c + 3}..{4 * c}: class {c}", 26, DIM, reg, anchor="mm")
        text(d, (x0 + 190, 648), f"{counts[c]:04b}", 64, OK if hot else ACCENT, reg, PANEL, bold=True, anchor="mm")
        text(d, (x0 + 190, 752), f"{counts[c]} vote{'s' if counts[c] != 1 else ''}", 28, FG if counts[c] else DIM, reg, anchor="mm")
    res = ease((t - (3.0 + 0.75 * 10 + 0.5)) / 0.6) * out
    text(d, (W // 2, 850), f"largest field wins: class {win}, the label predict() returns", 38, OK, res, anchor="ma")
    assert not done or win == FOREST_LABEL
    caption(d, "each tree returns one word with a single bit set for its class", t, 0.6, 5.6)
    caption(d, "ten additions fill three 4-bit counters: no array, no loop over classes per tree", t, 5.9, dur - 0.3)


def bar_len(key, v, full=330.0):
    lo, hi = SCALE[key]
    return full * math.log(max(v, lo) / lo) / math.log(hi / lo)


def scene_bars(d, t, dur):
    out = ease((dur - t) / 0.5)
    per = (dur - 1.0) / len(CORES)                 # seconds per core
    idx = min(len(CORES) - 1, int(max(0.0, t - 0.5) / per))
    local = t - 0.5 - idx * per                    # time since this core came up
    heading(d, "3  measured on three Cortex-M cores", ease(t / 0.5) * out)
    text(d, (110, 176), f"random forest of 20 trees, same model for every tool; {RUNS}", 30, DIM,
         ease((t - 0.3) / 0.5) * out)
    for i, (_, name) in enumerate(CORES):          # core tabs
        x0 = 1150 + i * 230
        on = i == idx
        box(d, (x0, 64, x0 + 210, 124), ease((t - 0.3) / 0.5) * out, fill=ACCENT if on else PANEL, outline=ACCENT if on else LINE)
        text(d, (x0 + 105, 93), name, 28, BG if on else DIM, ease((t - 0.3) / 0.5) * out, ACCENT if on else PANEL, bold=on, anchor="mm")
    for col, (key, title) in enumerate([("flash", "flash, bytes"), ("ram", "RAM, bytes (static + stack)")]):
        x0 = 110 + col * 890
        a = ease((t - 0.5) / 0.5) * out
        box(d, (x0, 250, x0 + 810, 880), a)
        text(d, (x0 + 40, 280), title, 32, FG, a, PANEL, bold=True)
        text(d, (x0 + 770, 284), "log scale", 24, DIM, a, PANEL, anchor="ra")
        now = BARS[(key, CORES[idx][0])]
        before = BARS[(key, CORES[idx - 1][0])] if idx else None
        for i, (tool, v) in enumerate(now):
            yy = 370 + i * 98
            g = ease((local - 0.15 * col - 0.12 * i) / 1.1)
            start = before[i][1] if before else SCALE[key][0]   # bars grow from empty, then move from core to core
            shown = start + (v - start) * g
            mine = tool == "sklearn2c"
            text(d, (x0 + 40, yy + 4), tool, 30, ACCENT if mine else FG, a, PANEL, bold=mine)
            length = max(8.0, bar_len(key, shown))
            if a > 0.01:
                d.rounded_rectangle((x0 + 250, yy, x0 + 250 + length, yy + 44), radius=8,
                                    fill=mix(ACCENT if mine else DIM, PANEL, a))
            # the value is printed only once its bar has arrived, so no frame shows an in-between number
            settled = clamp((g - 0.8) / 0.2) * (1.0 if idx == len(CORES) - 1 else ease((per - local) / 0.3))
            text(d, (x0 + 250 + max(8.0, bar_len(key, v)) + 18, yy + 4), f"{v:,.0f}", 30, OK if mine else FG,
                 a * settled, PANEL)
    text(d, (110, 902), "arm-none-eabi-gcc -Os, linked firmware minus an empty firmware; stack painted and read back in QEMU",
         26, DIM, ease((t - 1.0) / 0.6) * out)
    caption(d, "numbers read from benchmarks/results/compare_summary.json", t, 1.0, dur - 0.3)


def scene_end(d, t, dur):
    a = ease(t / 0.6)
    p = PAR["sklearn2c"]
    heading(d, "4  checked against the compiled C", a)
    text(d, (W // 2, 250), f"{p['mismatches']} / {p['inputs']:,}", 120, OK, ease((t - 0.4) / 0.7), bold=True, anchor="ma")
    text(d, (W // 2, 420), f"inputs where sklearn2c differs from predict(), {p['models']} models", 38, FG,
         ease((t - 0.9) / 0.6), anchor="ma")
    for i, tool in enumerate(["m2cgen", "emlearn", "micromlgen", "tl2cgen"]):
        q = PAR[tool]
        b = ease((t - 1.8 - 0.35 * i) / 0.5)
        x = 300 + i * 440
        text(d, (x, 560), tool, 34, DIM, b, anchor="ma")
        m = q["mismatches"]
        text(d, (x, 612), "n/a" if m is None else f"{m:,}", 54, DIM if m is None else BAD if m else OK, b,
             bold=True, anchor="ma")
        text(d, (x, 684), f"of {q['inputs']:,}", 28, DIM, b, anchor="ma")
    c = ease((t - 4.0) / 0.6)
    box(d, (360, 800, 1560, 890), c)
    text(d, (W // 2, 845), "sklearn2c model.joblib -o model.c --verify", 38, ACCENT, c, PANEL, anchor="mm")
    text(d, (W // 2, 940), "github.com/Wassbdr/sklearn2c", 34, FG, ease((t - 4.6) / 0.6), anchor="ma")


SCENES = [(scene_title, 5.0), (scene_tree, 20.0), (scene_vote, 14.5), (scene_bars, 14.5), (scene_end, 8.0)]
DURATION = sum(s for _, s in SCENES)


def frame(t: float) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    for fn, dur in SCENES:
        if t < dur:
            fn(d, t, dur)
            break
        t -= dur
    else:
        SCENES[-1][0](d, SCENES[-1][1], SCENES[-1][1])
    return img


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--frame":  # one PNG, for inspection
        frame(float(sys.argv[2])).save(sys.argv[3])
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         str(OUT)], stdin=subprocess.PIPE)
    for i in range(round(DURATION * FPS)):
        enc.stdin.write(frame(i / FPS).tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"wrote {OUT.relative_to(ROOT)} ({DURATION:.0f} s, {OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
