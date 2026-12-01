"""One palette and one font family for every showcase asset (poster, GIF, videos).

Colours are the Catppuccin Mocha terminal theme used by the recordings. The font is
JetBrains Mono (SIL Open Font License 1.1, see fonts/OFL.txt)."""
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FONT_REGULAR = HERE / "fonts" / "JetBrainsMono-Regular.ttf"
FONT_BOLD = HERE / "fonts" / "JetBrainsMono-Bold.ttf"
FONT_NAME = "JetBrains Mono"
THEME = "Catppuccin Mocha"

BG = "#1e1e2e"
PANEL = "#181825"
LINE = "#313244"
FG = "#cdd6f4"
DIM = "#7f849c"
ACCENT = "#89b4fa"
OK = "#a6e3a1"
BAD = "#f38ba8"
WARM = "#f9e2af"
PALETTE = {"bg": BG, "panel": PANEL, "line": LINE, "fg": FG, "dim": DIM, "accent": ACCENT, "ok": OK,
           "bad": BAD, "warm": WARM}

W, H, FPS = 1920, 1080, 30


@lru_cache(maxsize=None)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_BOLD if bold else FONT_REGULAR), size)


def rgb(c: str) -> tuple:
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def mix(c: str, base: str, a: float) -> tuple:
    """Colour ``c`` at opacity ``a`` over the flat colour ``base``."""
    a = min(1.0, max(0.0, a))
    return tuple(round(x * a + y * (1.0 - a)) for x, y in zip(rgb(c), rgb(base)))


def clamp(t: float) -> float:
    return min(1.0, max(0.0, t))


def ease(t: float) -> float:
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def use_matplotlib_font() -> str:
    """Register the bundled font with matplotlib and return its family name."""
    from matplotlib import font_manager

    for f in (FONT_REGULAR, FONT_BOLD):
        font_manager.fontManager.addfont(str(f))
    return FONT_NAME
