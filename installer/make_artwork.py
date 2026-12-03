"""Draws the installer's wizard images from the app icon (run once, output is
committed): installer/assets/wizard-<scale>.png and wizard-small-<scale>.png.

    venv\\Scripts\\python installer\\make_artwork.py
"""

import os

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ICON = os.path.join(ROOT, "modules", "ui_assets", "app.ico")
OUT = os.path.join(ROOT, "installer", "assets")

BG_TOP = (19, 22, 29)      # theme surface
BG_BOTTOM = (13, 15, 20)   # theme bg
ACCENT = (124, 108, 255)
TEXT = (233, 236, 242)
DIM = (155, 163, 180)


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = ["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts", name), size)
        except OSError:
            continue
    return ImageFont.load_default()


def _icon(size: int) -> Image.Image:
    icon = Image.open(ICON)
    icon.size = (256, 256)
    return icon.convert("RGBA").resize((size, size), Image.LANCZOS)


def banner(scale: float) -> Image.Image:
    w, h = round(164 * scale), round(314 * scale)
    image = Image.new("RGB", (w, h), BG_BOTTOM)
    draw = ImageDraw.Draw(image)
    for y in range(h):
        t = y / max(h - 1, 1)
        draw.line([(0, y), (w, y)], fill=tuple(round(a + (b - a) * t) for a, b in zip(BG_TOP, BG_BOTTOM)))
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    r = round(70 * scale)
    cx, cy = w // 2, round(h * 0.36)
    gd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=ACCENT + (90,))
    glow = glow.filter(ImageFilter.GaussianBlur(round(34 * scale)))
    image.paste(glow, (0, 0), glow)
    size = round(72 * scale)
    image.paste(_icon(size), (cx - size // 2, cy - size // 2), _icon(size))
    draw = ImageDraw.Draw(image)
    title = _font(round(17 * scale), bold=True)
    sub = _font(round(10.5 * scale))
    for text, font, color, y in (
        ("Deep-Live-Cam", title, TEXT, cy + size // 2 + round(18 * scale)),
        ("Real-time face swap", sub, DIM, cy + size // 2 + round(42 * scale)),
    ):
        box = draw.textbbox((0, 0), text, font=font)
        draw.text(((w - (box[2] - box[0])) // 2, y), text, font=font, fill=color)
    return image


def small(scale: float) -> Image.Image:
    side = round(58 * scale)
    image = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    icon = _icon(round(50 * scale))
    offset = (side - icon.width) // 2
    image.paste(icon, (offset, offset), icon)
    return image


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    for scale, tag in ((1.0, "100"), (1.5, "150"), (2.0, "200")):
        banner(scale).save(os.path.join(OUT, f"wizard-{tag}.png"))
        small(scale).save(os.path.join(OUT, f"wizard-small-{tag}.png"))
    print("written to", OUT)


if __name__ == "__main__":
    main()
