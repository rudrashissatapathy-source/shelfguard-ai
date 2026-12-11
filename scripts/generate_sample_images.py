"""Generate 3 lightweight sample produce images for zero-setup Quick-Scan demos."""

from pathlib import Path
from PIL import Image, ImageDraw


OUT_DIR = Path(__file__).resolve().parent.parent / "assets" / "samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_fresh_apple(path: Path) -> None:
    img = Image.new("RGB", (320, 320), (244, 249, 244))
    draw = ImageDraw.Draw(img)
    # Crisp bright red apple body + green leaf
    draw.ellipse((65, 70, 255, 265), fill=(212, 36, 42))
    draw.ellipse((95, 95, 145, 145), fill=(242, 110, 108))
    draw.rectangle((154, 42, 166, 78), fill=(101, 67, 33))
    draw.polygon([(165, 58), (212, 34), (200, 74)], fill=(46, 158, 74))
    img.save(path)


def make_ripe_banana(path: Path) -> None:
    img = Image.new("RGB", (320, 320), (248, 246, 236))
    draw = ImageDraw.Draw(img)
    # Warm golden banana with moderate ripening spots
    draw.pieslice((45, 65, 280, 275), start=25, end=175, fill=(224, 190, 56))
    draw.pieslice((65, 45, 265, 225), start=30, end=168, fill=(248, 246, 236))
    for cx, cy, r in [(115, 195, 7), (150, 212, 9), (185, 205, 6), (212, 185, 8)]:
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(115, 78, 36))
    img.save(path)


def make_rotten_tomato(path: Path) -> None:
    img = Image.new("RGB", (320, 320), (235, 232, 228))
    draw = ImageDraw.Draw(img)
    # Dull bruised tomato with dark necrotic/mold lesions
    draw.ellipse((60, 65, 260, 265), fill=(138, 58, 38))
    for cx, cy, r in [(118, 130, 32), (188, 175, 38), (145, 205, 28), (200, 115, 22)]:
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(38, 28, 22))
    draw.ellipse((150, 145, 178, 173), fill=(86, 98, 72))
    img.save(path)


if __name__ == "__main__":
    make_fresh_apple(OUT_DIR / "fresh_apple.png")
    make_ripe_banana(OUT_DIR / "ripe_banana.png")
    make_rotten_tomato(OUT_DIR / "rotten_tomato.png")
    print(f"Sample images written to {OUT_DIR}")
