"""Tiny deterministic image-folder dataset for tests (no files from datasets/ needed)."""
from pathlib import Path
import random

from PIL import Image, ImageDraw

CLASSES = ("circle", "cross", "square", "triangle")


def make_image_folder(root, *, per_class=12, size=24, seed=0, classes=CLASSES):
    root = Path(root)
    rng = random.Random(seed)
    for name in classes:
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(per_class):
            image = Image.new("RGB", (size, size), tuple(rng.randrange(0, 80) for _ in range(3)))
            draw = ImageDraw.Draw(image)
            color = tuple(rng.randrange(150, 256) for _ in range(3))
            low, high = rng.randrange(2, 7), size - rng.randrange(2, 7)
            middle = size // 2
            if name == "circle":
                draw.ellipse((low, low, high, high), fill=color)
            elif name == "square":
                draw.rectangle((low, low, high, high), fill=color)
            elif name == "triangle":
                draw.polygon(((middle, low), (low, high), (high, high)), fill=color)
            else:
                draw.line((middle, low, middle, high), fill=color, width=3)
                draw.line((low, middle, high, middle), fill=color, width=3)
            image.save(folder / f"{index:03d}.png")
    return root
