"""A small, deterministic shapes dataset for trying the platform without your own images."""
import io
import random
import zipfile

from PIL import Image, ImageDraw

SAMPLE_CLASSES = ("circle", "cross", "square", "triangle")
SIZE = 32
PER_CLASS = 120


def _image(kind, rng):
    background = tuple(rng.randint(0, 90) for _ in range(3))
    colour = tuple(rng.randint(140, 255) for _ in range(3))
    image = Image.new("RGB", (SIZE, SIZE), background)
    draw = ImageDraw.Draw(image)
    radius = rng.randint(7, 12)
    x, y = rng.randint(radius + 1, SIZE - radius - 2), rng.randint(radius + 1, SIZE - radius - 2)
    box = (x - radius, y - radius, x + radius, y + radius)
    if kind == "circle":
        draw.ellipse(box, fill=colour)
    elif kind == "square":
        draw.rectangle(box, fill=colour)
    elif kind == "triangle":
        draw.polygon([(x, y - radius), (x - radius, y + radius), (x + radius, y + radius)], fill=colour)
    else:
        arm = max(2, radius // 3)
        draw.rectangle((x - arm, y - radius, x + arm, y + radius), fill=colour)
        draw.rectangle((x - radius, y - arm, x + radius, y + arm), fill=colour)
    noise = rng.randbytes(SIZE * SIZE * 3)
    pixels = bytes(min(255, max(0, value + (grain % 41) - 20)) for value, grain in zip(image.tobytes(), noise))
    return Image.frombytes("RGB", (SIZE, SIZE), pixels)


def sample_zip(seed=7, per_class=PER_CLASS):
    """Class folders at the ZIP root; the same seed gives byte-identical output."""
    rng = random.Random(seed)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for kind in SAMPLE_CLASSES:
            for index in range(per_class):
                png = io.BytesIO()
                _image(kind, rng).save(png, format="PNG")
                archive.writestr(zipfile.ZipInfo(f"{kind}/{kind}-{index:03d}.png", date_time=(2020, 1, 1, 0, 0, 0)), png.getvalue())
    buffer.seek(0)
    return buffer
