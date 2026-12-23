"""Files that make a downloaded model runnable with only torch and Pillow."""
from pathlib import Path

PREDICT = '''"""Run this EVOLVE-NET model. Needs only torch and Pillow.

    python predict.py photo.png [more.jpg ...]
"""
import json
import sys
from pathlib import Path

import torch
from PIL import Image

from runtime.builder import build_model
from runtime.genome import Genome

HERE = Path(__file__).resolve().parent


def load():
    metadata = json.loads((HERE / "model_metadata.json").read_text(encoding="utf-8"))
    genome = Genome.from_dict(json.loads((HERE / "best_architecture.json").read_text(encoding="utf-8")))
    model = build_model(genome)
    state = torch.load(HERE / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state))
    model.eval()
    return model, metadata


def predict(loaded, image_path):
    """Return (class name, score) pairs, best first."""
    model, metadata = loaded
    height, width = metadata["input"]["height"], metadata["input"]["width"]
    with Image.open(image_path) as image:
        image = image.convert("RGB").resize((width, height))
    tensor = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    tensor = tensor.reshape(height, width, 3).permute(2, 0, 1).float()[None] / 255
    with torch.inference_mode():
        scores = torch.softmax(model(tensor) / metadata["input"]["temperature"], 1)[0].tolist()
    classes = metadata["classes"]
    names = [classes[i] if i < len(classes) else str(i) for i in range(len(scores))]
    return sorted(zip(names, scores), key=lambda pair: pair[1], reverse=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    loaded = load()
    for path in sys.argv[1:]:
        print(path)
        for name, score in predict(loaded, path):
            print(f"  {name}: {score:.4f}")
'''

README = """EVOLVE-NET model bundle

1. pip install torch Pillow
2. python predict.py your-image.png

model.pt holds the trained weights and best_architecture.json defines the network.
model_metadata.json lists the classes in order, the input size, preprocessing and measured results.
Scores are estimates, not guarantees, and apply only to images like the training data.
"""


def runtime_files():
    """(path in the ZIP, text) for the code a bundle needs."""
    here = Path(__file__).parent
    return [("predict.py", PREDICT), ("README.txt", README), ("runtime/__init__.py", ""),
            *((f"runtime/{name}", (here / name).read_text(encoding="utf-8")) for name in ("genome.py", "builder.py"))]
